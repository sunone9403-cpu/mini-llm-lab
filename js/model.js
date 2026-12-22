(function (global) {
  'use strict';

  const MiniLLM = (global.MiniLLM = global.MiniLLM || {});
  const T = MiniLLM.Tensor || (typeof require === 'function' ? require('./tensor.js').Tensor : null);

  class CharTokenizer {
    constructor(text) {
      const unique = Array.from(new Set(Array.from(text || ''))).sort();
      this.chars = unique;
      this.vocabSize = unique.length;
      this.idToChar = unique.slice();
      this.charToId = new Map();
      for (let i = 0; i < unique.length; i++) {
        this.charToId.set(unique[i], i);
      }
    }

    static validateCorpus(text, blockSize) {
      const clean = String(text || '');
      const chars = Array.from(clean);
      const minLen = blockSize + 2;
      if (chars.length < minLen) {
        return {
          ok: false,
          error: `语料太短：当前只有 ${chars.length} 字，至少需要 ${minLen} 字（上下文窗口 ${blockSize} + 2）才能切出训练样本。`,
          length: chars.length,
          vocabSize: new Set(chars).size
        };
      }
      const vocabSize = new Set(chars).size;
      if (vocabSize < 2) {
        return {
          ok: false,
          error: `语料里只有 ${vocabSize} 种字符，模型没有可预测的变化。请至少包含 2 种以上不同字符。`,
          length: chars.length,
          vocabSize
        };
      }
      return { ok: true, length: chars.length, vocabSize };
    }

    encode(text) {
      const out = [];
      for (const ch of Array.from(String(text || ''))) {
        const id = this.charToId.get(ch);
        if (id !== undefined) out.push(id);
      }
      return out;
    }

    encodeWithReport(text) {
      const ids = [];
      const keptChars = [];
      const unknownSet = new Set();
      for (const ch of Array.from(String(text || ''))) {
        const id = this.charToId.get(ch);
        if (id !== undefined) {
          ids.push(id);
          keptChars.push(ch);
        } else {
          unknownSet.add(ch);
        }
      }
      return { ids, keptChars, unknownChars: Array.from(unknownSet) };
    }

    decode(ids) {
      let s = '';
      for (let i = 0; i < ids.length; i++) {
        const ch = this.idToChar[ids[i]];
        if (ch !== undefined) s += ch;
      }
      return s;
    }
  }

  class MiniGPT {
    constructor(vocabSize, config) {
      const cfg = Object.assign(
        {
          dModel: 24,
          nHeads: 4,
          nLayers: 2,
          blockSize: 24,
          usePosEmb: true,
          useCausalMask: true,
          useResidual: true,
          lr: 0.01,
          beta1: 0.9,
          beta2: 0.99,
          eps: 1e-8,
          seed: 42,
          precision: 'f32'
        },
        config || {}
      );

      if (cfg.dModel % cfg.nHeads !== 0) {
        throw new Error(`dModel (${cfg.dModel}) must be divisible by nHeads (${cfg.nHeads})`);
      }

      this.vocabSize = vocabSize;
      this.config = cfg;
      this.dModel = cfg.dModel;
      this.nHeads = cfg.nHeads;
      this.headDim = cfg.dModel / cfg.nHeads;
      this.nLayers = cfg.nLayers;
      this.blockSize = cfg.blockSize;
      this.dFF = cfg.dModel * 4;
      this.Arr = cfg.precision === 'f64' ? Float64Array : Float32Array;
      this.rng = T.createRng(cfg.seed);

      this.step = 0;
      this.lossHistory = [];
      this.lastGradSummary = [];

      this._initParams();
    }

    _makeParam(name, group, data) {
      const grad = new this.Arr(data.length);
      const m = new this.Arr(data.length);
      const v = new this.Arr(data.length);
      const entry = { name, group, data, grad, m, v };
      this.params.push(entry);
      return entry;
    }

    _initParams() {
      const V = this.vocabSize;
      const D = this.dModel;
      const B = this.blockSize;
      const dFF = this.dFF;
      const std = 0.08;
      const resStd = std / Math.sqrt(2 * this.nLayers);
      const Arr = this.Arr;

      this.params = [];
      this.tokEmb = this._makeParam('tokEmb', 'tokEmb', T.randn(this.rng, V * D, std, Arr));
      this.posEmb = this._makeParam('posEmb', 'posEmb', T.randn(this.rng, B * D, std, Arr));

      this.blocks = [];
      for (let l = 0; l < this.nLayers; l++) {
        const ln1G = new Arr(D).fill(1);
        const ln1B = new Arr(D).fill(0);
        const ln2G = new Arr(D).fill(1);
        const ln2B = new Arr(D).fill(0);
        const p = `b${l}`;
        this.blocks.push({
          ln1G: this._makeParam(`${p}.ln1G`, 'norm', ln1G),
          ln1B: this._makeParam(`${p}.ln1B`, 'norm', ln1B),
          wq: this._makeParam(`${p}.wq`, 'attn', T.randn(this.rng, D * D, std, Arr)),
          wk: this._makeParam(`${p}.wk`, 'attn', T.randn(this.rng, D * D, std, Arr)),
          wv: this._makeParam(`${p}.wv`, 'attn', T.randn(this.rng, D * D, std, Arr)),
          wo: this._makeParam(`${p}.wo`, 'attn', T.randn(this.rng, D * D, resStd, Arr)),
          ln2G: this._makeParam(`${p}.ln2G`, 'norm', ln2G),
          ln2B: this._makeParam(`${p}.ln2B`, 'norm', ln2B),
          wfc1: this._makeParam(`${p}.wfc1`, 'mlp', T.randn(this.rng, D * dFF, std, Arr)),
          wfc2: this._makeParam(`${p}.wfc2`, 'mlp', T.randn(this.rng, dFF * D, resStd, Arr))
        });
      }

      this.lnFG = this._makeParam('lnFG', 'norm', new Arr(D).fill(1));
      this.lnFB = this._makeParam('lnFB', 'norm', new Arr(D).fill(0));
      this.lmHead = this._makeParam('lmHead', 'lmHead', T.randn(this.rng, D * V, std, Arr));

      this.paramCount = this.params.reduce((acc, p) => acc + p.data.length, 0);
    }

    zeroGrad() {
      for (let i = 0; i < this.params.length; i++) {
        this.params[i].grad.fill(0);
      }
    }

    _forwardInternal(xBatch, B, SeqLen, recordTrace) {
      const D = this.dModel;
      const H = this.nHeads;
      const hd = this.headDim;
      const dFF = this.dFF;
      const V = this.vocabSize;
      const N = B * SeqLen;
      const Arr = this.Arr;
      const scale = 1.0 / Math.sqrt(hd);
      const usePos = this.config.usePosEmb;
      const useMask = this.config.useCausalMask;
      const useRes = this.config.useResidual;

      // 1. Token + Position Embedding
      let h = new Arr(N * D);
      let traceTokEmbs = null;
      let tracePosEmbs = null;
      let traceSumEmbs = null;

      if (recordTrace) {
        traceTokEmbs = [];
        tracePosEmbs = [];
        traceSumEmbs = [];
      }

      for (let b = 0; b < B; b++) {
        for (let t = 0; t < SeqLen; t++) {
          const row = b * SeqLen + t;
          const tokId = xBatch[row];
          const tokOff = tokId * D;
          const posOff = t * D;
          const outOff = row * D;
          for (let c = 0; c < D; c++) {
            const tv = this.tokEmb.data[tokOff + c];
            const pv = usePos ? this.posEmb.data[posOff + c] : 0;
            h[outOff + c] = tv + pv;
          }
          if (recordTrace && b === 0) {
            traceTokEmbs.push(Array.from(this.tokEmb.data.subarray(tokOff, tokOff + D)));
            tracePosEmbs.push(
              usePos ? Array.from(this.posEmb.data.subarray(posOff, posOff + D)) : new Array(D).fill(0)
            );
            traceSumEmbs.push(Array.from(h.subarray(outOff, outOff + D)));
          }
        }
      }

      const layerCaches = [];
      const traceLayers = recordTrace ? [] : null;

      // 2. Transformer Blocks
      for (let l = 0; l < this.nLayers; l++) {
        const blk = this.blocks[l];
        const xIn = h;

        const ln1 = T.layerNormForward(xIn, blk.ln1G.data, blk.ln1B.data, N, D, 1e-5);
        const x1 = ln1.out;

        const Q = T.matmul(x1, blk.wq.data, N, D, D);
        const K = T.matmul(x1, blk.wk.data, N, D, D);
        const Vmat = T.matmul(x1, blk.wv.data, N, D, D);

        const attWeights = new Arr(B * H * SeqLen * SeqLen);
        const ctx = new Arr(N * D);
        const headTraces = recordTrace ? [] : null;

        for (let hi = 0; hi < H; hi++) {
          let preMaskMat = null;
          let postMaskMat = null;
          let weightMat = null;
          if (recordTrace) {
            preMaskMat = [];
            postMaskMat = [];
            weightMat = [];
          }

          for (let bi = 0; bi < B; bi++) {
            for (let i = 0; i < SeqLen; i++) {
              const qOff = (bi * SeqLen + i) * D + hi * hd;
              const maxJ = useMask ? i : SeqLen - 1;
              const attRowOff = ((bi * H + hi) * SeqLen + i) * SeqLen;

              let preRow = recordTrace && bi === 0 ? new Array(SeqLen) : null;
              let postRow = recordTrace && bi === 0 ? new Array(SeqLen) : null;

              let maxScore = -Infinity;
              const scores = new Arr(SeqLen);
              for (let j = 0; j < SeqLen; j++) {
                const kOff = (bi * SeqLen + j) * D + hi * hd;
                let dot = 0;
                for (let d = 0; d < hd; d++) {
                  dot += Q[qOff + d] * K[kOff + d];
                }
                const sc = dot * scale;
                if (preRow) preRow[j] = sc;
                if (j <= maxJ) {
                  scores[j] = sc;
                  if (postRow) postRow[j] = sc;
                  if (sc > maxScore) maxScore = sc;
                } else {
                  scores[j] = -Infinity;
                  if (postRow) postRow[j] = null;
                }
              }

              let sumExp = 0;
              for (let j = 0; j <= maxJ; j++) {
                const e = Math.exp(scores[j] - maxScore);
                attWeights[attRowOff + j] = e;
                sumExp += e;
              }
              const invSum = 1.0 / sumExp;
              for (let j = 0; j <= maxJ; j++) {
                attWeights[attRowOff + j] *= invSum;
              }

              if (recordTrace && bi === 0) {
                preMaskMat.push(preRow);
                postMaskMat.push(postRow);
                weightMat.push(Array.from(attWeights.subarray(attRowOff, attRowOff + SeqLen)));
              }

              const ctxOff = qOff;
              for (let j = 0; j <= maxJ; j++) {
                const w = attWeights[attRowOff + j];
                const vOff = (bi * SeqLen + j) * D + hi * hd;
                for (let d = 0; d < hd; d++) {
                  ctx[ctxOff + d] += w * Vmat[vOff + d];
                }
              }
            }
          }

          if (recordTrace) {
            headTraces.push({
              scoresPreMask: preMaskMat,
              scoresPostMask: postMaskMat,
              weights: weightMat
            });
          }
        }

        const attnOut = T.matmul(ctx, blk.wo.data, N, D, D);
        const xMid = new Arr(N * D);
        for (let i = 0; i < N * D; i++) {
          xMid[i] = useRes ? xIn[i] + attnOut[i] : attnOut[i];
        }

        const ln2 = T.layerNormForward(xMid, blk.ln2G.data, blk.ln2B.data, N, D, 1e-5);
        const x2 = ln2.out;
        const fc1Pre = T.matmul(x2, blk.wfc1.data, N, D, dFF);
        const fc1Act = T.geluForward(fc1Pre);
        const mlpOut = T.matmul(fc1Act, blk.wfc2.data, N, dFF, D);

        const xOut = new Arr(N * D);
        for (let i = 0; i < N * D; i++) {
          xOut[i] = useRes ? xMid[i] + mlpOut[i] : mlpOut[i];
        }

        if (recordTrace) {
          const preAttnNorms = [];
          const postAttnNorms = [];
          const attnDeltaNorms = [];
          const postMlpNorms = [];
          const mlpDeltaNorms = [];
          for (let t = 0; t < SeqLen; t++) {
            const off = t * D;
            preAttnNorms.push(T.vectorNorm(xIn, off, D));
            postAttnNorms.push(T.vectorNorm(xMid, off, D));
            attnDeltaNorms.push(T.vectorNorm(attnOut, off, D));
            postMlpNorms.push(T.vectorNorm(xOut, off, D));
            mlpDeltaNorms.push(T.vectorNorm(mlpOut, off, D));
          }
          traceLayers.push({
            preAttnNorms,
            postAttnNorms,
            attnDeltaNorms,
            postMlpNorms,
            mlpDeltaNorms,
            heads: headTraces
          });
        }

        layerCaches.push({ xIn, ln1, x1, Q, K, Vmat, attWeights, ctx, xMid, ln2, x2, fc1Pre, fc1Act });
        h = xOut;
      }

      // 3. Final LN & LM Head
      const lnF = T.layerNormForward(h, this.lnFG.data, this.lnFB.data, N, D, 1e-5);
      const logits = T.matmul(lnF.out, this.lmHead.data, N, D, V);

      return {
        logits,
        cache: { xBatch, B, SeqLen, layerCaches, lnF },
        trace: recordTrace
          ? { tokEmbs: traceTokEmbs, posEmbs: tracePosEmbs, sumEmbs: traceSumEmbs, layers: traceLayers }
          : null
      };
    }

    forwardLogits(tokenIds, batchSize, seqLen) {
      const B = batchSize || 1;
      const SeqLen = seqLen || tokenIds.length / B;
      const arr = tokenIds instanceof Int32Array ? tokenIds : Int32Array.from(tokenIds);
      return this._forwardInternal(arr, B, SeqLen, false).logits;
    }

    computeLossAndGrads(xBatch, yBatch, B, SeqLen) {
      this.zeroGrad();
      const { logits, cache } = this._forwardInternal(xBatch, B, SeqLen, false);
      const N = B * SeqLen;
      const D = this.dModel;
      const H = this.nHeads;
      const hd = this.headDim;
      const dFF = this.dFF;
      const V = this.vocabSize;
      const Arr = this.Arr;
      const scale = 1.0 / Math.sqrt(hd);
      const usePos = this.config.usePosEmb;
      const useMask = this.config.useCausalMask;
      const useRes = this.config.useResidual;

      const { loss, dLogits } = T.crossEntropyLossAndGrad(logits, yBatch, N, V);

      // LM Head backward
      T.matmulAT(cache.lnF.out, dLogits, D, N, V, this.lmHead.grad, true);
      const dHNorm = T.matmulBT(dLogits, this.lmHead.data, N, V, D);

      // Final LN backward
      let dH = T.layerNormBackward(
        dHNorm,
        this.lnFG.data,
        cache.lnF.invStd,
        cache.lnF.norm,
        N,
        D,
        this.lnFG.grad,
        this.lnFB.grad
      );

      // Blocks backward
      for (let l = this.nLayers - 1; l >= 0; l--) {
        const blk = this.blocks[l];
        const c = cache.layerCaches[l];

        // MLP backward
        const dMlpOut = dH;
        T.matmulAT(c.fc1Act, dMlpOut, dFF, N, D, blk.wfc2.grad, true);
        const dFc1Act = T.matmulBT(dMlpOut, blk.wfc2.data, N, D, dFF);
        const dFc1Pre = T.geluBackward(dFc1Act, c.fc1Pre);
        T.matmulAT(c.x2, dFc1Pre, D, N, dFF, blk.wfc1.grad, true);
        const dX2 = T.matmulBT(dFc1Pre, blk.wfc1.data, N, dFF, D);

        const dXMidLn2 = T.layerNormBackward(
          dX2,
          blk.ln2G.data,
          c.ln2.invStd,
          c.ln2.norm,
          N,
          D,
          blk.ln2G.grad,
          blk.ln2B.grad
        );

        const dXMid = new Arr(N * D);
        for (let i = 0; i < N * D; i++) {
          dXMid[i] = useRes ? dH[i] + dXMidLn2[i] : dXMidLn2[i];
        }

        // Attention output projection backward
        const dAttnOut = dXMid;
        T.matmulAT(c.ctx, dAttnOut, D, N, D, blk.wo.grad, true);
        const dCtx = T.matmulBT(dAttnOut, blk.wo.data, N, D, D);

        // Multi-Head Attention backward
        const dQ = new Arr(N * D);
        const dK = new Arr(N * D);
        const dV = new Arr(N * D);
        const dAttBuf = new Arr(SeqLen);

        for (let bi = 0; bi < B; bi++) {
          for (let hi = 0; hi < H; hi++) {
            for (let i = 0; i < SeqLen; i++) {
              const qOff = (bi * SeqLen + i) * D + hi * hd;
              const maxJ = useMask ? i : SeqLen - 1;
              const attRowOff = ((bi * H + hi) * SeqLen + i) * SeqLen;

              let dot = 0;
              for (let j = 0; j <= maxJ; j++) {
                const w = c.attWeights[attRowOff + j];
                const vOff = (bi * SeqLen + j) * D + hi * hd;
                let dAtt = 0;
                for (let d = 0; d < hd; d++) {
                  const dc = dCtx[qOff + d];
                  dAtt += dc * c.Vmat[vOff + d];
                  dV[vOff + d] += w * dc;
                }
                dAttBuf[j] = dAtt;
                dot += w * dAtt;
              }

              for (let j = 0; j <= maxJ; j++) {
                const w = c.attWeights[attRowOff + j];
                const dScore = w * (dAttBuf[j] - dot) * scale;
                const kOff = (bi * SeqLen + j) * D + hi * hd;
                for (let d = 0; d < hd; d++) {
                  dQ[qOff + d] += dScore * c.K[kOff + d];
                  dK[kOff + d] += dScore * c.Q[qOff + d];
                }
              }
            }
          }
        }

        T.matmulAT(c.x1, dQ, D, N, D, blk.wq.grad, true);
        T.matmulAT(c.x1, dK, D, N, D, blk.wk.grad, true);
        T.matmulAT(c.x1, dV, D, N, D, blk.wv.grad, true);

        const dX1 = T.matmulBT(dQ, blk.wq.data, N, D, D);
        T.matmulBT(dK, blk.wk.data, N, D, D, dX1, true);
        T.matmulBT(dV, blk.wv.data, N, D, D, dX1, true);

        const dXInLn1 = T.layerNormBackward(
          dX1,
          blk.ln1G.data,
          c.ln1.invStd,
          c.ln1.norm,
          N,
          D,
          blk.ln1G.grad,
          blk.ln1B.grad
        );

        const dNext = new Arr(N * D);
        for (let i = 0; i < N * D; i++) {
          dNext[i] = useRes ? dXMid[i] + dXInLn1[i] : dXInLn1[i];
        }
        dH = dNext;
      }

      // Embedding scatter backward
      for (let b = 0; b < B; b++) {
        for (let t = 0; t < SeqLen; t++) {
          const row = b * SeqLen + t;
          const tokOff = xBatch[row] * D;
          const posOff = t * D;
          const hOff = row * D;
          for (let c = 0; c < D; c++) {
            const g = dH[hOff + c];
            this.tokEmb.grad[tokOff + c] += g;
            if (usePos) this.posEmb.grad[posOff + c] += g;
          }
        }
      }

      return loss;
    }

    _summarizeGrads() {
      const groups = [
        { name: 'tokEmb', label: '词向量 (Token Emb)', sumSq: 0, count: 0 },
        { name: 'posEmb', label: '位置向量 (Pos Emb)', sumSq: 0, count: 0 },
        { name: 'attn', label: '注意力权重 (Q/K/V/O)', sumSq: 0, count: 0 },
        { name: 'mlp', label: '前馈网络 (MLP)', sumSq: 0, count: 0 },
        { name: 'lmHead', label: '输出打分层 (LM Head)', sumSq: 0, count: 0 }
      ];
      const byName = new Map(groups.map((g) => [g.name, g]));
      for (let i = 0; i < this.params.length; i++) {
        const p = this.params[i];
        const bucket = byName.get(p.group);
        if (!bucket) continue;
        let sq = 0;
        for (let j = 0; j < p.grad.length; j++) sq += p.grad[j] * p.grad[j];
        bucket.sumSq += sq;
        bucket.count += p.grad.length;
      }
      return groups.map((g) => ({
        name: g.name,
        label: g.label,
        norm: Math.sqrt(g.sumSq),
        rms: g.count > 0 ? Math.sqrt(g.sumSq / g.count) : 0
      }));
    }

    stepAdam(clipNorm) {
      const maxNorm = clipNorm === undefined ? 1.0 : clipNorm;
      const gradNorm = T.clipGradsGlobalNorm(
        this.params.map((p) => p.grad),
        maxNorm
      );
      this.lastGradSummary = this._summarizeGrads();

      this.step += 1;
      const lr = this.config.lr;
      const b1 = this.config.beta1;
      const b2 = this.config.beta2;
      const eps = this.config.eps;
      const bc1 = 1.0 - Math.pow(b1, this.step);
      const bc2 = 1.0 - Math.pow(b2, this.step);

      for (let pi = 0; pi < this.params.length; pi++) {
        const p = this.params[pi];
        const data = p.data;
        const grad = p.grad;
        const m = p.m;
        const v = p.v;
        for (let i = 0; i < data.length; i++) {
          const g = grad[i];
          const mi = b1 * m[i] + (1.0 - b1) * g;
          const vi = b2 * v[i] + (1.0 - b2) * g * g;
          m[i] = mi;
          v[i] = vi;
          const mHat = mi / bc1;
          const vHat = vi / bc2;
          data[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
        }
      }
      return gradNorm;
    }

    trainStep(dataIds, batchSize, clipNorm) {
      const B = batchSize || 8;
      const SeqLen = this.blockSize;
      const maxStart = dataIds.length - SeqLen - 1;
      if (maxStart < 1) {
        throw new Error(`Encoded corpus (${dataIds.length}) too short for blockSize=${SeqLen}`);
      }

      const xBatch = new Int32Array(B * SeqLen);
      const yBatch = new Int32Array(B * SeqLen);
      for (let b = 0; b < B; b++) {
        const start = Math.floor(this.rng() * maxStart);
        const off = b * SeqLen;
        for (let t = 0; t < SeqLen; t++) {
          xBatch[off + t] = dataIds[start + t];
          yBatch[off + t] = dataIds[start + t + 1];
        }
      }

      const loss = this.computeLossAndGrads(xBatch, yBatch, B, SeqLen);
      const gradNorm = this.stepAdam(clipNorm === undefined ? 1.0 : clipNorm);

      this.lossHistory.push({ step: this.step, loss });
      if (this.lossHistory.length > 600) {
        this.lossHistory = this.lossHistory.filter((_, idx) => idx % 2 === 0 || idx === this.lossHistory.length - 1);
      }

      return {
        step: this.step,
        loss,
        gradNorm,
        gradSummary: this.lastGradSummary
      };
    }

    computeSamplingDistribution(logits, temperature, topK, tokenizer) {
      const V = this.vocabSize;
      const temp = Math.max(temperature === undefined ? 0.8 : temperature, 0.05);
      const k = Math.max(1, Math.min(topK === undefined ? 8 : Math.floor(topK), V));

      const items = [];
      for (let i = 0; i < V; i++) {
        items.push({
          id: i,
          char: tokenizer ? tokenizer.idToChar[i] : String(i),
          logit: logits[i]
        });
      }
      items.sort((a, b) => b.logit - a.logit);

      const topSlice = items.slice(0, k);
      const masked = new Float32Array(k);
      for (let i = 0; i < k; i++) masked[i] = topSlice[i].logit;
      const topProbs = T.softmaxRow(masked, 0, k, temp);

      const probs = new Float32Array(V);
      const candidates = items.map((it, idx) => {
        const p = idx < k ? topProbs[idx] : 0;
        probs[it.id] = p;
        return {
          id: it.id,
          char: it.char,
          logit: it.logit,
          prob: p,
          keptByTopK: idx < k
        };
      });

      return { probs, candidates };
    }

    sampleNextToken(logits, temperature, topK, tokenizer, rng) {
      const rand = rng || Math.random;
      const { candidates } = this.computeSamplingDistribution(logits, temperature, topK, tokenizer);
      let r = rand();
      let chosen = candidates[0];
      let cum = 0;
      for (let i = 0; i < candidates.length; i++) {
        cum += candidates[i].prob;
        if (r <= cum && candidates[i].prob > 0) {
          chosen = candidates[i];
          break;
        }
      }
      return {
        id: chosen.id,
        char: chosen.char,
        topCandidates: candidates.slice(0, 8)
      };
    }

    inspect(promptText, tokenizer) {
      const rawPrompt = String(promptText || '');
      const report = tokenizer.encodeWithReport(rawPrompt);
      let ids = report.ids.slice();
      let tokens = report.keptChars.slice();
      let fallbackUsed = false;

      if (ids.length === 0) {
        ids = [0];
        tokens = [tokenizer.idToChar[0]];
        fallbackUsed = true;
      }

      let truncated = false;
      if (ids.length > this.blockSize) {
        ids = ids.slice(ids.length - this.blockSize);
        tokens = tokens.slice(tokens.length - this.blockSize);
        truncated = true;
      }

      const xArr = Int32Array.from(ids);
      const SeqLen = ids.length;
      const { logits, trace } = this._forwardInternal(xArr, 1, SeqLen, true);
      const lastOff = (SeqLen - 1) * this.vocabSize;
      const finalLogits = new Float32Array(this.vocabSize);
      for (let v = 0; v < this.vocabSize; v++) finalLogits[v] = logits[lastOff + v];

      // Nearest vocabulary neighbors by Token Embedding cosine similarity
      const D = this.dModel;
      const nearestTokensByPos = ids.map((tokId) => {
        const sims = [];
        for (let v = 0; v < this.vocabSize; v++) {
          if (v === tokId) continue;
          const sim = T.cosineSimilarity(this.tokEmb.data, tokId * D, this.tokEmb.data, v * D, D);
          sims.push({ id: v, char: tokenizer.idToChar[v], similarity: sim });
        }
        sims.sort((a, b) => b.similarity - a.similarity);
        return sims.slice(0, 5);
      });

      return {
        rawPrompt,
        effectiveText: tokens.join(''),
        truncated,
        fallbackUsed,
        unknownChars: report.unknownChars,
        tokenIds: ids,
        tokens,
        dModel: this.dModel,
        nLayers: this.nLayers,
        nHeads: this.nHeads,
        blockSize: this.blockSize,
        usePosEmb: this.config.usePosEmb,
        useCausalMask: this.config.useCausalMask,
        useResidual: this.config.useResidual,
        tokEmbs: trace.tokEmbs,
        posEmbs: trace.posEmbs,
        sumEmbs: trace.sumEmbs,
        nearestTokensByPos,
        layers: trace.layers,
        finalLogits,
        lastGradSummary: this.lastGradSummary.slice()
      };
    }

    generate(promptText, tokenizer, opts) {
      const options = Object.assign(
        { maxNew: 32, temperature: 0.8, topK: 8, rng: Math.random },
        opts || {}
      );
      const report = tokenizer.encodeWithReport(String(promptText || ''));
      let contextIds = report.ids.slice();
      if (contextIds.length === 0) contextIds = [0];
      const truncated = contextIds.length > this.blockSize;
      const promptUsed = tokenizer.decode(contextIds);
      const steps = [];
      let generatedText = '';

      for (let s = 0; s < options.maxNew; s++) {
        const win = contextIds.length > this.blockSize ? contextIds.slice(contextIds.length - this.blockSize) : contextIds;
        const logits = this.forwardLogits(win, 1, win.length);
        const lastOff = (win.length - 1) * this.vocabSize;
        const lastLogits = logits.subarray(lastOff, lastOff + this.vocabSize);
        const picked = this.sampleNextToken(lastLogits, options.temperature, options.topK, tokenizer, options.rng);
        contextIds.push(picked.id);
        generatedText += picked.char;
        steps.push({
          tokenId: picked.id,
          char: picked.char,
          topCandidates: picked.topCandidates.slice(0, 5)
        });
      }

      return {
        promptUsed,
        generatedText,
        fullText: promptUsed + generatedText,
        unknownChars: report.unknownChars,
        truncated,
        steps
      };
    }

    exportWeights() {
      const weights = {};
      for (let i = 0; i < this.params.length; i++) {
        const p = this.params[i];
        weights[p.name] = Array.from(p.data);
      }
      return {
        vocabSize: this.vocabSize,
        config: Object.assign({}, this.config),
        step: this.step,
        lossHistory: this.lossHistory.slice(),
        weights
      };
    }

    importWeights(snapshot) {
      if (!snapshot || !snapshot.weights) throw new Error('Invalid weight snapshot');
      for (let i = 0; i < this.params.length; i++) {
        const p = this.params[i];
        const src = snapshot.weights[p.name];
        if (!src || src.length !== p.data.length) {
          throw new Error(`Weight mismatch for ${p.name}`);
        }
        p.data.set(src);
        p.m.fill(0);
        p.v.fill(0);
        p.grad.fill(0);
      }
      this.step = snapshot.step || 0;
      this.lossHistory = Array.isArray(snapshot.lossHistory) ? snapshot.lossHistory.slice() : [];
    }
  }

  MiniLLM.CharTokenizer = CharTokenizer;
  MiniLLM.MiniGPT = MiniGPT;

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { CharTokenizer, MiniGPT };
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
