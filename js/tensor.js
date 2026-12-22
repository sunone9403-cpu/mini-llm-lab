(function (global) {
  'use strict';

  const MiniLLM = (global.MiniLLM = global.MiniLLM || {});

  const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
  const GELU_COEFF = 0.044715;

  function createRng(seed) {
    let a = (seed >>> 0) || 1;
    return function next() {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randn(rng, n, std, ArrCtor) {
    const sigma = std === undefined ? 0.08 : std;
    const Arr = ArrCtor || Float32Array;
    const out = new Arr(n);
    for (let i = 0; i < n; i += 2) {
      let u1 = rng();
      while (u1 <= 1e-12) u1 = rng();
      const u2 = rng();
      const r = Math.sqrt(-2.0 * Math.log(u1)) * sigma;
      const theta = 2.0 * Math.PI * u2;
      out[i] = r * Math.cos(theta);
      if (i + 1 < n) out[i + 1] = r * Math.sin(theta);
    }
    return out;
  }

  // [m, k] @ [k, n] -> [m, n]
  function matmul(a, b, m, k, n, out) {
    const Arr = a.constructor;
    const res = out || new Arr(m * n);
    if (out) res.fill(0);
    for (let i = 0; i < m; i++) {
      const aRow = i * k;
      const oRow = i * n;
      for (let p = 0; p < k; p++) {
        const av = a[aRow + p];
        if (av === 0) continue;
        const bRow = p * n;
        for (let j = 0; j < n; j++) {
          res[oRow + j] += av * b[bRow + j];
        }
      }
    }
    return res;
  }

  // [k, m]^T @ [k, n] -> [m, n], accumulates into out if accumulate=true
  function matmulAT(a, b, m, k, n, out, accumulate) {
    const Arr = a.constructor;
    const res = out || new Arr(m * n);
    if (out && !accumulate) res.fill(0);
    for (let p = 0; p < k; p++) {
      const aRow = p * m;
      const bRow = p * n;
      for (let i = 0; i < m; i++) {
        const av = a[aRow + i];
        if (av === 0) continue;
        const oRow = i * n;
        for (let j = 0; j < n; j++) {
          res[oRow + j] += av * b[bRow + j];
        }
      }
    }
    return res;
  }

  // [m, k] @ [n, k]^T -> [m, n], accumulates into out if accumulate=true
  function matmulBT(a, b, m, k, n, out, accumulate) {
    const Arr = a.constructor;
    const res = out || new Arr(m * n);
    if (out && !accumulate) res.fill(0);
    for (let i = 0; i < m; i++) {
      const aRow = i * k;
      const oRow = i * n;
      for (let j = 0; j < n; j++) {
        const bRow = j * k;
        let sum = 0;
        for (let p = 0; p < k; p++) {
          sum += a[aRow + p] * b[bRow + p];
        }
        res[oRow + j] += sum;
      }
    }
    return res;
  }

  function layerNormForward(x, gamma, beta, rows, dim, eps) {
    const e = eps === undefined ? 1e-5 : eps;
    const Arr = x.constructor;
    const out = new Arr(rows * dim);
    const mean = new Arr(rows);
    const invStd = new Arr(rows);
    const norm = new Arr(rows * dim);

    for (let r = 0; r < rows; r++) {
      const off = r * dim;
      let m = 0;
      for (let c = 0; c < dim; c++) m += x[off + c];
      m /= dim;
      mean[r] = m;

      let v = 0;
      for (let c = 0; c < dim; c++) {
        const d = x[off + c] - m;
        v += d * d;
      }
      v /= dim;
      const istd = 1.0 / Math.sqrt(v + e);
      invStd[r] = istd;

      for (let c = 0; c < dim; c++) {
        const nVal = (x[off + c] - m) * istd;
        norm[off + c] = nVal;
        out[off + c] = nVal * gamma[c] + beta[c];
      }
    }
    return { out, mean, invStd, norm };
  }

  function layerNormBackward(dOut, gamma, invStd, norm, rows, dim, dGamma, dBeta) {
    const Arr = dOut.constructor;
    const dX = new Arr(rows * dim);

    for (let r = 0; r < rows; r++) {
      const off = r * dim;
      const istd = invStd[r];
      let sumDNorm = 0;
      let sumDNormTimesNorm = 0;

      for (let c = 0; c < dim; c++) {
        const go = dOut[off + c];
        const nVal = norm[off + c];
        dGamma[c] += go * nVal;
        dBeta[c] += go;
        const dNorm = go * gamma[c];
        sumDNorm += dNorm;
        sumDNormTimesNorm += dNorm * nVal;
      }

      const scale = istd / dim;
      for (let c = 0; c < dim; c++) {
        const dNorm = dOut[off + c] * gamma[c];
        dX[off + c] = scale * (dim * dNorm - sumDNorm - norm[off + c] * sumDNormTimesNorm);
      }
    }
    return dX;
  }

  function geluForward(x) {
    const Arr = x.constructor;
    const out = new Arr(x.length);
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      const u = SQRT_2_OVER_PI * (v + GELU_COEFF * v * v * v);
      out[i] = 0.5 * v * (1.0 + Math.tanh(u));
    }
    return out;
  }

  function geluBackward(dOut, x) {
    const Arr = x.constructor;
    const dX = new Arr(x.length);
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      const v2 = v * v;
      const u = SQRT_2_OVER_PI * (v + GELU_COEFF * v2 * v);
      const t = Math.tanh(u);
      const sech2 = 1.0 - t * t;
      const du = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_COEFF * v2);
      const grad = 0.5 * (1.0 + t) + 0.5 * v * sech2 * du;
      dX[i] = dOut[i] * grad;
    }
    return dX;
  }

  function softmaxRow(logits, offset, len, temp) {
    const t = Math.max(temp === undefined ? 1.0 : temp, 1e-4);
    const Arr = logits.constructor === Float64Array ? Float64Array : Float32Array;
    const probs = new Arr(len);
    let maxVal = -Infinity;
    for (let i = 0; i < len; i++) {
      const v = logits[offset + i] / t;
      if (v > maxVal) maxVal = v;
    }
    let sum = 0;
    for (let i = 0; i < len; i++) {
      const e = Math.exp(logits[offset + i] / t - maxVal);
      probs[i] = e;
      sum += e;
    }
    const invSum = sum > 0 ? 1.0 / sum : 1.0 / len;
    for (let i = 0; i < len; i++) probs[i] *= invSum;
    return probs;
  }

  function crossEntropyLossAndGrad(logits, targets, rows, vocab) {
    const Arr = logits.constructor;
    const dLogits = new Arr(rows * vocab);
    let totalLoss = 0;
    const invRows = 1.0 / rows;

    for (let r = 0; r < rows; r++) {
      const off = r * vocab;
      let maxVal = -Infinity;
      for (let v = 0; v < vocab; v++) {
        const val = logits[off + v];
        if (val > maxVal) maxVal = val;
      }
      let sumExp = 0;
      for (let v = 0; v < vocab; v++) {
        const e = Math.exp(logits[off + v] - maxVal);
        dLogits[off + v] = e;
        sumExp += e;
      }
      const invSum = 1.0 / sumExp;
      const target = targets[r];
      const targetProb = Math.max(dLogits[off + target] * invSum, 1e-12);
      totalLoss -= Math.log(targetProb);

      for (let v = 0; v < vocab; v++) {
        dLogits[off + v] = (dLogits[off + v] * invSum - (v === target ? 1.0 : 0.0)) * invRows;
      }
    }

    return { loss: totalLoss * invRows, dLogits };
  }

  function cosineSimilarity(a, aOff, b, bOff, dim) {
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < dim; i++) {
      const av = a[aOff + i];
      const bv = b[bOff + i];
      dot += av * bv;
      na += av * av;
      nb += bv * bv;
    }
    const denom = Math.sqrt(na * nb);
    return denom > 1e-12 ? dot / denom : 0;
  }

  function vectorNorm(arr, offset, dim) {
    let s = 0;
    for (let i = 0; i < dim; i++) {
      const v = arr[offset + i];
      s += v * v;
    }
    return Math.sqrt(s);
  }

  function clipGradsGlobalNorm(grads, maxNorm) {
    let sumSq = 0;
    for (let gIdx = 0; gIdx < grads.length; gIdx++) {
      const g = grads[gIdx];
      for (let i = 0; i < g.length; i++) {
        sumSq += g[i] * g[i];
      }
    }
    const norm = Math.sqrt(sumSq);
    if (norm > maxNorm && norm > 0) {
      const scale = maxNorm / norm;
      for (let gIdx = 0; gIdx < grads.length; gIdx++) {
        const g = grads[gIdx];
        for (let i = 0; i < g.length; i++) g[i] *= scale;
      }
    }
    return norm;
  }

  MiniLLM.Tensor = {
    createRng,
    randn,
    matmul,
    matmulAT,
    matmulBT,
    layerNormForward,
    layerNormBackward,
    geluForward,
    geluBackward,
    softmaxRow,
    crossEntropyLossAndGrad,
    cosineSimilarity,
    vectorNorm,
    clipGradsGlobalNorm
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { Tensor: MiniLLM.Tensor };
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
