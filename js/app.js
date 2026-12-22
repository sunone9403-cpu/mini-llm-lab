(function (global) {
  'use strict';

  const MiniLLM = global.MiniLLM;
  const { DATASETS, CharTokenizer, MiniGPT, Visuals, Labs } = MiniLLM;

  const STORAGE_KEY = 'mini_llm_lab_saved_v1';
  const MILESTONES = [0, 50, 150, 300];

  const state = {
    activeTab: 'train',
    datasetId: 'poems',
    customText: [
      '今天天气真好，小蓝去公园喝咖啡。',
      '明天天气真好，小蓝去海边看晚霞。',
      '今天微风轻吹，小红去书店看小说。',
      '明天微风轻吹，小红去公园喝咖啡。',
      '周末到了，小蓝和小红一起去公园喝咖啡，真开心。',
      '周末到了，小蓝和小红一起去海边看晚霞，真开心。'
    ].join('\n'),
    config: {
      dModel: 24,
      nHeads: 4,
      nLayers: 2,
      blockSize: 24,
      usePosEmb: true,
      useCausalMask: true,
      useResidual: true,
      lr: 0.01,
      seed: 42
    },
    tokenizer: null,
    dataIds: null,
    model: null,
    isTraining: false,
    targetStopStep: null,
    rafId: null,
    speedStepsPerSec: 0,
    timeline: [],
    capturedMilestones: new Set(),

    // X-Ray state
    xrayPrompt: '床前明月',
    xrayTrace: null,
    xraySelectedTok: 0,
    xrayLayer: 0,
    xrayHead: 0,
    xrayView: 'arcs',
    xraySelectedCell: null,
    xrayTemp: 0.8,
    xrayTopK: 8,

    // Generate state
    genPrompt: '床前明月',
    genOutput: '',
    genTemp: 0.8,
    genTopK: 8,
    genMaxLen: 28,
    genLastPicked: null,
    genAutoTimer: null,

    // Labs state
    labPredictions: {},
    labRevealed: {}
  };

  function $(id) {
    return document.getElementById(id);
  }

  function safeStorageGet(key) {
    try {
      return global.localStorage ? global.localStorage.getItem(key) : null;
    } catch (_) {
      return null;
    }
  }

  function safeStorageSet(key, val) {
    try {
      if (!global.localStorage) return false;
      global.localStorage.setItem(key, val);
      return true;
    } catch (_) {
      return false;
    }
  }

  function getActiveCorpusText() {
    if (state.datasetId === 'custom') return state.customText;
    return DATASETS[state.datasetId].text;
  }

  function getDefaultPrompts() {
    if (state.datasetId === 'custom') {
      const lines = state.customText
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter((s) => s.length >= 2);
      if (lines.length > 0) {
        return lines.slice(0, 3).map((l) => Array.from(l).slice(0, 5).join(''));
      }
      return [Array.from(state.customText).slice(0, 4).join('') || '今天'];
    }
    return DATASETS[state.datasetId].defaultPrompts;
  }

  function stopTraining() {
    state.isTraining = false;
    state.targetStopStep = null;
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    updateHeaderAndButtons();
  }

  function stopAutoGenerate() {
    if (state.genAutoTimer !== null) {
      clearInterval(state.genAutoTimer);
      state.genAutoTimer = null;
      $('genAutoBtn').textContent = '✨ 自动续写';
    }
  }

  function rebuildModel(opts) {
    const keepPrompt = opts && opts.keepPrompt;
    stopTraining();
    stopAutoGenerate();

    const text = getActiveCorpusText();
    const check = CharTokenizer.validateCorpus(text, state.config.blockSize);
    const errBox = $('corpusErrorBox');
    if (!check.ok) {
      errBox.textContent = check.error;
      errBox.classList.remove('is-hidden');
      return false;
    }
    errBox.classList.add('is-hidden');

    state.tokenizer = new CharTokenizer(text);
    state.dataIds = Int32Array.from(state.tokenizer.encode(text));
    state.model = new MiniGPT(state.tokenizer.vocabSize, state.config);
    state.speedStepsPerSec = 0;
    state.timeline = [];
    state.capturedMilestones = new Set();

    const prompts = getDefaultPrompts();
    if (!keepPrompt) {
      state.xrayPrompt = prompts[0];
      state.genPrompt = prompts[0];
    }
    state.genOutput = '';
    state.genLastPicked = null;
    state.xrayLayer = Math.min(state.xrayLayer, state.config.nLayers - 1);
    state.xrayHead = Math.min(state.xrayHead, state.config.nHeads - 1);

    captureMilestoneSnapshot(0, null);
    syncAllUI();
    return true;
  }

  function captureMilestoneSnapshot(step, loss) {
    const prompt = getDefaultPrompts()[0];
    const rng = MiniLLM.Tensor.createRng(100 + step);
    const res = state.model.generate(prompt, state.tokenizer, {
      maxNew: 22,
      temperature: 0.75,
      topK: 8,
      rng
    });
    state.capturedMilestones.add(step);
    state.timeline.unshift({
      step,
      loss,
      prompt: res.promptUsed,
      generated: res.generatedText
    });
    if (state.timeline.length > 8) state.timeline.pop();
    renderTimeline();
  }

  function runTrainingChunk() {
    if (!state.isTraining) return;

    const t0 = performance.now();
    let stepsDone = 0;
    let lastRes = null;

    // Frame budget <= 20ms so iPhone touch interactions stay instant
    while (stepsDone < 6 && performance.now() - t0 < 20) {
      lastRes = state.model.trainStep(state.dataIds, 8, 1.0);
      stepsDone++;
      if (MILESTONES.includes(lastRes.step) && !state.capturedMilestones.has(lastRes.step)) {
        captureMilestoneSnapshot(lastRes.step, lastRes.loss);
      }
      if (state.targetStopStep !== null && lastRes.step >= state.targetStopStep) {
        break;
      }
    }

    const dt = Math.max(1, performance.now() - t0);
    const instSpeed = (stepsDone * 1000) / dt;
    state.speedStepsPerSec = state.speedStepsPerSec ? state.speedStepsPerSec * 0.75 + instSpeed * 0.25 : instSpeed;

    renderTrainMetrics();
    Visuals.renderLossChart($('lossCanvas'), state.model.lossHistory);

    if (state.targetStopStep !== null && state.model.step >= state.targetStopStep) {
      stopTraining();
      refreshXRay();
      return;
    }

    state.rafId = requestAnimationFrame(runTrainingChunk);
  }

  function startTraining(fastForwardSteps) {
    if (!state.model) return;
    stopAutoGenerate();
    state.isTraining = true;
    state.targetStopStep = fastForwardSteps ? state.model.step + fastForwardSteps : null;
    updateHeaderAndButtons();
    state.rafId = requestAnimationFrame(runTrainingChunk);
  }

  function updateHeaderAndButtons() {
    const dot = $('liveDot');
    const pill = $('statusPill');
    const toggleBtn = $('toggleTrainBtn');
    const step = state.model ? state.model.step : 0;
    const hist = state.model ? state.model.lossHistory : [];
    const lastLoss = hist.length > 0 ? hist[hist.length - 1].loss : null;

    dot.classList.toggle('is-running', state.isTraining);
    if (state.isTraining) {
      pill.textContent = `训练中 Step ${step} · Loss ${lastLoss !== null ? lastLoss.toFixed(2) : '—'}`;
      toggleBtn.textContent = '⏸ 暂停训练';
      toggleBtn.classList.add('is-stop');
    } else if (step === 0) {
      pill.textContent = 'Step 0 · 未训练';
      toggleBtn.textContent = '▶ 开始训练';
      toggleBtn.classList.remove('is-stop');
    } else {
      pill.textContent = `Step ${step} · Loss ${lastLoss !== null ? lastLoss.toFixed(2) : '—'}`;
      toggleBtn.textContent = '▶ 继续训练';
      toggleBtn.classList.remove('is-stop');
    }

    $('xrayStepBadge').textContent = `Step ${step}`;
    $('genStepBadge').textContent = `Step ${step}`;
  }

  function renderDatasetPills() {
    const container = $('datasetPills');
    const items = [
      DATASETS.poems,
      DATASETS.animals,
      DATASETS.english,
      { id: 'custom', name: '自定义文本', badge: '粘贴你的文字' }
    ];
    container.innerHTML = items
      .map(
        (d) => `
        <button type="button" class="dataset-pill ${state.datasetId === d.id ? 'is-active' : ''}" data-ds="${d.id}">
          <strong>${d.name}</strong>
          <span>${d.badge}</span>
        </button>`
      )
      .join('');

    container.querySelectorAll('.dataset-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.getAttribute('data-ds');
        if (id === state.datasetId) return;
        state.datasetId = id;
        renderDatasetPills();
        if (id === 'custom') {
          $('customCorpusBox').classList.remove('is-hidden');
          $('customTextInput').value = state.customText;
          updateCustomStats();
        } else {
          $('customCorpusBox').classList.add('is-hidden');
        }
        rebuildModel({ keepPrompt: false });
      });
    });

    $('datasetDesc').textContent =
      state.datasetId === 'custom'
        ? '贴入任何你想让迷你 GPT 模仿的文字，手机本地几秒就能学出它的用词与节奏。'
        : DATASETS[state.datasetId].description;
    $('customCorpusBox').classList.toggle('is-hidden', state.datasetId !== 'custom');
  }

  function updateCustomStats() {
    const val = $('customTextInput').value;
    const chars = Array.from(val);
    const vocab = new Set(chars).size;
    $('customTextStats').textContent = `当前 ${chars.length} 字 · ${vocab} 种字符（至少 ${state.config.blockSize + 2} 字）`;
  }

  function renderTrainMetrics() {
    const step = state.model.step;
    const hist = state.model.lossHistory;
    const lastLoss = hist.length > 0 ? hist[hist.length - 1].loss : null;
    $('metricStep').textContent = String(step);
    $('metricLoss').textContent = lastLoss !== null ? lastLoss.toFixed(3) : `~${Math.log(state.tokenizer.vocabSize).toFixed(2)}`;
    $('metricSpeed').textContent = state.speedStepsPerSec > 0 ? `${Math.round(state.speedStepsPerSec)} 步/秒` : '待开始';
    $('paramBadge').textContent = `${(state.model.paramCount / 1000).toFixed(1)}K 参数`;
    $('corpusBadge').textContent = `${state.dataIds.length} 字 · 词表 ${state.tokenizer.vocabSize}`;
    $('timelinePromptLabel').textContent = `「${getDefaultPrompts()[0]}」`;

    const flags = [];
    if (!state.config.usePosEmb) flags.push('无位置编码');
    if (!state.config.useCausalMask) flags.push('无因果掩码');
    if (!state.config.useResidual) flags.push('无残差');
    $('ablationSummaryBadge').textContent = flags.length === 0 ? '标准完整 GPT' : `破坏模式: ${flags.join(' / ')}`;
    updateHeaderAndButtons();
  }

  function renderTimeline() {
    const box = $('timelineList');
    if (state.timeline.length === 0) {
      box.innerHTML = '<div class="empty-hint">暂无快照</div>';
      return;
    }
    box.innerHTML = state.timeline
      .map((item) => {
        const lossStr = item.loss !== null ? `Loss ${item.loss.toFixed(3)}` : '未训练（随机初始）';
        const safePrompt = item.prompt.replace(/</g, '&lt;');
        const safeGen = item.generated.replace(/</g, '&lt;');
        return `
          <div class="timeline-item">
            <div class="timeline-meta">
              <strong>Step ${item.step}</strong>
              <span class="mono">${lossStr}</span>
            </div>
            <div class="timeline-text"><span class="tl-prompt">${safePrompt}</span>${safeGen}</div>
          </div>`;
      })
      .join('');
  }

  function renderPromptChips(containerId, onPick) {
    const box = $(containerId);
    const prompts = getDefaultPrompts();
    box.innerHTML = prompts
      .map((p) => `<button type="button" class="prompt-chip" data-p="${p.replace(/"/g, '&quot;')}">${p}</button>`)
      .join('');
    box.querySelectorAll('.prompt-chip').forEach((btn) => {
      btn.addEventListener('click', () => onPick(btn.getAttribute('data-p')));
    });
  }

  /* ==================== TAB 2: X-RAY ==================== */
  function refreshXRay() {
    if (!state.model || !state.tokenizer) return;
    $('xrayPromptInput').value = state.xrayPrompt;
    const trace = state.model.inspect(state.xrayPrompt, state.tokenizer);
    state.xrayTrace = trace;
    state.xraySelectedTok = trace.tokens.length - 1;
    state.xrayLayer = Math.min(state.xrayLayer, trace.nLayers - 1);
    state.xrayHead = Math.min(state.xrayHead, trace.nHeads - 1);
    state.xraySelectedCell = { q: trace.tokens.length - 1, k: Math.max(0, trace.tokens.length - 2) };

    const notices = [];
    if (trace.unknownChars.length > 0) {
      notices.push(`提示：「${trace.unknownChars.join('、')}」不在当前语料词表里，已自动忽略。`);
    }
    if (trace.fallbackUsed) {
      notices.push(`输入里没有有效词表字符，已自动使用词表首字「${Visuals.formatChar(trace.tokens[0])}」演示。`);
    }
    if (trace.truncated) {
      notices.push(`输入超过模型上下文窗口，仅截取最后 ${trace.blockSize} 字进入模型计算。`);
    }
    const noticeBox = $('xrayNoticeBox');
    if (notices.length > 0) {
      noticeBox.textContent = notices.join(' ');
      noticeBox.classList.remove('is-hidden');
    } else {
      noticeBox.classList.add('is-hidden');
    }

    renderXRayStation1();
    renderXRayStation2Controls();
    renderXRayStation2Body();
    renderXRayStation3();
    renderXRayStation4Probs();
    Visuals.renderGradBars($('xrayGradContainer'), trace.lastGradSummary);
  }

  function renderXRayStation1() {
    const tr = state.xrayTrace;
    if (!tr) return;
    const strip = $('xrayTokenStrip');
    strip.innerHTML = tr.tokens
      .map(
        (ch, idx) => `
        <button type="button" class="tok-pill ${idx === state.xraySelectedTok ? 'is-active' : ''}" data-idx="${idx}">
          <span class="tok-ch">${Visuals.formatChar(ch)}</span>
          <span class="tok-id">#${tr.tokenIds[idx]} · 位${idx + 1}</span>
        </button>`
      )
      .join('');

    strip.querySelectorAll('.tok-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.xraySelectedTok = Number(btn.getAttribute('data-idx'));
        renderXRayStation1();
        if (state.xrayView === 'arcs') renderXRayStation2Body();
      });
    });

    const idx = Math.max(0, Math.min(state.xraySelectedTok, tr.tokens.length - 1));
    const chDisp = Visuals.formatChar(tr.tokens[idx]);
    Visuals.renderVectorStrip($('vecTokBox'), tr.tokEmbs[idx], `词向量 TokenEmb[「${chDisp}」]`, `ID #${tr.tokenIds[idx]}`);
    Visuals.renderVectorStrip(
      $('vecPosBox'),
      tr.posEmbs[idx],
      `位置向量 PosEmb[第 ${idx + 1} 位]`,
      tr.usePosEmb ? '已启用' : '已关闭（全 0）'
    );
    Visuals.renderVectorStrip($('vecSumBox'), tr.sumEmbs[idx], `送入 Transformer 的初始向量`, '词义 + 位置');

    const neighbors = tr.nearestTokensByPos[idx] || [];
    $('xraySimilarBox').innerHTML =
      `<span>词向量空间里和「<b>${chDisp}</b>」最像的字：</span>` +
      neighbors
        .map((n) => `<span class="chip-mini">「${Visuals.formatChar(n.char)}」<b>${n.similarity.toFixed(2)}</b></span>`)
        .join('');
  }

  function renderXRayStation2Controls() {
    const tr = state.xrayTrace;
    const layerBox = $('xrayLayerTabs');
    layerBox.innerHTML = Array.from({ length: tr.nLayers }, (_, l) =>
      `<button type="button" class="seg-btn ${l === state.xrayLayer ? 'is-active' : ''}" data-l="${l}">第 ${l + 1} 层</button>`
    ).join('');
    layerBox.querySelectorAll('.seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.xrayLayer = Number(btn.getAttribute('data-l'));
        renderXRayStation2Controls();
        renderXRayStation2Body();
        renderXRayStation3();
      });
    });

    const headBox = $('xrayHeadTabs');
    headBox.innerHTML = Array.from({ length: tr.nHeads }, (_, h) =>
      `<button type="button" class="seg-btn ${h === state.xrayHead ? 'is-active' : ''}" data-h="${h}">头 ${h + 1}</button>`
    ).join('');
    headBox.querySelectorAll('.seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.xrayHead = Number(btn.getAttribute('data-h'));
        renderXRayStation2Controls();
        renderXRayStation2Body();
      });
    });

    const maskPill = $('xrayMaskPill');
    if (tr.useCausalMask) {
      maskPill.className = 'mask-banner';
      maskPill.textContent = '✅ 因果掩码开启：每个字只能向前看（下三角矩阵），绝不能偷看后面的字。';
    } else {
      maskPill.className = 'mask-banner is-unmasked';
      maskPill.textContent = '⚠️ 因果掩码已关闭：当前每个字都能偷看未来位置（红线 / 右上角亮起），训练会作弊！';
    }
  }

  function renderXRayStation2Body() {
    const tr = state.xrayTrace;
    if (!tr) return;
    const head = tr.layers[state.xrayLayer].heads[state.xrayHead];
    const container = $('xrayAttnContainer');

    if (state.xrayView === 'arcs') {
      Visuals.renderAttentionArcs(container, tr.tokens, head.weights, state.xraySelectedTok, (idx) => {
        state.xraySelectedTok = idx;
        renderXRayStation1();
        renderXRayStation2Body();
      });
    } else {
      Visuals.renderAttentionHeatmap(
        container,
        tr.tokens,
        head.weights,
        head.scoresPreMask,
        state.xraySelectedCell,
        tr.useCausalMask,
        (q, k) => {
          state.xraySelectedCell = { q, k };
          renderXRayStation2Body();
        }
      );
    }
  }

  function renderXRayStation3() {
    const tr = state.xrayTrace;
    if (!tr) return;
    Visuals.renderLayerDeltas($('xrayDeltaContainer'), tr.tokens, tr.layers[state.xrayLayer]);
  }

  function renderXRayStation4Probs() {
    const tr = state.xrayTrace;
    if (!tr) return;
    $('xrayTempVal').textContent = state.xrayTemp.toFixed(2);
    $('xrayTopKVal').textContent = String(state.xrayTopK);
    const { candidates } = state.model.computeSamplingDistribution(
      tr.finalLogits,
      state.xrayTemp,
      state.xrayTopK,
      state.tokenizer
    );
    Visuals.renderProbBars($('xrayProbContainer'), candidates, null);
  }

  /* ==================== TAB 3: GENERATE ==================== */
  function renderGenerateStage() {
    $('genPromptInput').value = state.genPrompt;
    $('genPromptSpan').textContent = state.genPrompt;
    $('genOutputSpan').textContent = state.genOutput;
    $('genTempVal').textContent = state.genTemp.toFixed(2);
    $('genTopKVal').textContent = String(state.genTopK);
    $('genMaxLenVal').textContent = String(state.genMaxLen);

    if (state.genLastPicked) {
      $('genLastCharBadge').textContent = `抽中「${Visuals.formatChar(state.genLastPicked.char)}」`;
      Visuals.renderProbBars($('genLastProbContainer'), state.genLastPicked.topCandidates, state.genLastPicked.id);
    } else {
      $('genLastCharBadge').textContent = '等待生成';
      $('genLastProbContainer').innerHTML = '<div class="empty-hint">点击上方「➕ 单步吐 1 字」或「✨ 自动续写」，这里会展示每一步的抽签概率分布。</div>';
    }
  }

  function generateSingleStep() {
    if (!state.model || !state.tokenizer) return false;
    const fullSoFar = state.genPrompt + state.genOutput;
    const report = state.tokenizer.encodeWithReport(fullSoFar);

    const notice = $('genNoticeBox');
    if (report.unknownChars.length > 0) {
      notice.textContent = `提示：开头中的「${report.unknownChars.join('、')}」不在当前词表里，已自动忽略。`;
      notice.classList.remove('is-hidden');
    } else {
      notice.classList.add('is-hidden');
    }

    let ids = report.ids;
    if (ids.length === 0) ids = [0];
    const win = ids.length > state.config.blockSize ? ids.slice(ids.length - state.config.blockSize) : ids;
    const logits = state.model.forwardLogits(win, 1, win.length);
    const lastOff = (win.length - 1) * state.model.vocabSize;
    const lastLogits = logits.subarray(lastOff, lastOff + state.model.vocabSize);
    const picked = state.model.sampleNextToken(lastLogits, state.genTemp, state.genTopK, state.tokenizer);

    state.genOutput += picked.char;
    state.genLastPicked = picked;
    renderGenerateStage();
    return true;
  }

  /* ==================== TAB 4: LABS & CODE MAP ==================== */
  function renderLabsAndCodeMap() {
    const container = $('labsContainer');
    container.innerHTML = Labs.EXPERIMENTS.map((exp) => {
      const pickedIdx = state.labPredictions[exp.id];
      const revealed = !!state.labRevealed[exp.id];
      const optsHtml = exp.predictionOptions
        .map(
          (opt, idx) => `
          <button type="button" class="pred-btn ${pickedIdx === idx ? 'is-picked' : ''}" data-exp="${exp.id}" data-opt="${idx}">
            ${String.fromCharCode(65 + idx)}. ${opt}
          </button>`
        )
        .join('');

      return `
        <article class="lab-card">
          <span class="lab-tag">实验 ${exp.number} · ${exp.principleTag}</span>
          <h3 class="lab-title">${exp.title}</h3>
          <p class="lab-question"><b>先猜一猜：</b>${exp.questionPrompt}</p>
          <div class="pred-options">${optsHtml}</div>
          <div class="lab-actions">
            <button type="button" class="btn btn-sm btn-primary" data-load-exp="${exp.id}">🚀 一键载入实验</button>
            <button type="button" class="btn btn-sm btn-ghost" data-reveal-exp="${exp.id}">${revealed ? '收起原理解析' : '💡 揭晓原理解析'}</button>
          </div>
          <p class="lab-watch">👀 观察要点：${exp.whatToLookFor}</p>
          ${revealed ? `<div class="lab-reveal"><b>原理揭晓：</b>${exp.explanation}</div>` : ''}
        </article>`;
    }).join('');

    container.querySelectorAll('[data-opt]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.labPredictions[btn.getAttribute('data-exp')] = Number(btn.getAttribute('data-opt'));
        renderLabsAndCodeMap();
      });
    });

    container.querySelectorAll('[data-reveal-exp]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.getAttribute('data-reveal-exp');
        state.labRevealed[id] = !state.labRevealed[id];
        renderLabsAndCodeMap();
      });
    });

    container.querySelectorAll('[data-load-exp]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const exp = Labs.EXPERIMENTS.find((e) => e.id === btn.getAttribute('data-load-exp'));
        if (exp) applyExperimentPreset(exp);
      });
    });

    const codeBox = $('codeMapContainer');
    codeBox.innerHTML = Labs.CODE_MAP.map(
      (c) => `
      <details class="code-details">
        <summary>
          <span>${c.title}</span>
          <span class="badge mono">${c.functionName}</span>
        </summary>
        <div class="code-body">
          <p class="hint-small">${c.plainSummary}（源码位置：<code>${c.pythonFile}</code>）</p>
          <pre class="code-pre"><code>${c.snippet.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code></pre>
        </div>
      </details>`
    ).join('');
  }

  function applyExperimentPreset(exp) {
    const p = exp.configPreset;
    stopTraining();
    stopAutoGenerate();

    state.datasetId = p.datasetId;
    state.config.dModel = p.dModel || 24;
    state.config.nHeads = p.nHeads || 4;
    state.config.nLayers = p.nLayers || 2;
    state.config.usePosEmb = p.usePosEmb !== undefined ? p.usePosEmb : true;
    state.config.useCausalMask = p.useCausalMask !== undefined ? p.useCausalMask : true;
    state.config.useResidual = p.useResidual !== undefined ? p.useResidual : true;
    if (p.temperature !== undefined) {
      state.xrayTemp = p.temperature;
      state.genTemp = p.temperature;
    }
    if (p.topK !== undefined) {
      state.xrayTopK = p.topK;
      state.genTopK = p.topK;
    }

    syncControlInputsFromConfig();
    renderDatasetPills();
    if (p.datasetId === 'custom') {
      $('customTextInput').value = state.customText;
      updateCustomStats();
    }
    rebuildModel({ keepPrompt: false });

    if (p.inspectPrompt) {
      state.xrayPrompt = p.inspectPrompt;
      state.genPrompt = p.inspectPrompt;
    }

    if (p.targetSteps > 0) {
      switchTab('train');
      startTraining(p.targetSteps);
    } else if (p.datasetId === 'custom') {
      switchTab('train');
      $('customTextInput').focus();
    } else {
      switchTab('xray');
    }
  }

  function syncControlInputsFromConfig() {
    $('togglePosEmb').checked = state.config.usePosEmb;
    $('toggleCausalMask').checked = state.config.useCausalMask;
    $('toggleResidual').checked = state.config.useResidual;
    $('selectDModel').value = String(state.config.dModel);
    $('selectNHeads').value = String(state.config.nHeads);
    $('selectNLayers').value = String(state.config.nLayers);
    $('selectLr').value = String(state.config.lr);
    $('xrayTempSlider').value = String(state.xrayTemp);
    $('xrayTopKSlider').value = String(state.xrayTopK);
    $('genTempSlider').value = String(state.genTemp);
    $('genTopKSlider').value = String(state.genTopK);
    $('genMaxLenSlider').value = String(state.genMaxLen);
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.classList.toggle('is-active', btn.getAttribute('data-tab') === tabName);
    });
    document.querySelectorAll('.tab-panel').forEach((panel) => {
      panel.classList.toggle('is-active', panel.id === `panel-${tabName}`);
    });

    if (tabName === 'train') {
      Visuals.renderLossChart($('lossCanvas'), state.model.lossHistory);
    } else if (tabName === 'xray') {
      refreshXRay();
    } else if (tabName === 'generate') {
      renderGenerateStage();
    }
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  function syncAllUI() {
    syncControlInputsFromConfig();
    renderDatasetPills();
    renderTrainMetrics();
    Visuals.renderLossChart($('lossCanvas'), state.model.lossHistory);
    renderTimeline();
    renderPromptChips('xrayPromptChips', (p) => {
      state.xrayPrompt = p;
      refreshXRay();
    });
    renderPromptChips('genPromptChips', (p) => {
      stopAutoGenerate();
      state.genPrompt = p;
      state.genOutput = '';
      state.genLastPicked = null;
      renderGenerateStage();
    });
    refreshXRay();
    renderGenerateStage();
  }

  function wireEvents() {
    // Navigation tabs
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.getAttribute('data-tab')));
    });

    // Training buttons
    $('toggleTrainBtn').addEventListener('click', () => {
      if (state.isTraining) stopTraining();
      else startTraining(null);
    });

    $('fast200Btn').addEventListener('click', () => startTraining(200));

    $('stepOnceBtn').addEventListener('click', () => {
      stopTraining();
      const res = state.model.trainStep(state.dataIds, 8, 1.0);
      if (MILESTONES.includes(res.step) && !state.capturedMilestones.has(res.step)) {
        captureMilestoneSnapshot(res.step, res.loss);
      }
      renderTrainMetrics();
      Visuals.renderLossChart($('lossCanvas'), state.model.lossHistory);
    });

    $('resetModelBtn').addEventListener('click', () => {
      state.config.seed = ((state.config.seed * 1103515245 + 12345) >>> 0) % 99991 + 1;
      rebuildModel({ keepPrompt: true });
    });

    $('captureSnapBtn').addEventListener('click', () => {
      const hist = state.model.lossHistory;
      const loss = hist.length > 0 ? hist[hist.length - 1].loss : null;
      captureMilestoneSnapshot(state.model.step, loss);
    });

    // Custom corpus
    $('customTextInput').addEventListener('input', updateCustomStats);
    $('applyCustomBtn').addEventListener('click', () => {
      state.customText = $('customTextInput').value;
      state.datasetId = 'custom';
      rebuildModel({ keepPrompt: false });
    });

    // Architecture & ablation switches
    const onArchChange = () => {
      state.config.usePosEmb = $('togglePosEmb').checked;
      state.config.useCausalMask = $('toggleCausalMask').checked;
      state.config.useResidual = $('toggleResidual').checked;
      state.config.dModel = Number($('selectDModel').value);
      state.config.nHeads = Number($('selectNHeads').value);
      state.config.nLayers = Number($('selectNLayers').value);
      state.config.lr = Number($('selectLr').value);
      rebuildModel({ keepPrompt: true });
    };
    ['togglePosEmb', 'toggleCausalMask', 'toggleResidual', 'selectDModel', 'selectNHeads', 'selectNLayers', 'selectLr'].forEach(
      (id) => $(id).addEventListener('change', onArchChange)
    );

    // Local save / restore weights
    $('saveWeightsBtn').addEventListener('click', () => {
      stopTraining();
      const payload = JSON.stringify({
        datasetId: state.datasetId,
        customText: state.datasetId === 'custom' ? state.customText : '',
        snapshot: state.model.exportWeights()
      });
      const ok = safeStorageSet(STORAGE_KEY, payload);
      $('storageFeedback').textContent = ok
        ? `✅ 已保存 Step ${state.model.step} 权重（${(payload.length / 1024).toFixed(0)} KB）到本机浏览器。`
        : '⚠️ 浏览器存储空间不足或处于无痕模式，无法保存（不影响正常训练）。';
    });

    $('loadWeightsBtn').addEventListener('click', () => {
      const raw = safeStorageGet(STORAGE_KEY);
      if (!raw) {
        $('storageFeedback').textContent = '本机还没有已保存的权重记录。';
        return;
      }
      try {
        const parsed = JSON.parse(raw);
        state.datasetId = parsed.datasetId || 'poems';
        if (state.datasetId === 'custom' && parsed.customText) state.customText = parsed.customText;
        Object.assign(state.config, parsed.snapshot.config);
        if (rebuildModel({ keepPrompt: false })) {
          state.model.importWeights(parsed.snapshot);
          syncAllUI();
          $('storageFeedback').textContent = `✅ 已恢复 Step ${state.model.step} 权重！`;
        }
      } catch (_) {
        $('storageFeedback').textContent = '⚠️ 已存权重格式已过期，无法恢复。';
      }
    });

    // X-Ray events
    $('xrayRunBtn').addEventListener('click', () => {
      state.xrayPrompt = $('xrayPromptInput').value;
      refreshXRay();
    });
    $('xrayPromptInput').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        state.xrayPrompt = $('xrayPromptInput').value;
        refreshXRay();
      }
    });

    $('xrayViewTabs').querySelectorAll('.seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.xrayView = btn.getAttribute('data-view');
        $('xrayViewTabs').querySelectorAll('.seg-btn').forEach((b) =>
          b.classList.toggle('is-active', b === btn)
        );
        renderXRayStation2Body();
      });
    });

    $('xrayTempSlider').addEventListener('input', (e) => {
      state.xrayTemp = Number(e.target.value);
      renderXRayStation4Probs();
    });
    $('xrayTopKSlider').addEventListener('input', (e) => {
      state.xrayTopK = Number(e.target.value);
      renderXRayStation4Probs();
    });

    // Generate events
    $('genPromptInput').addEventListener('input', (e) => {
      stopAutoGenerate();
      state.genPrompt = e.target.value;
      state.genOutput = '';
      state.genLastPicked = null;
      renderGenerateStage();
    });
    $('genTempSlider').addEventListener('input', (e) => {
      state.genTemp = Number(e.target.value);
      $('genTempVal').textContent = state.genTemp.toFixed(2);
    });
    $('genTopKSlider').addEventListener('input', (e) => {
      state.genTopK = Number(e.target.value);
      $('genTopKVal').textContent = String(state.genTopK);
    });
    $('genMaxLenSlider').addEventListener('input', (e) => {
      state.genMaxLen = Number(e.target.value);
      $('genMaxLenVal').textContent = String(state.genMaxLen);
    });

    $('genOneStepBtn').addEventListener('click', () => {
      stopAutoGenerate();
      generateSingleStep();
    });

    $('genAutoBtn').addEventListener('click', () => {
      if (state.genAutoTimer !== null) {
        stopAutoGenerate();
        return;
      }
      stopTraining();
      let remaining = state.genMaxLen;
      $('genAutoBtn').textContent = '⏹ 停止续写';
      state.genAutoTimer = setInterval(() => {
        if (remaining <= 0) {
          stopAutoGenerate();
          return;
        }
        generateSingleStep();
        remaining--;
      }, 95);
    });

    $('genResetBtn').addEventListener('click', () => {
      stopAutoGenerate();
      state.genOutput = '';
      state.genLastPicked = null;
      renderGenerateStage();
    });

    $('genInspectBtn').addEventListener('click', () => {
      stopAutoGenerate();
      state.xrayPrompt = (state.genPrompt + state.genOutput) || getDefaultPrompts()[0];
      switchTab('xray');
    });

    // Resize listener for loss chart
    window.addEventListener('resize', () => {
      if (state.activeTab === 'train' && state.model) {
        Visuals.renderLossChart($('lossCanvas'), state.model.lossHistory);
      }
    });
  }

  function registerServiceWorker() {
    if (global.__MINI_LLM_STANDALONE__) return;
    if (!('serviceWorker' in navigator)) return;
    const isSecure =
      global.location.protocol === 'https:' ||
      global.location.hostname === 'localhost' ||
      global.location.hostname === '127.0.0.1';
    if (!isSecure) return;
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }

  function init() {
    wireEvents();
    renderLabsAndCodeMap();
    rebuildModel({ keepPrompt: false });
    registerServiceWorker();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
