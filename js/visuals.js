(function (global) {
  'use strict';

  const MiniLLM = (global.MiniLLM = global.MiniLLM || {});

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatChar(ch) {
    if (ch === '\n') return '↵';
    if (ch === ' ') return '␣';
    if (ch === '\t') return '⇥';
    return ch;
  }

  function valueToColor(val, scale) {
    const s = scale && scale > 1e-6 ? scale : 0.6;
    const norm = Math.max(-1, Math.min(1, (Number.isFinite(val) ? val : 0) / s));
    if (norm >= 0) {
      // White (#f8fafc) -> Warm Coral (#ea580c)
      const r = Math.round(248 + (234 - 248) * norm);
      const g = Math.round(250 + (88 - 250) * norm);
      const b = Math.round(252 + (12 - 252) * norm);
      return `rgb(${r}, ${g}, ${b})`;
    }
    const t = -norm;
    // White (#f8fafc) -> Cobalt Blue (#2563eb)
    const r = Math.round(248 + (37 - 248) * t);
    const g = Math.round(250 + (99 - 250) * t);
    const b = Math.round(252 + (235 - 252) * t);
    return `rgb(${r}, ${g}, ${b})`;
  }

  function heatColor(weight) {
    const w = Math.max(0, Math.min(1, Number.isFinite(weight) ? weight : 0));
    // Soft pale -> Deep cobalt/amber highlight
    const r = Math.round(241 + (234 - 241) * Math.pow(w, 0.75));
    const g = Math.round(245 + (88 - 245) * Math.pow(w, 0.85));
    const b = Math.round(249 + (12 - 249) * Math.pow(w, 0.9));
    return `rgb(${r}, ${g}, ${b})`;
  }

  function renderLossChart(canvas, history) {
    if (!canvas || !canvas.getContext) return;
    const dpr = Math.min(global.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(240, Math.round(rect.width || 320));
    const cssH = Math.max(150, Math.round(rect.height || 170));
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    // Background
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, cssW, cssH);

    const padL = 42;
    const padR = 14;
    const padT = 18;
    const padB = 26;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    if (!history || history.length === 0) {
      ctx.strokeStyle = '#e2e8f0';
      ctx.lineWidth = 1;
      ctx.strokeRect(padL, padT, plotW, plotH);
      ctx.fillStyle = '#64748b';
      ctx.font = '13px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('点击上方「开始训练」或「快进 200 步」观察 Loss 下降曲线', padL + plotW / 2, padT + plotH / 2 + 4);
      return;
    }

    let minLoss = Infinity;
    let maxLoss = -Infinity;
    for (let i = 0; i < history.length; i++) {
      const l = history[i].loss;
      if (l < minLoss) minLoss = l;
      if (l > maxLoss) maxLoss = l;
    }
    const yMin = Math.max(0, Math.floor((minLoss - 0.15) * 4) / 4);
    const yMax = Math.max(yMin + 0.5, Math.ceil((maxLoss + 0.15) * 4) / 4);
    const minStep = history[0].step;
    const maxStep = Math.max(minStep + 1, history[history.length - 1].step);

    const toX = (s) => padL + ((s - minStep) / (maxStep - minStep)) * plotW;
    const toY = (l) => padT + (1 - (l - yMin) / (yMax - yMin)) * plotH;

    // Horizontal grid lines + Y labels
    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const v = yMin + ((yMax - yMin) * i) / ticks;
      const y = toY(v);
      ctx.strokeStyle = '#f1f5f9';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = '#64748b';
      ctx.fillText(v.toFixed(2), padL - 6, y + 4);
    }

    // X axis labels
    ctx.textAlign = 'left';
    ctx.fillStyle = '#64748b';
    ctx.fillText(`Step ${minStep}`, padL, cssH - 7);
    ctx.textAlign = 'right';
    ctx.fillText(`Step ${maxStep}`, padL + plotW, cssH - 7);

    // Area gradient
    const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    grad.addColorStop(0, 'rgba(37, 99, 235, 0.22)');
    grad.addColorStop(1, 'rgba(37, 99, 235, 0.01)');

    ctx.beginPath();
    ctx.moveTo(toX(history[0].step), padT + plotH);
    for (let i = 0; i < history.length; i++) {
      ctx.lineTo(toX(history[i].step), toY(history[i].loss));
    }
    ctx.lineTo(toX(history[history.length - 1].step), padT + plotH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Curve
    ctx.beginPath();
    for (let i = 0; i < history.length; i++) {
      const x = toX(history[i].step);
      const y = toY(history[i].loss);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#2563eb';
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';
    ctx.stroke();

    // Latest point dot
    const last = history[history.length - 1];
    const lx = toX(last.step);
    const ly = toY(last.loss);
    ctx.beginPath();
    ctx.arc(lx, ly, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = '#ea580c';
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }

  function renderVectorStrip(container, vec, label, subtitle) {
    if (!container) return;
    let maxAbs = 0.25;
    let sumSq = 0;
    for (let i = 0; i < vec.length; i++) {
      const a = Math.abs(vec[i]);
      if (a > maxAbs) maxAbs = a;
      sumSq += vec[i] * vec[i];
    }
    const norm = Math.sqrt(sumSq);

    const cellsHtml = vec
      .map((v, idx) => {
        const bg = valueToColor(v, maxAbs);
        const title = `维度 ${idx}: ${v >= 0 ? '+' : ''}${v.toFixed(3)}`;
        return `<span class="vec-cell" style="background:${bg}" title="${title}" data-dim="${idx}" data-val="${v.toFixed(3)}"></span>`;
      })
      .join('');

    const previewNums = vec
      .slice(0, 6)
      .map((v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`)
      .join(', ');

    container.innerHTML = `
      <div class="vec-row-head">
        <span class="vec-label">${escapeHtml(label)}</span>
        <span class="vec-meta">${subtitle ? escapeHtml(subtitle) + ' · ' : ''}模长 ${norm.toFixed(2)}</span>
      </div>
      <div class="vec-strip">${cellsHtml}</div>
      <div class="vec-nums">[${previewNums}${vec.length > 6 ? ', …' : ''}] (共 ${vec.length} 维)</div>
    `;
  }

  function renderAttentionArcs(container, tokens, weights, selectedIdx, onSelectToken) {
    if (!container) return;
    const T = tokens.length;
    const qIdx = Math.max(0, Math.min(selectedIdx, T - 1));
    const row = weights[qIdx] || [];

    const pillW = Math.max(38, Math.min(48, Math.floor(330 / Math.max(T, 1))));
    const gap = 6;
    const totalW = Math.max(320, T * pillW + (T + 1) * gap);
    const arcH = 92;
    const baseY = arcH - 6;

    const centerX = (idx) => gap + idx * (pillW + gap) + pillW / 2;
    const qX = centerX(qIdx);

    const ranked = [];
    for (let j = 0; j < T; j++) {
      ranked.push({ j, w: row[j] || 0, ch: tokens[j] });
    }
    ranked.sort((a, b) => b.w - a.w);
    const labelSet = new Set(ranked.slice(0, 3).filter((r) => r.w >= 0.08).map((r) => r.j));

    let arcsSvg = '';
    for (let j = 0; j < T; j++) {
      const w = row[j] || 0;
      if (w < 0.015) continue;
      const kX = centerX(j);
      const strokeW = (1.2 + w * 5.5).toFixed(1);
      const opacity = (0.18 + w * 0.82).toFixed(2);
      const strokeColor = j > qIdx ? '#dc2626' : '#ea580c';

      if (j === qIdx) {
        // Self-loop arc
        const loopH = 26 + w * 26;
        arcsSvg += `<path d="M ${qX - 8} ${baseY} C ${qX - 18} ${baseY - loopH}, ${qX + 18} ${baseY - loopH}, ${qX + 8} ${baseY}" fill="none" stroke="#2563eb" stroke-width="${strokeW}" stroke-opacity="${opacity}" stroke-linecap="round"/>`;
        if (labelSet.has(j)) {
          arcsSvg += `<text x="${qX}" y="${Math.max(14, baseY - loopH * 0.78)}" text-anchor="middle" font-size="11" font-weight="600" fill="#1d4ed8">${Math.round(w * 100)}%</text>`;
        }
      } else {
        const dist = Math.abs(qX - kX);
        const ctrlY = Math.max(14, baseY - Math.min(arcH - 18, 22 + dist * 0.34));
        const midX = (qX + kX) / 2;
        arcsSvg += `<path d="M ${kX} ${baseY} Q ${midX} ${ctrlY} ${qX} ${baseY}" fill="none" stroke="${strokeColor}" stroke-width="${strokeW}" stroke-opacity="${opacity}" stroke-linecap="round"/>`;
        if (labelSet.has(j)) {
          const labelY = Math.max(13, 0.5 * baseY + 0.5 * ctrlY - 3);
          arcsSvg += `<text x="${midX}" y="${labelY}" text-anchor="middle" font-size="11" font-weight="600" fill="${strokeColor}">${Math.round(w * 100)}%</text>`;
        }
      }
    }

    const pillsHtml = tokens
      .map((ch, idx) => {
        const w = row[idx] || 0;
        const isQ = idx === qIdx;
        const bg = isQ ? '#2563eb' : heatColor(w);
        const fg = isQ || w > 0.48 ? '#ffffff' : '#0f172a';
        const pct = w >= 0.01 ? `${Math.round(w * 100)}%` : '0%';
        return `
          <button type="button" class="arc-token-btn ${isQ ? 'is-selected' : ''}" data-idx="${idx}"
            style="width:${pillW}px; background:${bg}; color:${fg};">
            <span class="arc-ch">${escapeHtml(formatChar(ch))}</span>
            <span class="arc-pct">${pct}</span>
          </button>
        `;
      })
      .join('');

    const topSummary = ranked
      .filter((r) => r.w >= 0.02)
      .slice(0, 4)
      .map((r) => `<span class="chip-mini">第${r.j + 1}位「${escapeHtml(formatChar(r.ch))}」<b>${(r.w * 100).toFixed(1)}%</b></span>`)
      .join(' ');

    container.innerHTML = `
      <div class="arc-scroll">
        <div class="arc-stage" style="width:${totalW}px">
          <svg width="${totalW}" height="${arcH}" viewBox="0 0 ${totalW} ${arcH}" class="arc-svg">${arcsSvg}</svg>
          <div class="arc-pills" style="gap:${gap}px; padding:0 ${gap}px;">${pillsHtml}</div>
        </div>
      </div>
      <div class="arc-summary">
        当前查询字 <b>第${qIdx + 1}位「${escapeHtml(formatChar(tokens[qIdx]))}」</b> 最关注：${topSummary || '无明显关注'}
      </div>
    `;

    container.querySelectorAll('.arc-token-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.getAttribute('data-idx'));
        if (onSelectToken) onSelectToken(idx);
      });
    });
  }

  function renderAttentionHeatmap(container, tokens, weights, preScores, selectedCell, useCausalMask, onSelectCell) {
    if (!container) return;
    const T = tokens.length;
    const cellSize = T <= 10 ? 30 : T <= 16 ? 24 : 20;

    let html = `<div class="hm-scroll"><table class="hm-table" style="--hm-cell:${cellSize}px"><thead><tr><th class="hm-corner">Q\\K</th>`;
    for (let j = 0; j < T; j++) {
      html += `<th class="hm-col-head">${escapeHtml(formatChar(tokens[j]))}</th>`;
    }
    html += '</tr></thead><tbody>';

    for (let i = 0; i < T; i++) {
      html += `<tr><th class="hm-row-head">${escapeHtml(formatChar(tokens[i]))}</th>`;
      for (let j = 0; j < T; j++) {
        const masked = useCausalMask && j > i;
        const w = (weights[i] && weights[i][j]) || 0;
        const isSel = selectedCell && selectedCell.q === i && selectedCell.k === j;
        if (masked) {
          html += `<td class="hm-cell is-masked ${isSel ? 'is-selected' : ''}" data-q="${i}" data-k="${j}" title="未来位置被因果掩码屏蔽">×</td>`;
        } else {
          const bg = heatColor(w);
          const fg = w > 0.45 ? '#ffffff' : '#1e293b';
          const txt = w >= 0.1 ? Math.round(w * 100) : '';
          html += `<td class="hm-cell ${isSel ? 'is-selected' : ''}" data-q="${i}" data-k="${j}" style="background:${bg};color:${fg}">${txt}</td>`;
        }
      }
      html += '</tr>';
    }
    html += '</tbody></table></div>';

    let detailHtml = '<div class="hm-detail">点击矩阵中任意格子，查看对应的 Q·K/√d 原始打分与 Softmax 权重。</div>';
    if (selectedCell && selectedCell.q < T && selectedCell.k < T) {
      const q = selectedCell.q;
      const k = selectedCell.k;
      const rawScore = preScores[q] ? preScores[q][k] : 0;
      const w = weights[q] ? weights[q][k] : 0;
      const masked = useCausalMask && k > q;
      const qCh = formatChar(tokens[q]);
      const kCh = formatChar(tokens[k]);
      detailHtml = masked
        ? `<div class="hm-detail is-masked-note">第${q + 1}位「${escapeHtml(qCh)}」→ 第${k + 1}位「${escapeHtml(kCh)}」：原始点积 ${rawScore.toFixed(2)}，但因为是未来位置，<b>因果掩码设为 -∞</b>，Softmax 后权重强制为 <b>0%</b>。</div>`
        : `<div class="hm-detail">第${q + 1}位「${escapeHtml(qCh)}」关注 第${k + 1}位「${escapeHtml(kCh)}」：Q·K/√d = <b>${rawScore >= 0 ? '+' : ''}${rawScore.toFixed(2)}</b> → Softmax 权重 <b>${(w * 100).toFixed(1)}%</b>${k > q ? ' <span class="warn-inline">（偷看了未来！）</span>' : ''}</div>`;
    }

    container.innerHTML = html + detailHtml;
    container.querySelectorAll('.hm-cell').forEach((cell) => {
      cell.addEventListener('click', () => {
        const q = Number(cell.getAttribute('data-q'));
        const k = Number(cell.getAttribute('data-k'));
        if (onSelectCell) onSelectCell(q, k);
      });
    });
  }

  function renderLayerDeltas(container, tokens, layerTrace) {
    if (!container || !layerTrace) return;
    let maxVal = 0.5;
    for (let i = 0; i < tokens.length; i++) {
      maxVal = Math.max(maxVal, layerTrace.attnDeltaNorms[i] || 0, layerTrace.mlpDeltaNorms[i] || 0);
    }

    const rowsHtml = tokens
      .map((ch, i) => {
        const aVal = layerTrace.attnDeltaNorms[i] || 0;
        const mVal = layerTrace.mlpDeltaNorms[i] || 0;
        const aPct = Math.max(3, (aVal / maxVal) * 100).toFixed(1);
        const mPct = Math.max(3, (mVal / maxVal) * 100).toFixed(1);
        return `
          <div class="delta-row">
            <span class="delta-tok">${escapeHtml(formatChar(ch))}</span>
            <div class="delta-bars">
              <div class="delta-bar-line">
                <span class="delta-bar is-attn" style="width:${aPct}%"></span>
                <span class="delta-num">Attn ${aVal.toFixed(2)}</span>
              </div>
              <div class="delta-bar-line">
                <span class="delta-bar is-mlp" style="width:${mPct}%"></span>
                <span class="delta-num">MLP ${mVal.toFixed(2)}</span>
              </div>
            </div>
          </div>
        `;
      })
      .join('');

    container.innerHTML = `
      <div class="delta-legend">
        <span><i class="dot is-attn"></i> 注意力搬运变化量</span>
        <span><i class="dot is-mlp"></i> MLP 加工变化量</span>
      </div>
      <div class="delta-list">${rowsHtml}</div>
    `;
  }

  function renderProbBars(container, candidates, highlightId) {
    if (!container) return;
    const top = (candidates || []).slice(0, 8);
    if (top.length === 0) {
      container.innerHTML = '<div class="empty-hint">暂无候选概率</div>';
      return;
    }

    container.innerHTML = top
      .map((c, idx) => {
        const pct = (c.prob * 100).toFixed(1);
        const barW = Math.max(c.prob > 0 ? 2 : 0, Math.min(100, c.prob * 100)).toFixed(1);
        const isHit = highlightId !== undefined && highlightId !== null && c.id === highlightId;
        const isFiltered = c.keptByTopK === false;
        return `
          <div class="prob-row ${isHit ? 'is-hit' : ''} ${isFiltered ? 'is-cut' : ''}">
            <span class="prob-rank">${idx + 1}</span>
            <span class="prob-char">${escapeHtml(formatChar(c.char))}</span>
            <div class="prob-track">
              <div class="prob-fill" style="width:${barW}%"></div>
            </div>
            <span class="prob-pct">${pct}%</span>
            <span class="prob-logit">${c.logit >= 0 ? '+' : ''}${c.logit.toFixed(2)}</span>
            ${isHit ? '<span class="prob-hit-tag">✓ 选中</span>' : ''}
          </div>
        `;
      })
      .join('');
  }

  function renderGradBars(container, gradSummary) {
    if (!container) return;
    if (!gradSummary || gradSummary.length === 0) {
      container.innerHTML = '<div class="empty-hint">先点击「单步 +1」或「开始训练」，这里会显示最近一次反向传播传回各模块的梯度强度。</div>';
      return;
    }
    let maxNorm = 1e-6;
    for (let i = 0; i < gradSummary.length; i++) {
      if (gradSummary[i].norm > maxNorm) maxNorm = gradSummary[i].norm;
    }

    container.innerHTML = gradSummary
      .map((g) => {
        const w = Math.max(2, (g.norm / maxNorm) * 100).toFixed(1);
        return `
          <div class="grad-row">
            <div class="grad-head">
              <span>${escapeHtml(g.label)}</span>
              <span class="mono">${g.norm.toFixed(4)}</span>
            </div>
            <div class="grad-track"><div class="grad-fill" style="width:${w}%"></div></div>
          </div>
        `;
      })
      .join('');
  }

  MiniLLM.Visuals = {
    formatChar,
    valueToColor,
    heatColor,
    renderLossChart,
    renderVectorStrip,
    renderAttentionArcs,
    renderAttentionHeatmap,
    renderLayerDeltas,
    renderProbBars,
    renderGradBars
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { Visuals: MiniLLM.Visuals };
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
