/**
 * Instrumento 2: Logit Lens (emergencia de la predicción capa por capa)
 * y Distribución de probabilidad del siguiente token con contraste de cirugía causal.
 */

import { softmax, entropyBits, klDivergenceBits } from '../engine/math.js';

export class LogitLensView {
  constructor(callbacks) {
    this.callbacks = callbacks;
    this.lensStagesEl = document.getElementById('logit-lens-stages');
    this.lensPosLabel = document.getElementById('lens-pos-label');
    this.nextTokenBarsEl = document.getElementById('next-token-bars');
    this.entropyReadout = document.getElementById('entropy-readout');
    this.surgeryBanner = document.getElementById('surgery-delta-banner');
  }

  render({ model, trace, baselineTrace, tokenizer, inspectedPos, temperature, topK }) {
    const pos = Math.min(inspectedPos, trace.T - 1);
    const curTok = tokenizer.formatToken(trace.ids[pos]);
    this.lensPosLabel.textContent = `t=${pos} ("${curTok}")`;

    // 1. Logit Lens etapa por etapa
    const stages = model.computeLogitLens(trace, pos, {
      temperature,
      topK,
      topN: 3,
    });

    this.lensStagesEl.innerHTML = '';
    stages.forEach((stage, idx) => {
      const isFinal = idx === stages.length - 1;
      const row = document.createElement('div');
      row.className = `lens-row${isFinal ? ' is-final' : ''}`;

      const meta = document.createElement('div');
      meta.className = 'lens-stage-meta';
      meta.innerHTML = `
        <span class="lens-stage-name">${stage.label}</span>
        <span class="lens-stage-sub mono">${stage.detail}</span>
      `;

      const cands = document.createElement('div');
      cands.className = 'lens-candidates';

      stage.top.forEach((cand, rank) => {
        const pill = document.createElement('div');
        pill.className = 'lens-pill mono';
        const tintAlpha = (0.04 + cand.prob * 0.32).toFixed(2);
        pill.style.backgroundColor =
          rank === 0 ? `rgba(27, 77, 137, ${tintAlpha})` : `rgba(23, 21, 17, ${(0.02 + cand.prob * 0.14).toFixed(2)})`;
        pill.innerHTML = `
          <span class="lens-pill-tok">${escapeHtml(tokenizer.formatToken(cand.id))}</span>
          <span class="lens-pill-prob">${(cand.prob * 100).toFixed(1)}%</span>
        `;
        cands.appendChild(pill);
      });

      row.appendChild(meta);
      row.appendChild(cands);
      this.lensStagesEl.appendChild(row);
    });

    // 2. Distribución final del siguiente token (con T y Top-K)
    const V = model.config.vocabSize;
    const off = pos * V;
    const logits = trace.logits.subarray(off, off + V);
    const probs = softmax(logits, temperature, topK);
    const H = entropyBits(probs);
    const maxH = Math.log2(V);
    this.entropyReadout.textContent = `H = ${H.toFixed(2)} / ${maxH.toFixed(2)} bits`;

    // Comparación con modelo sin cirugía si existe intervención activa
    let baseProbs = null;
    if (baselineTrace && model.hasActiveSurgery()) {
      const baseLogits = baselineTrace.logits.subarray(off, off + V);
      baseProbs = softmax(baseLogits, temperature, topK);
      const kl = klDivergenceBits(probs, baseProbs);

      let baseTopId = 0;
      let curTopId = 0;
      for (let v = 1; v < V; v++) {
        if (baseProbs[v] > baseProbs[baseTopId]) baseTopId = v;
        if (probs[v] > probs[curTopId]) curTopId = v;
      }
      const changed = baseTopId !== curTopId;
      this.surgeryBanner.classList.remove('hidden');
      this.surgeryBanner.innerHTML =
        `<strong>Cirugía activa:</strong> divergencia <span class="mono">D<sub>KL</sub> = ${kl.toFixed(3)} bits</span> · ` +
        `Top-1 ${changed ? `<span class="mono">${escapeHtml(tokenizer.formatToken(baseTopId))} → ${escapeHtml(tokenizer.formatToken(curTopId))}</span>` : `se mantiene en <span class="mono">${escapeHtml(tokenizer.formatToken(curTopId))}</span> (${(baseProbs[curTopId] * 100).toFixed(1)}% → ${(probs[curTopId] * 100).toFixed(1)}%)`}. ` +
        `<span class="muted-note">La marca roja indica la probabilidad original.</span>`;
    } else {
      this.surgeryBanner.classList.add('hidden');
    }

    // Ordenar top 8 candidatos
    const ranked = [];
    for (let v = 0; v < V; v++) {
      ranked.push({ id: v, prob: probs[v], logit: logits[v], baseProb: baseProbs ? baseProbs[v] : null });
    }
    ranked.sort((a, b) => b.prob - a.prob || b.logit - a.logit);

    this.nextTokenBarsEl.innerHTML = '';
    ranked.slice(0, 8).forEach((item) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'prob-row';
      btn.title = 'Haz clic para añadir este token al final del prompt';

      const tokLabel = tokenizer.formatToken(item.id);
      const pct = (item.prob * 100).toFixed(1);
      const barWidth = Math.max(1.5, item.prob * 100).toFixed(1);
      const baseMarker =
        item.baseProb !== null
          ? `<span class="prob-fill-baseline" style="left: ${(item.baseProb * 100).toFixed(1)}%"></span>`
          : '';

      btn.innerHTML = `
        <span class="prob-tok mono">${escapeHtml(tokLabel)}</span>
        <span class="prob-track">
          <span class="prob-fill" style="width: ${barWidth}%"></span>
          ${baseMarker}
        </span>
        <span class="prob-pct mono">${pct}%</span>
        <span class="prob-logit mono">${item.logit >= 0 ? '+' : ''}${item.logit.toFixed(2)}</span>
      `;

      btn.addEventListener('click', () => {
        this.callbacks.onAppendToken(item.id);
      });

      this.nextTokenBarsEl.appendChild(btn);
    });
  }
}

function escapeHtml(str) {
  return str
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}
