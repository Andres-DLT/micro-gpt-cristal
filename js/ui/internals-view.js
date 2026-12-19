/**
 * Instrumento 3: Microscopio del Bloque Transformer.
 * Muestra vectores Q[t], K[s], producto elemento a elemento Q*K, V[s],
 * las neuronas MLP tras activación GELU y las normas L2 del flujo residual.
 */

import { l2Norm } from '../engine/math.js';

/** Color divergente editorial: negativo en verde petróleo (#176962), positivo en bermellón (#c2451f). */
function divergingColor(val, maxAbs = 2.0) {
  const norm = Math.max(-1, Math.min(1, val / Math.max(maxAbs, 1e-6)));
  const a = Math.abs(norm);
  if (norm >= 0) {
    const r = Math.round(249 + (194 - 249) * a);
    const g = Math.round(246 + (69 - 246) * a);
    const b = Math.round(239 + (31 - 239) * a);
    return { bg: `rgb(${r},${g},${b})`, fg: a > 0.58 ? '#ffffff' : '#171511' };
  }
  const r = Math.round(249 + (23 - 249) * a);
  const g = Math.round(246 + (105 - 246) * a);
  const b = Math.round(239 + (98 - 239) * a);
  return { bg: `rgb(${r},${g},${b})`, fg: a > 0.58 ? '#ffffff' : '#171511' };
}

export class InternalsView {
  constructor() {
    this.qkPairLabel = document.getElementById('qk-pair-label');
    this.qkFormulaReadout = document.getElementById('qk-formula-readout');
    this.qkvInspectorEl = document.getElementById('qkv-inspector');
    this.mlpLayerLabel = document.getElementById('mlp-layer-label');
    this.mlpStatsReadout = document.getElementById('mlp-stats-readout');
    this.mlpNeuronsEl = document.getElementById('mlp-neurons');
    this.mlpHoverReadout = document.getElementById('mlp-hover-readout');
    this.residualNormsEl = document.getElementById('residual-norms');
  }

  render({ model, trace, tokenizer, activeLayer, activeHead, inspectedPos, inspectedKeyPos }) {
    const { nEmbd, ffnDim, headDim } = model.config;
    const T = trace.T;
    const t = Math.min(inspectedPos, T - 1);
    const s = Math.min(inspectedKeyPos, t);

    const tr = trace.layers[activeLayer];
    const hOff = activeHead * headDim;
    const qSlice = tr.q.subarray(t * nEmbd + hOff, t * nEmbd + hOff + headDim);
    const kSlice = tr.k.subarray(s * nEmbd + hOff, s * nEmbd + hOff + headDim);
    const vSlice = tr.v.subarray(s * nEmbd + hOff, s * nEmbd + hOff + headDim);

    const prod = new Float64Array(headDim);
    let dot = 0;
    let maxAbs = 0.5;
    for (let i = 0; i < headDim; i++) {
      prod[i] = qSlice[i] * kSlice[i];
      dot += prod[i];
      maxAbs = Math.max(maxAbs, Math.abs(qSlice[i]), Math.abs(kSlice[i]), Math.abs(prod[i]), Math.abs(vSlice[i]));
    }

    const rowOff = activeHead * T * T + t * T;
    const score = tr.scores[rowOff + s];
    const attnW = tr.attn[rowOff + s];
    const qTok = tokenizer.formatToken(trace.ids[t]);
    const kTok = tokenizer.formatToken(trace.ids[s]);

    this.qkPairLabel.textContent = `Q[${t} "${qTok}"] · K[${s} "${kTok}"]`;
    this.qkFormulaReadout.textContent = `score=${score.toFixed(2)} → α=${(attnW * 100).toFixed(1)}%`;

    this.qkvInspectorEl.innerHTML = '';
    const rows = [
      { label: `Q[${t}]`, vec: qSlice, norm: l2Norm(qSlice) },
      { label: `K[${s}]`, vec: kSlice, norm: l2Norm(kSlice) },
      { label: 'Q ⊙ K', vec: prod, norm: dot, isSum: true },
      { label: `V[${s}]`, vec: vSlice, norm: l2Norm(vSlice) },
    ];

    rows.forEach((row) => {
      const div = document.createElement('div');
      div.className = 'vec-row';

      const lbl = document.createElement('span');
      lbl.className = 'vec-label mono';
      lbl.textContent = row.label;

      const cells = document.createElement('div');
      cells.className = 'vec-cells';
      for (let i = 0; i < headDim; i++) {
        const val = row.vec[i];
        const { bg, fg } = divergingColor(val, maxAbs);
        const cell = document.createElement('div');
        cell.className = 'vec-cell mono';
        cell.style.backgroundColor = bg;
        cell.style.color = fg;
        cell.title = `${row.label}[${i}] = ${val.toFixed(4)}`;
        if (headDim <= 10) {
          cell.textContent = val.toFixed(1);
        }
        cells.appendChild(cell);
      }

      const norm = document.createElement('span');
      norm.className = 'vec-norm mono';
      norm.textContent = row.isSum ? `Σ${row.norm.toFixed(2)}` : `‖${row.norm.toFixed(1)}‖`;

      div.appendChild(lbl);
      div.appendChild(cells);
      div.appendChild(norm);
      this.qkvInspectorEl.appendChild(div);
    });

    const eq = document.createElement('div');
    eq.className = 'qkv-equation mono';
    eq.innerHTML =
      `<span>(${dot.toFixed(2)}) / √${headDim} (${Math.sqrt(headDim).toFixed(2)}) = <strong>${score.toFixed(3)}</strong></span>` +
      `<span>softmax → <strong>${(attnW * 100).toFixed(1)}%</strong></span>`;
    this.qkvInspectorEl.appendChild(eq);

    // 2. Neuronas MLP tras activación GELU
    this.mlpLayerLabel.textContent = `Capa ${activeLayer + 1} · ${ffnDim} neuronas`;
    const preSlice = tr.mlpPre.subarray(t * ffnDim, (t + 1) * ffnDim);
    const actSlice = tr.mlpAct.subarray(t * ffnDim, (t + 1) * ffnDim);

    let activeCount = 0;
    let maxAct = 0.5;
    for (let i = 0; i < ffnDim; i++) {
      if (actSlice[i] > 0.05) activeCount++;
      const a = Math.abs(actSlice[i]);
      if (a > maxAct) maxAct = a;
    }

    this.mlpStatsReadout.textContent = `activas (>0.05): ${activeCount}/${ffnDim} (${Math.round((activeCount / ffnDim) * 100)}%)`;

    this.mlpNeuronsEl.innerHTML = '';
    for (let i = 0; i < ffnDim; i++) {
      const pre = preSlice[i];
      const act = actSlice[i];
      const { bg } = divergingColor(act, maxAct);
      const cell = document.createElement('div');
      cell.className = 'mlp-cell';
      cell.style.backgroundColor = bg;
      cell.title = `Neurona #${i}: pre=${pre.toFixed(3)}, GELU=${act.toFixed(3)}`;
      cell.addEventListener('mouseenter', () => {
        this.mlpHoverReadout.textContent = `Neurona MLP #${i} · pre-GELU = ${pre >= 0 ? '+' : ''}${pre.toFixed(3)} → GELU = ${act >= 0 ? '+' : ''}${act.toFixed(3)}`;
      });
      this.mlpNeuronsEl.appendChild(cell);
    }

    // 3. Normas L2 del flujo residual en posición t
    const normStages = [
      { label: 'Emb', val: l2Norm(trace.x0, t * nEmbd, nEmbd) },
    ];
    trace.layers.forEach((ltr, l) => {
      normStages.push({ label: `L${l + 1}·Attn`, val: l2Norm(ltr.postAttn, t * nEmbd, nEmbd) });
      normStages.push({ label: `L${l + 1}·MLP`, val: l2Norm(ltr.postMlp, t * nEmbd, nEmbd) });
    });

    const maxNorm = Math.max(...normStages.map((sItem) => sItem.val), 1e-6);
    this.residualNormsEl.innerHTML = '';
    normStages.forEach((st) => {
      const item = document.createElement('div');
      item.className = 'norm-item';
      const pct = Math.min(100, (st.val / maxNorm) * 100).toFixed(1);
      item.innerHTML = `
        <span class="norm-label mono">${st.label}</span>
        <div class="norm-bar-track"><div class="norm-bar-fill" style="width: ${pct}%"></div></div>
        <span class="norm-val mono">${st.val.toFixed(2)}</span>
      `;
      this.residualNormsEl.appendChild(item);
    });
  }
}
