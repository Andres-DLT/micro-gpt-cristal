/**
 * Instrumento 4: Curva de pérdida en vivo (Train vs Val vs ln(V))
 * y proyección PCA 2D en tiempo real de la tabla de embeddings W_te.
 */

import { computePCA2D } from '../engine/math.js';

const VOWELS = new Set(['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U', 'á', 'é', 'í', 'ó', 'ú']);
const DIGITS_OPS = new Set('0123456789+-*/=()[]{}<>%:.,'.split(''));

function tokenCategory(tok, id, bosId, eosId) {
  if (id === bosId || id === eosId || tok === ' ' || tok === '\n') {
    return { label: 'especial', color: '#a6690d' };
  }
  if (VOWELS.has(tok)) return { label: 'vocal', color: '#c2451f' };
  if (DIGITS_OPS.has(tok)) return { label: 'operador/dígito', color: '#176962' };
  return { label: 'consonante', color: '#1b4d89' };
}

export class ChartsView {
  constructor() {
    this.lossCanvas = document.getElementById('loss-chart');
    this.pcaCanvas = document.getElementById('pca-chart');
    this.pcaVarianceEl = document.getElementById('pca-variance-readout');
    this.pcaHoverEl = document.getElementById('pca-hover-readout');

    this._pcaNodes = [];
    this._lastModel = null;
    this._lastTokenizer = null;

    this._bindPcaHover();
  }

  _bindPcaHover() {
    const canvas = this.pcaCanvas;
    canvas.addEventListener('mousemove', (ev) => {
      if (!this._pcaNodes.length || !this._lastModel || !this._lastTokenizer) return;
      const rect = canvas.getBoundingClientRect();
      const sx = canvas.width / rect.width;
      const sy = canvas.height / rect.height;
      const mx = (ev.clientX - rect.left) * sx;
      const my = (ev.clientY - rect.top) * sy;

      let best = null;
      let bestDist = Infinity;
      for (const node of this._pcaNodes) {
        const dx = node.px - mx;
        const dy = node.py - my;
        const d = Math.hypot(dx, dy);
        if (d < bestDist) {
          bestDist = d;
          best = node;
        }
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (!best || bestDist > 18 * dpr) {
        this.pcaHoverEl.textContent =
          'Pasa el cursor por un token en el mapa para ver sus vecinos más cercanos por similitud coseno.';
        return;
      }

      const neighbors = this._nearestNeighbors(best.id, 4);
      const tokStr = this._lastTokenizer.formatToken(best.id);
      const nStr = neighbors
        .map((n) => `"${this._lastTokenizer.formatToken(n.id)}" (${n.sim.toFixed(2)})`)
        .join(', ');
      this.pcaHoverEl.textContent = `Token "${tokStr}" (${best.cat.label}) · vecinos en R^${this._lastModel.config.nEmbd}: ${nStr}`;
    });
  }

  _nearestNeighbors(targetId, k = 4) {
    const { vocabSize, nEmbd } = this._lastModel.config;
    const wte = this._lastModel.wte.data;
    const tOff = targetId * nEmbd;
    let tNorm = 0;
    for (let d = 0; d < nEmbd; d++) tNorm += wte[tOff + d] ** 2;
    tNorm = Math.sqrt(tNorm) || 1;

    const sims = [];
    for (let v = 0; v < vocabSize; v++) {
      if (v === targetId) continue;
      const vOff = v * nEmbd;
      let dot = 0;
      let vNorm = 0;
      for (let d = 0; d < nEmbd; d++) {
        dot += wte[tOff + d] * wte[vOff + d];
        vNorm += wte[vOff + d] ** 2;
      }
      vNorm = Math.sqrt(vNorm) || 1;
      sims.push({ id: v, sim: dot / (tNorm * vNorm) });
    }
    sims.sort((a, b) => b.sim - a.sim);
    return sims.slice(0, k);
  }

  renderLoss(history, vocabSize) {
    const canvas = this.lossCanvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(540 * dpr);
    const H = Math.round(260 * dpr);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }

    const ctx = canvas.getContext('2d');
    ctx.save();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);

    const padL = 48 * dpr;
    const padR = 18 * dpr;
    const padT = 18 * dpr;
    const padB = 32 * dpr;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const uniformBase = Math.log(Math.max(vocabSize, 2));
    const maxStep = Math.max(10, history.length ? history[history.length - 1].step : 10);
    let maxLoss = uniformBase * 1.12;
    for (const pt of history) {
      if (pt.trainLoss > maxLoss) maxLoss = pt.trainLoss * 1.06;
      if (pt.valLoss !== null && pt.valLoss !== undefined && pt.valLoss > maxLoss) {
        maxLoss = Math.min(uniformBase * 1.8, pt.valLoss * 1.06);
      }
    }

    const xOf = (step) => padL + (step / maxStep) * plotW;
    const yOf = (loss) => padT + (1 - Math.min(loss, maxLoss) / maxLoss) * plotH;

    // Líneas horizontales suaves de referencia
    ctx.strokeStyle = 'rgba(23, 21, 17, 0.08)';
    ctx.lineWidth = 1 * dpr;
    ctx.font = `500 ${10 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#7c7568';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const v = (maxLoss * i) / yTicks;
      const y = yOf(v);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillText(v.toFixed(1), padL - 8 * dpr, y);
    }

    // Eje X (pasos)
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= 4; i++) {
      const s = Math.round((maxStep * i) / 4);
      const x = xOf(s);
      ctx.fillText(String(s), x, padT + plotH + 8 * dpr);
    }

    // Línea base de azar uniforme ln(V)
    const yBase = yOf(uniformBase);
    ctx.save();
    ctx.setLineDash([5 * dpr, 4 * dpr]);
    ctx.strokeStyle = 'rgba(124, 117, 104, 0.75)';
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath();
    ctx.moveTo(padL, yBase);
    ctx.lineTo(padL + plotW, yBase);
    ctx.stroke();
    ctx.restore();

    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = '#7c7568';
    ctx.fillText(`ln(${vocabSize})=${uniformBase.toFixed(2)}`, padL + plotW - 4 * dpr, yBase - 4 * dpr);

    if (history.length > 0) {
      // Curva de pérdida de entrenamiento (ocre)
      ctx.strokeStyle = '#a6690d';
      ctx.lineWidth = 2.2 * dpr;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      history.forEach((pt, i) => {
        const x = xOf(pt.step);
        const y = yOf(pt.trainLoss);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Curva de validación (verde petróleo)
      const valPoints = history.filter((pt) => pt.valLoss !== null && pt.valLoss !== undefined);
      if (valPoints.length > 0) {
        ctx.strokeStyle = '#176962';
        ctx.lineWidth = 2.0 * dpr;
        ctx.beginPath();
        valPoints.forEach((pt, i) => {
          const x = xOf(pt.step);
          const y = yOf(pt.valLoss);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }

      // Punto final destacado
      const last = history[history.length - 1];
      ctx.fillStyle = '#a6690d';
      ctx.beginPath();
      ctx.arc(xOf(last.step), yOf(last.trainLoss), 3.8 * dpr, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  renderPCA(model, tokenizer, activeIds = []) {
    this._lastModel = model;
    this._lastTokenizer = tokenizer;

    const canvas = this.pcaCanvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(540 * dpr);
    const H = Math.round(260 * dpr);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }

    const { vocabSize, nEmbd } = model.config;
    const { points, explained } = computePCA2D(model.wte.data, vocabSize, nEmbd);
    const totalPct = Math.round((explained[0] + explained[1]) * 100);
    this.pcaVarianceEl.textContent = `PC1 ${Math.round(explained[0] * 100)}% + PC2 ${Math.round(explained[1] * 100)}% (${totalPct}%)`;

    const ctx = canvas.getContext('2d');
    ctx.save();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);

    const padX = 34 * dpr;
    const padY = 26 * dpr;
    const cx = W / 2;
    const cy = H / 2;
    const rx = W / 2 - padX;
    const ry = H / 2 - padY;

    // Ejes centrales sutiles PC1 / PC2
    ctx.strokeStyle = 'rgba(23, 21, 17, 0.1)';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(padX * 0.6, cy);
    ctx.lineTo(W - padX * 0.6, cy);
    ctx.moveTo(cx, padY * 0.6);
    ctx.lineTo(cx, H - padY * 0.6);
    ctx.stroke();

    ctx.font = `500 ${9.5 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#8a8275';
    ctx.textAlign = 'right';
    ctx.fillText('PC1', W - 10 * dpr, cy - 5 * dpr);
    ctx.textAlign = 'left';
    ctx.fillText('PC2', cx + 6 * dpr, 16 * dpr);

    const activeSet = new Set(activeIds);
    this._pcaNodes = [];

    // Dibujar nodos y etiquetas
    points.forEach((pt) => {
      const px = cx + pt.x * rx;
      const py = cy - pt.y * ry;
      const rawTok = tokenizer.vocab[pt.id];
      const cat = tokenCategory(rawTok, pt.id, tokenizer.bosId, tokenizer.eosId);
      const isActive = activeSet.has(pt.id);

      this._pcaNodes.push({ id: pt.id, px, py, cat });

      if (isActive) {
        ctx.strokeStyle = '#171511';
        ctx.lineWidth = 1.6 * dpr;
        ctx.beginPath();
        ctx.arc(px, py, 8.5 * dpr, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle = cat.color;
      ctx.beginPath();
      ctx.arc(px, py, (isActive ? 4.4 : 3.3) * dpr, 0, Math.PI * 2);
      ctx.fill();

      const label = tokenizer.formatToken(pt.id);
      ctx.font = `${isActive ? '600' : '500'} ${10.5 * dpr}px "JetBrains Mono", monospace`;
      ctx.fillStyle = isActive ? '#171511' : 'rgba(23, 21, 17, 0.78)';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, px + 6.5 * dpr, py - 1 * dpr);
    });

    // Leyenda compacta inferior izquierda
    const legend = [
      { name: 'Vocal', color: '#c2451f' },
      { name: 'Consonante', color: '#1b4d89' },
      { name: 'Dígito/Op', color: '#176962' },
      { name: 'Especial', color: '#a6690d' },
    ];
    let lx = 12 * dpr;
    const ly = H - 12 * dpr;
    ctx.font = `500 ${9.5 * dpr}px "IBM Plex Sans", sans-serif`;
    ctx.textBaseline = 'middle';
    legend.forEach((item) => {
      ctx.fillStyle = item.color;
      ctx.beginPath();
      ctx.arc(lx + 4 * dpr, ly, 3.2 * dpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#544f45';
      ctx.textAlign = 'left';
      ctx.fillText(item.name, lx + 11 * dpr, ly);
      lx += (ctx.measureText(item.name).width + 22 * dpr);
    });

    ctx.restore();
  }
}
