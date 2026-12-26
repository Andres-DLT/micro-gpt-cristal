/**
 * Módulo unificado de visualizaciones SVG y Canvas de alta densidad (HiDPI)
 * para las 6 pestañas de Micro-GPT · Caja de Cristal.
 * Respeta dinámicamente el tema activo (Claro / Oscuro) leyendo variables CSS.
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

function palette() {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  return dark
    ? {
        dark: true,
        bg: '#23201c',
        well: '#1a1815',
        ink: '#ece7dc',
        inkSoft: '#b8b0a1',
        inkFaint: '#a19889',
        grid: 'rgba(236, 231, 220, 0.11)',
        cobalt: '#5c98dc',
        vermilion: '#e06d49',
        teal: '#49b3a9',
        ochre: '#d89b3c',
      }
    : {
        dark: false,
        bg: '#ffffff',
        well: '#f4f0e6',
        ink: '#171511',
        inkSoft: '#524d43',
        inkFaint: '#5f584c',
        grid: 'rgba(23, 21, 17, 0.09)',
        cobalt: '#1b4d89',
        vermilion: '#c2451f',
        teal: '#176962',
        ochre: '#a6690d',
      };
}

export function attentionColor(w, dark = false) {
  const v = Math.max(0, Math.min(1, w));
  if (dark) {
    const r = Math.round(35 + (92 - 35) * v);
    const g = Math.round(32 + (152 - 32) * v);
    const b = Math.round(28 + (220 - 28) * v);
    return `rgb(${r},${g},${b})`;
  }
  if (v < 0.4) {
    const t = v / 0.4;
    return `rgb(${Math.round(244 + (165 - 244) * t)},${Math.round(240 + (196 - 240) * t)},${Math.round(230 + (228 - 230) * t)})`;
  }
  const t = (v - 0.4) / 0.6;
  return `rgb(${Math.round(165 + (17 - 165) * t)},${Math.round(196 + (54 - 196) * t)},${Math.round(228 + (102 - 228) * t)})`;
}

export function divergingColor(val, maxAbs = 2.0, dark = false) {
  const norm = Math.max(-1, Math.min(1, val / Math.max(maxAbs, 1e-6)));
  const a = Math.abs(norm);
  const base = dark ? [35, 32, 28] : [249, 246, 239];
  const pos = dark ? [224, 109, 73] : [194, 69, 31];
  const neg = dark ? [73, 179, 169] : [23, 105, 98];
  const target = norm >= 0 ? pos : neg;
  const r = Math.round(base[0] + (target[0] - base[0]) * a);
  const g = Math.round(base[1] + (target[1] - base[1]) * a);
  const b = Math.round(base[2] + (target[2] - base[2]) * a);
  const fg = dark ? '#ece7dc' : a > 0.58 ? '#ffffff' : '#171511';
  return { bg: `rgb(${r},${g},${b})`, fg };
}

/* --------------------------------------------------------------------------
   1. Arcos de Atención Causal (SVG)
   -------------------------------------------------------------------------- */
export function renderAttentionArcs(svg, { model, trace, tokenizer, activeLayer, activeHead, inspectedPos, inspectedKeyPos, onSelectQuery, onSelectKey, hoverEl }) {
  const pal = palette();
  while (svg.firstChild) svg.removeChild(svg.firstChild);

  const T = trace.T;
  const width = Math.max(760, T * 54 + 48);
  const height = 228;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);

  const tr = trace.layers[activeLayer];
  const effScale = model.surgery.headScales[activeLayer][activeHead] * model.surgery.layerAttnScale[activeLayer];
  const rowOff = activeHead * T * T + inspectedPos * T;

  const padX = 42;
  const stepX = T > 1 ? (width - padX * 2) / (T - 1) : 0;
  const baseY = 176;
  const xOf = (i) => (T > 1 ? padX + i * stepX : width / 2);

  const axis = document.createElementNS(SVG_NS, 'line');
  axis.setAttribute('x1', String(padX - 18));
  axis.setAttribute('x2', String(width - padX + 18));
  axis.setAttribute('y1', String(baseY));
  axis.setAttribute('y2', String(baseY));
  axis.setAttribute('stroke', pal.grid);
  svg.appendChild(axis);

  const arcsG = document.createElementNS(SVG_NS, 'g');
  const labelsG = document.createElementNS(SVG_NS, 'g');
  const qX = xOf(inspectedPos);

  for (let s = 0; s <= inspectedPos; s++) {
    const w = tr.attn[rowOff + s];
    const sX = xOf(s);
    const isSel = s === inspectedKeyPos;
    const isSelf = s === inspectedPos;

    const path = document.createElementNS(SVG_NS, 'path');
    let apexX;
    let apexY;
    if (isSelf) {
      path.setAttribute('d', `M ${qX - 8} ${baseY - 14} C ${qX - 28} ${baseY - 72}, ${qX + 28} ${baseY - 72}, ${qX + 8} ${baseY - 14}`);
      apexX = qX;
      apexY = baseY - 64;
    } else {
      const arcH = Math.min(142, 34 + Math.abs(qX - sX) * 0.34);
      const cY = baseY - 14 - arcH;
      path.setAttribute('d', `M ${sX} ${baseY - 14} C ${sX} ${cY}, ${qX} ${cY}, ${qX} ${baseY - 14}`);
      apexX = (sX + qX) / 2;
      apexY = baseY - 14 - arcH * 0.74;
    }

    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', effScale === 0 ? pal.vermilion : isSel ? pal.vermilion : pal.cobalt);
    path.setAttribute('stroke-width', (1.1 + w * 6.0).toFixed(2));
    path.setAttribute('stroke-opacity', (effScale === 0 ? 0.28 : 0.12 + w * 0.86).toFixed(2));
    path.setAttribute('stroke-linecap', 'round');
    if (effScale === 0) path.setAttribute('stroke-dasharray', '5 4');
    path.style.cursor = 'pointer';

    const kTok = tokenizer.formatToken(trace.ids[s]);
    const qTok = tokenizer.formatToken(trace.ids[inspectedPos]);
    const score = tr.scores[rowOff + s];

    path.addEventListener('mouseenter', () => {
      if (hoverEl) hoverEl.textContent = `K[${s} "${kTok}"] → Q[${inspectedPos} "${qTok}"] · α=${(w * 100).toFixed(1)}% · score=${score.toFixed(2)}`;
    });
    path.addEventListener('click', () => onSelectKey(s));
    arcsG.appendChild(path);

    if (w >= 0.14 || isSel) {
      const txt = `${Math.round(w * 100)}%`;
      const bw = txt.length * 7 + 10;
      const bg = document.createElementNS(SVG_NS, 'rect');
      bg.setAttribute('x', String(apexX - bw / 2));
      bg.setAttribute('y', String(apexY - 10));
      bg.setAttribute('width', String(bw));
      bg.setAttribute('height', '17');
      bg.setAttribute('rx', '4');
      bg.setAttribute('fill', isSel ? pal.vermilion : pal.bg);
      bg.setAttribute('stroke', isSel ? pal.vermilion : pal.cobalt);
      bg.setAttribute('stroke-width', '1');
      labelsG.appendChild(bg);

      const lbl = document.createElementNS(SVG_NS, 'text');
      lbl.setAttribute('x', String(apexX));
      lbl.setAttribute('y', String(apexY + 2));
      lbl.setAttribute('text-anchor', 'middle');
      lbl.setAttribute('font-family', 'IBM Plex Mono, monospace');
      lbl.setAttribute('font-size', '10');
      lbl.setAttribute('font-weight', '600');
      lbl.setAttribute('fill', isSel ? '#ffffff' : pal.cobalt);
      lbl.textContent = txt;
      labelsG.appendChild(lbl);
    }
  }
  svg.appendChild(arcsG);
  svg.appendChild(labelsG);

  const nodesG = document.createElementNS(SVG_NS, 'g');
  for (let i = 0; i < T; i++) {
    const cx = xOf(i);
    const isQ = i === inspectedPos;
    const isK = i === inspectedKeyPos;
    const isFut = i > inspectedPos;
    const rawLbl = tokenizer.formatToken(trace.ids[i]);
    const lbl = rawLbl.length > 7 ? `${rawLbl.slice(0, 6)}…` : rawLbl;
    const bw = Math.max(30, lbl.length * 7.2 + 10);

    const g = document.createElementNS(SVG_NS, 'g');
    g.style.cursor = 'pointer';

    const rect = document.createElementNS(SVG_NS, 'rect');
    rect.setAttribute('x', String(cx - bw / 2));
    rect.setAttribute('y', String(baseY - 14));
    rect.setAttribute('width', String(bw));
    rect.setAttribute('height', '28');
    rect.setAttribute('rx', '6');

    if (isQ) {
      rect.setAttribute('fill', pal.ink);
      rect.setAttribute('stroke', pal.ink);
    } else if (isK) {
      rect.setAttribute('fill', pal.dark ? 'rgba(224,109,73,0.22)' : '#fae4dc');
      rect.setAttribute('stroke', pal.vermilion);
      rect.setAttribute('stroke-width', '1.6');
    } else if (isFut) {
      rect.setAttribute('fill', pal.well);
      rect.setAttribute('stroke', pal.grid);
      rect.setAttribute('stroke-dasharray', '3 2');
    } else {
      const w = tr.attn[rowOff + i];
      rect.setAttribute('fill', attentionColor(w * 0.55, pal.dark));
      rect.setAttribute('stroke', pal.grid);
    }

    const tEl = document.createElementNS(SVG_NS, 'text');
    tEl.setAttribute('x', String(cx));
    tEl.setAttribute('y', String(baseY + 4));
    tEl.setAttribute('text-anchor', 'middle');
    tEl.setAttribute('font-family', 'IBM Plex Mono, monospace');
    tEl.setAttribute('font-size', lbl.length > 4 ? '9.5' : '11.5');
    tEl.setAttribute('font-weight', '600');
    tEl.setAttribute('fill', isQ ? pal.bg : isFut ? pal.inkFaint : pal.ink);
    tEl.textContent = lbl;

    const idxEl = document.createElementNS(SVG_NS, 'text');
    idxEl.setAttribute('x', String(cx));
    idxEl.setAttribute('y', String(baseY + 28));
    idxEl.setAttribute('text-anchor', 'middle');
    idxEl.setAttribute('font-family', 'IBM Plex Mono, monospace');
    idxEl.setAttribute('font-size', '9.5');
    idxEl.setAttribute('fill', isQ ? pal.ink : isK ? pal.vermilion : pal.inkFaint);
    idxEl.textContent = isQ ? `Q${i}` : isK ? `K${i}` : String(i);

    g.appendChild(rect);
    g.appendChild(tEl);
    g.appendChild(idxEl);

    g.addEventListener('click', () => {
      if (i < inspectedPos) onSelectKey(i);
      else onSelectQuery(i);
    });
    nodesG.appendChild(g);
  }
  svg.appendChild(nodesG);
}

/* --------------------------------------------------------------------------
   2. Árbol Beam Search (3 pasos: 3 -> 2 -> 2) en SVG interactivo
   -------------------------------------------------------------------------- */
export function renderBeamTree(svg, { tree, tokenizer, onApplyPath, hoverEl, lang = 'es' }) {
  const pal = palette();
  while (svg.firstChild) svg.removeChild(svg.firstChild);

  const W = 980;
  const H = 404;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  // Aplanar hojas para asignar coordenadas Y limpias y balanceadas
  const colX = [86, 320, 600, 860];
  let leafIdx = 0;
  const assignY = (node) => {
    if (!node.children || node.children.length === 0) {
      node._y = leafIdx++;
      return node._y;
    }
    const ys = node.children.map(assignY);
    node._y = (ys[0] + ys[ys.length - 1]) / 2;
    return node._y;
  };
  const root = { label: 'prompt', children: tree.children };
  assignY(root);
  const totalLeaves = Math.max(1, leafIdx);
  const padY = 22;
  const spanY = H - padY * 2;
  const yOf = (unit) => (totalLeaves === 1 ? H / 2 : padY + (unit / (totalLeaves - 1)) * spanY);

  const edgesG = document.createElementNS(SVG_NS, 'g');
  const nodesG = document.createElementNS(SVG_NS, 'g');

  const drawNode = (node, depth, parentX, parentY, pathIds) => {
    const nx = colX[depth];
    const ny = yOf(node._y);

    if (depth > 0) {
      const edge = document.createElementNS(SVG_NS, 'path');
      const midX = (parentX + nx) / 2;
      edge.setAttribute('d', `M ${parentX + 44} ${parentY} C ${midX} ${parentY}, ${midX} ${ny}, ${nx - 54} ${ny}`);
      edge.setAttribute('fill', 'none');
      edge.setAttribute('stroke', pal.cobalt);
      edge.setAttribute('stroke-width', (1.1 + node.cumProb * 4.5).toFixed(2));
      edge.setAttribute('stroke-opacity', (0.25 + node.stepProb * 0.72).toFixed(2));
      edgesG.appendChild(edge);
    }

    const g = document.createElementNS(SVG_NS, 'g');
    const tokLabel = depth === 0 ? 'Prompt' : tokenizer.formatToken(node.tokenId);
    const shortTok = tokLabel.length > 9 ? `${tokLabel.slice(0, 8)}…` : tokLabel;
    const subTxt = depth === 0 ? `t=${tree.rootIds.length - 1}` : `${(node.stepProb * 100).toFixed(0)}% · Σ${(node.cumProb * 100).toFixed(1)}%`;

    const bw = depth === 0 ? 88 : 112;
    const bh = 25;
    const rect = document.createElementNS(SVG_NS, 'rect');
    rect.setAttribute('x', String(nx - bw / 2));
    rect.setAttribute('y', String(ny - bh / 2));
    rect.setAttribute('width', String(bw));
    rect.setAttribute('height', String(bh));
    rect.setAttribute('rx', '6');
    rect.setAttribute('fill', depth === 0 ? pal.ink : pal.bg);
    rect.setAttribute('stroke', depth === 0 ? pal.ink : node.cumProb > 0.25 ? pal.cobalt : pal.grid);
    rect.setAttribute('stroke-width', node.cumProb > 0.25 ? '1.5' : '1');

    const t1 = document.createElementNS(SVG_NS, 'text');
    t1.setAttribute('x', String(nx));
    t1.setAttribute('y', String(ny - 1));
    t1.setAttribute('text-anchor', 'middle');
    t1.setAttribute('font-family', 'IBM Plex Mono, monospace');
    t1.setAttribute('font-size', '10.5');
    t1.setAttribute('font-weight', '600');
    t1.setAttribute('fill', depth === 0 ? pal.bg : pal.ink);
    t1.textContent = shortTok;

    const t2 = document.createElementNS(SVG_NS, 'text');
    t2.setAttribute('x', String(nx));
    t2.setAttribute('y', String(ny + 10));
    t2.setAttribute('text-anchor', 'middle');
    t2.setAttribute('font-family', 'IBM Plex Mono, monospace');
    t2.setAttribute('font-size', '8.2');
    t2.setAttribute('fill', depth === 0 ? pal.bg : pal.inkFaint);
    t2.textContent = subTxt;

    g.appendChild(rect);
    g.appendChild(t1);
    g.appendChild(t2);

    if (depth > 0) {
      g.style.cursor = 'pointer';
      const fullPath = [...pathIds, node.tokenId];
      g.addEventListener('mouseenter', () => {
        if (hoverEl) {
          const decoded = tokenizer.decode(fullPath).replaceAll('\n', '↵');
          const prefix = lang === 'en' ? 'Branch' : 'Rama';
          const cumKey = lang === 'en' ? 'P_cum' : 'P_acum';
          hoverEl.textContent = `${prefix}: "${decoded}" · ${cumKey}=${(node.cumProb * 100).toFixed(2)}% (logP=${node.logProb.toFixed(2)})`;
        }
      });
      g.addEventListener('click', () => onApplyPath(fullPath));
    }

    nodesG.appendChild(g);

    if (node.children) {
      const nextPath = depth === 0 ? [] : [...pathIds, node.tokenId];
      node.children.forEach((child) => drawNode(child, depth + 1, nx, ny, nextPath));
    }
  };

  drawNode(root, 0, 0, 0, []);
  svg.appendChild(edgesG);
  svg.appendChild(nodesG);
}

/* --------------------------------------------------------------------------
   3. Mini-mapa causal de cabeza y Matriz ampliada T x T
   -------------------------------------------------------------------------- */
export function drawMiniHeadCanvas(canvas, attn, headIdx, T, isAblated = false) {
  const pal = palette();
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const cell = W / T;
  const matOff = headIdx * T * T;
  ctx.fillStyle = pal.well;
  ctx.fillRect(0, 0, W, W);

  for (let r = 0; r < T; r++) {
    for (let c = 0; c <= r; c++) {
      const w = attn[matOff + r * T + c];
      ctx.fillStyle = isAblated
        ? `rgba(224, 109, 73, ${(0.08 + w * 0.5).toFixed(2)})`
        : attentionColor(w, pal.dark);
      ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
    }
  }
}

export function drawZoomHeatmap(canvas, { model, trace, tokenizer, activeLayer, activeHead, inspectedPos, inspectedKeyPos }) {
  const pal = palette();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const size = Math.round(320 * dpr);
  if (canvas.width !== size || canvas.height !== size) {
    canvas.width = size;
    canvas.height = size;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, size, size);

  const T = trace.T;
  const pad = Math.round(36 * dpr);
  const grid = size - pad - Math.round(8 * dpr);
  const cell = grid / T;
  const tr = trace.layers[activeLayer];
  const ablated = model.surgery.headScales[activeLayer][activeHead] * model.surgery.layerAttnScale[activeLayer] === 0;
  const matOff = activeHead * T * T;

  for (let r = 0; r < T; r++) {
    for (let c = 0; c < T; c++) {
      const x = pad + c * cell;
      const y = pad + r * cell;
      if (c > r) {
        ctx.fillStyle = pal.well;
        ctx.fillRect(x, y, cell, cell);
      } else {
        const w = tr.attn[matOff + r * T + c];
        ctx.fillStyle = ablated ? `rgba(224, 109, 73, ${(0.08 + w * 0.55).toFixed(2)})` : attentionColor(w, pal.dark);
        ctx.fillRect(x, y, cell + 0.4, cell + 0.4);
      }
    }
  }

  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 1.6 * dpr;
  ctx.strokeRect(pad, pad + inspectedPos * cell, (inspectedPos + 1) * cell, cell);

  if (inspectedKeyPos <= inspectedPos) {
    ctx.strokeStyle = pal.vermilion;
    ctx.lineWidth = 2.0 * dpr;
    ctx.strokeRect(pad + inspectedKeyPos * cell + dpr, pad + inspectedPos * cell + dpr, cell - 2 * dpr, cell - 2 * dpr);
  }

  const fSize = Math.max(7.5, Math.min(10, (cell / dpr) * 0.52)) * dpr;
  ctx.font = `600 ${fSize}px "IBM Plex Mono", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (let i = 0; i < T; i++) {
    const raw = tokenizer.formatToken(trace.ids[i]);
    const tok = raw.length > 3 ? raw.slice(0, 2) : raw;
    const cPos = pad + (i + 0.5) * cell;
    ctx.fillStyle = i === inspectedKeyPos ? pal.vermilion : pal.inkSoft;
    ctx.fillText(tok, cPos, pad * 0.5);
    ctx.fillStyle = i === inspectedPos ? pal.ink : pal.inkSoft;
    ctx.fillText(tok, pad * 0.5, cPos);
  }
  ctx.restore();
  return { pad, cell, T };
}

/* --------------------------------------------------------------------------
   4. Matriz de Rastreo Causal (Etapa x Posición)
   -------------------------------------------------------------------------- */
export function drawCausalMatrix(canvas, result, tokenizer) {
  const pal = palette();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(660 * dpr);
  const H = Math.round(290 * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, W, H);

  const rows = result.matrix.length;
  const cols = result.T;
  const padL = 74 * dpr;
  const padT = 36 * dpr;
  const padR = 14 * dpr;
  const padB = 14 * dpr;
  const cellW = (W - padL - padR) / Math.max(1, cols);
  const cellH = (H - padT - padB) / Math.max(1, rows);

  for (let r = 0; r < rows; r++) {
    const row = result.matrix[r];
    for (let c = 0; c < cols; c++) {
      const val = row.cells[c].recovery;
      const x = padL + c * cellW;
      const y = padT + r * cellH;
      const { bg, fg } = divergingColor(val, 1.0, pal.dark);
      ctx.fillStyle = bg;
      ctx.fillRect(x, y, cellW - 1 * dpr, cellH - 1 * dpr);

      if (cellW > 26 * dpr && cellH > 18 * dpr) {
        ctx.fillStyle = fg;
        ctx.font = `600 ${9 * dpr}px "IBM Plex Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${Math.round(val * 100)}%`, x + cellW / 2, y + cellH / 2);
      }
    }

    ctx.fillStyle = pal.inkSoft;
    ctx.font = `600 ${10 * dpr}px "IBM Plex Mono", monospace`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(row.label, padL - 8 * dpr, padT + (r + 0.5) * cellH);
  }

  // Etiquetas de tokens (comparando clean vs corrupt)
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (let c = 0; c < cols; c++) {
    const cId = result.cleanIds[c + result.cleanShift];
    const xId = result.corruptIds[c + result.corruptShift];
    const tok = tokenizer.formatToken(cId);
    const short = tok.length > 6 ? `${tok.slice(0, 5)}…` : tok;
    const diff = cId !== xId;
    ctx.fillStyle = diff ? pal.vermilion : pal.inkSoft;
    ctx.font = `${diff ? '700' : '500'} ${9.5 * dpr}px "IBM Plex Mono", monospace`;
    ctx.fillText(short, padL + (c + 0.5) * cellW, padT * 0.52);
  }

  ctx.restore();
  return { padL, padT, cellW, cellH, rows, cols };
}

/* --------------------------------------------------------------------------
   5. Curva de Entropía por Capa (Logit Lens)
   -------------------------------------------------------------------------- */
export function drawEntropyCurve(canvas, stages, vocabSize) {
  const pal = palette();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(460 * dpr);
  const H = Math.round(290 * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, W, H);

  const padL = 52 * dpr;
  const padR = 24 * dpr;
  const padT = 26 * dpr;
  const padB = 42 * dpr;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const insetX = 18 * dpr;
  const maxH = Math.max(Math.log2(Math.max(2, vocabSize)), ...stages.map((s) => s.entropy));

  const xOf = (i) =>
    padL + insetX + (stages.length > 1 ? (i / (stages.length - 1)) * (plotW - insetX * 2) : plotW / 2);
  const yOf = (h) => padT + (1 - h / maxH) * plotH;

  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1 * dpr;
  ctx.font = `500 ${9.5 * dpr}px "IBM Plex Mono", monospace`;
  ctx.fillStyle = pal.inkFaint;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const v = (maxH * i) / 4;
    const y = yOf(v);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${v.toFixed(1)}b`, padL - 6 * dpr, y);
  }

  ctx.strokeStyle = pal.cobalt;
  ctx.lineWidth = 2.4 * dpr;
  ctx.beginPath();
  stages.forEach((st, i) => {
    const x = xOf(i);
    const y = yOf(st.entropy);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  stages.forEach((st, i) => {
    const x = xOf(i);
    const y = yOf(st.entropy);
    ctx.fillStyle = i === stages.length - 1 ? pal.vermilion : pal.cobalt;
    ctx.beginPath();
    ctx.arc(x, y, 4.2 * dpr, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = pal.ink;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(st.entropy.toFixed(2), x, y - 7 * dpr);

    ctx.fillStyle = pal.inkFaint;
    ctx.textBaseline = 'top';
    ctx.fillText(st.short, x, padT + plotH + 10 * dpr);
  });

  ctx.restore();
}

/* --------------------------------------------------------------------------
   6. Curva de Pérdida y Mapa PCA 2D Exacto
   -------------------------------------------------------------------------- */
export function drawLossChart(canvas, history, vocabSize) {
  const pal = palette();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(560 * dpr);
  const H = Math.round(270 * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, W, H);

  const padL = 46 * dpr;
  const padR = 16 * dpr;
  const padT = 18 * dpr;
  const padB = 30 * dpr;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const base = Math.log(Math.max(2, vocabSize));
  const maxStep = Math.max(10, history.length ? history[history.length - 1].step : 10);
  let maxLoss = base * 1.1;
  for (const pt of history) {
    if (pt.trainLoss > maxLoss) maxLoss = pt.trainLoss * 1.05;
    if (pt.valLoss != null && pt.valLoss > maxLoss) maxLoss = Math.min(base * 1.6, pt.valLoss * 1.05);
  }

  const xOf = (s) => padL + (s / maxStep) * plotW;
  const yOf = (l) => padT + (1 - Math.min(l, maxLoss) / maxLoss) * plotH;

  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1 * dpr;
  ctx.font = `500 ${9.5 * dpr}px "IBM Plex Mono", monospace`;
  ctx.fillStyle = pal.inkFaint;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const v = (maxLoss * i) / 4;
    const y = yOf(v);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(v.toFixed(1), padL - 6 * dpr, y);
  }

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= 4; i++) {
    const s = Math.round((maxStep * i) / 4);
    ctx.fillText(String(s), xOf(s), padT + plotH + 8 * dpr);
  }

  const yb = yOf(base);
  ctx.save();
  ctx.setLineDash([5 * dpr, 4 * dpr]);
  ctx.strokeStyle = pal.inkFaint;
  ctx.beginPath();
  ctx.moveTo(padL, yb);
  ctx.lineTo(padL + plotW, yb);
  ctx.stroke();
  ctx.restore();

  if (history.length > 0) {
    ctx.strokeStyle = pal.ochre;
    ctx.lineWidth = 2.2 * dpr;
    ctx.beginPath();
    history.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(xOf(pt.step), yOf(pt.trainLoss));
      else ctx.lineTo(xOf(pt.step), yOf(pt.trainLoss));
    });
    ctx.stroke();

    const vals = history.filter((pt) => pt.valLoss != null);
    if (vals.length) {
      ctx.strokeStyle = pal.teal;
      ctx.lineWidth = 2.0 * dpr;
      ctx.beginPath();
      vals.forEach((pt, i) => {
        if (i === 0) ctx.moveTo(xOf(pt.step), yOf(pt.valLoss));
        else ctx.lineTo(xOf(pt.step), yOf(pt.valLoss));
      });
      ctx.stroke();
    }
  }
  ctx.restore();
}

export function drawPCAMap(canvas, { pca, tokenizer, activeIds }) {
  const pal = palette();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(760 * dpr);
  const H = Math.round(420 * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, W, H);

  const padX = 44 * dpr;
  const padY = 30 * dpr;
  const cx = W / 2;
  const cy = H / 2;
  const rx = W / 2 - padX;
  const ry = H / 2 - padY;

  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1 * dpr;
  ctx.beginPath();
  ctx.moveTo(padX * 0.5, cy);
  ctx.lineTo(W - padX * 0.5, cy);
  ctx.moveTo(cx, padY * 0.5);
  ctx.lineTo(cx, H - padY * 0.5);
  ctx.stroke();

  const activeSet = new Set(activeIds);
  const nodes = [];

  pca.points.forEach((pt) => {
    const px = cx + pt.x * rx;
    const py = cy - pt.y * ry;
    const raw = tokenizer.vocab[pt.id];
    const isSpecial = pt.id <= 2 || raw === '\n' || raw === ' ';
    const isCode = /^[0-9+\-*/=()[\]{}:;.,?<>]+$/.test(raw.trim());
    const isWord = raw.trim().length > 1 && /[A-Za-zÀ-ÿ]/.test(raw);
    const color = isSpecial ? pal.ochre : isCode ? pal.teal : isWord ? pal.vermilion : pal.cobalt;
    const isActive = activeSet.has(pt.id);

    nodes.push({ id: pt.id, px, py, color });

    if (isActive) {
      ctx.strokeStyle = pal.ink;
      ctx.lineWidth = 1.6 * dpr;
      ctx.beginPath();
      ctx.arc(px, py, 8 * dpr, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(px, py, (isActive ? 4.4 : 3.2) * dpr, 0, Math.PI * 2);
    ctx.fill();

    const lbl = tokenizer.formatToken(pt.id);
    ctx.font = `${isActive ? '700' : '500'} ${10 * dpr}px "IBM Plex Mono", monospace`;
    ctx.fillStyle = isActive ? pal.ink : pal.inkSoft;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(lbl, px + 6 * dpr, py);
  });

  ctx.restore();
  return nodes;
}
