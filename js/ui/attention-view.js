/**
 * Instrumento 1: Flujo de Atención Causal (Arcos SVG), Atlas completo de cabezas
 * (L x H mini-mapas con controles de cirugía) y Matriz causal ampliada T x T.
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

/** Rampa de color azul cobalto editorial para pesos de atención en [0, 1]. */
export function attentionColor(w) {
  const v = Math.max(0, Math.min(1, w));
  // De papel archivo (#f6f3ec) -> azul suave (#a9c6e6) -> cobalto (#1b4d89) -> azul noche (#0d2544)
  if (v < 0.35) {
    const t = v / 0.35;
    const r = Math.round(246 + (169 - 246) * t);
    const g = Math.round(243 + (198 - 243) * t);
    const b = Math.round(236 + (230 - 236) * t);
    return `rgb(${r},${g},${b})`;
  }
  if (v < 0.75) {
    const t = (v - 0.35) / 0.4;
    const r = Math.round(169 + (27 - 169) * t);
    const g = Math.round(198 + (77 - 198) * t);
    const b = Math.round(230 + (137 - 230) * t);
    return `rgb(${r},${g},${b})`;
  }
  const t = (v - 0.75) / 0.25;
  const r = Math.round(27 + (13 - 27) * t);
  const g = Math.round(77 + (37 - 77) * t);
  const b = Math.round(137 + (68 - 137) * t);
  return `rgb(${r},${g},${b})`;
}

export class AttentionView {
  constructor(callbacks) {
    this.callbacks = callbacks;
    this.svg = document.getElementById('attention-arcs-svg');
    this.atlasEl = document.getElementById('head-atlas');
    this.atlasDimsEl = document.getElementById('atlas-dims');
    this.heatmapCanvas = document.getElementById('attention-heatmap');
    this.arcHoverEl = document.getElementById('arc-hover-readout');
    this.heatmapHoverEl = document.getElementById('heatmap-hover-readout');
    this.activeHeadBadge = document.getElementById('active-head-badge');
    this.btnResetSurgery = document.getElementById('btn-reset-surgery');

    this._lastState = null;
    this._heatmapGeom = null;
    this._atlasKey = '';

    this._bindHeatmapEvents();
  }

  _bindHeatmapEvents() {
    const canvas = this.heatmapCanvas;
    const getCell = (ev) => {
      if (!this._lastState || !this._heatmapGeom) return null;
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const x = (ev.clientX - rect.left) * scaleX;
      const y = (ev.clientY - rect.top) * scaleY;
      const { pad, cell, T } = this._heatmapGeom;
      const col = Math.floor((x - pad) / cell);
      const row = Math.floor((y - pad) / cell);
      if (row < 0 || row >= T || col < 0 || col >= T) return null;
      return { row, col };
    };

    canvas.addEventListener('mousemove', (ev) => {
      const hit = getCell(ev);
      if (!hit || !this._lastState) return;
      const { trace, tokenizer, activeLayer, activeHead } = this._lastState;
      const T = trace.T;
      const qTok = tokenizer.formatToken(trace.ids[hit.row]);
      const kTok = tokenizer.formatToken(trace.ids[hit.col]);
      if (hit.col > hit.row) {
        this.heatmapHoverEl.textContent = `Q[${hit.row} "${qTok}"] → K[${hit.col} "${kTok}"] enmascarado (−∞)`;
        return;
      }
      const tr = trace.layers[activeLayer];
      const idx = activeHead * T * T + hit.row * T + hit.col;
      const w = tr.attn[idx];
      const sc = tr.scores[idx];
      this.heatmapHoverEl.textContent = `Q[${hit.row} "${qTok}"] → K[${hit.col} "${kTok}"] · α=${(w * 100).toFixed(1)}% · score=${sc.toFixed(2)}`;
    });

    canvas.addEventListener('mouseleave', () => {
      this.heatmapHoverEl.textContent = 'Triángulo superior enmascarado (−∞)';
    });

    canvas.addEventListener('click', (ev) => {
      const hit = getCell(ev);
      if (!hit) return;
      if (hit.col <= hit.row) {
        this.callbacks.onSelectQueryAndKey(hit.row, hit.col);
      } else {
        this.callbacks.onSelectQueryPos(hit.row);
      }
    });
  }

  render(state) {
    this._lastState = state;
    const { model, trace, activeLayer, activeHead } = state;
    const headScale = model.headScales[activeLayer]?.[activeHead] ?? 1;
    const scaleTag = headScale === 0 ? ' · SILENCIADA (0×)' : headScale > 1 ? ` · ${headScale}×` : '';
    this.activeHeadBadge.textContent = `Capa ${activeLayer + 1} · Cabeza ${activeHead + 1}${scaleTag}`;
    this.atlasDimsEl.textContent = `${model.config.nLayer} × ${model.config.nHead}`;
    this.btnResetSurgery.classList.toggle('hidden', !model.hasActiveSurgery());

    this._renderArcs(state);
    this._renderAtlas(state);
    this._renderHeatmap(state);
  }

  _renderArcs({ model, trace, tokenizer, activeLayer, activeHead, inspectedPos, inspectedKeyPos }) {
    const svg = this.svg;
    while (svg.firstChild) svg.removeChild(svg.firstChild);

    const T = trace.T;
    const width = Math.max(760, T * 44 + 48);
    const height = 224;
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);

    const tr = trace.layers[activeLayer];
    const headScale = model.headScales[activeLayer]?.[activeHead] ?? 1;
    const rowOff = activeHead * T * T + inspectedPos * T;

    const padX = 36;
    const stepX = T > 1 ? (width - padX * 2) / (T - 1) : 0;
    const baseY = 174;
    const xOf = (i) => (T > 1 ? padX + i * stepX : width / 2);

    // Línea base sutil
    const axis = document.createElementNS(SVG_NS, 'line');
    axis.setAttribute('x1', String(padX - 14));
    axis.setAttribute('x2', String(width - padX + 14));
    axis.setAttribute('y1', String(baseY));
    axis.setAttribute('y2', String(baseY));
    axis.setAttribute('stroke', 'rgba(23,21,17,0.12)');
    axis.setAttribute('stroke-width', '1');
    svg.appendChild(axis);

    // Dibujar arcos de s -> t para s <= inspectedPos
    const arcsGroup = document.createElementNS(SVG_NS, 'g');
    const labelsGroup = document.createElementNS(SVG_NS, 'g');
    const qX = xOf(inspectedPos);

    for (let s = 0; s <= inspectedPos; s++) {
      const w = tr.attn[rowOff + s];
      const sX = xOf(s);
      const isSelectedKey = s === inspectedKeyPos;
      const isSelf = s === inspectedPos;

      const path = document.createElementNS(SVG_NS, 'path');
      let apexX;
      let apexY;

      if (isSelf) {
        // Bucle compacto de auto-atención sobre el propio token t
        const loopR = 26;
        path.setAttribute(
          'd',
          `M ${qX - 8} ${baseY - 14} C ${qX - loopR} ${baseY - 68}, ${qX + loopR} ${baseY - 68}, ${qX + 8} ${baseY - 14}`
        );
        apexX = qX;
        apexY = baseY - 62;
      } else {
        const dist = Math.abs(qX - sX);
        const arcH = Math.min(138, 34 + dist * 0.34);
        const cY = baseY - 14 - arcH;
        path.setAttribute(
          'd',
          `M ${sX} ${baseY - 14} C ${sX} ${cY}, ${qX} ${cY}, ${qX} ${baseY - 14}`
        );
        apexX = (sX + qX) / 2;
        apexY = baseY - 14 - arcH * 0.74;
      }

      const strokeColor =
        headScale === 0
          ? 'rgba(194, 69, 31, 0.45)'
          : isSelectedKey
            ? '#c2451f'
            : '#1b4d89';

      path.setAttribute('fill', 'none');
      path.setAttribute('stroke', strokeColor);
      path.setAttribute('stroke-width', (1.1 + w * 6.2).toFixed(2));
      path.setAttribute('stroke-opacity', (headScale === 0 ? 0.25 : 0.1 + w * 0.88).toFixed(2));
      path.setAttribute('stroke-linecap', 'round');
      if (headScale === 0) path.setAttribute('stroke-dasharray', '5 4');
      path.style.cursor = 'pointer';

      const kTok = tokenizer.formatToken(trace.ids[s]);
      const qTok = tokenizer.formatToken(trace.ids[inspectedPos]);
      const score = tr.scores[rowOff + s];

      path.addEventListener('mouseenter', () => {
        this.arcHoverEl.textContent = `K[${s} "${kTok}"] → Q[${inspectedPos} "${qTok}"] · α=${(w * 100).toFixed(1)}% · score=${score.toFixed(2)}`;
      });
      path.addEventListener('click', () => {
        this.callbacks.onSelectKeyPos(s);
      });

      arcsGroup.appendChild(path);

      // Etiqueta de porcentaje en el ápice para arcos relevantes o el seleccionado
      if (w >= 0.14 || isSelectedKey) {
        const pillBg = document.createElementNS(SVG_NS, 'rect');
        const text = `${Math.round(w * 100)}%`;
        const boxW = text.length * 7 + 10;
        pillBg.setAttribute('x', String(apexX - boxW / 2));
        pillBg.setAttribute('y', String(apexY - 11));
        pillBg.setAttribute('width', String(boxW));
        pillBg.setAttribute('height', '18');
        pillBg.setAttribute('rx', '4');
        pillBg.setAttribute('fill', isSelectedKey ? '#c2451f' : '#fcfbf7');
        pillBg.setAttribute('stroke', isSelectedKey ? '#c2451f' : 'rgba(27,77,137,0.35)');
        pillBg.setAttribute('stroke-width', '1');
        labelsGroup.appendChild(pillBg);

        const lbl = document.createElementNS(SVG_NS, 'text');
        lbl.setAttribute('x', String(apexX));
        lbl.setAttribute('y', String(apexY + 2));
        lbl.setAttribute('text-anchor', 'middle');
        lbl.setAttribute('font-family', 'JetBrains Mono, monospace');
        lbl.setAttribute('font-size', '10.5');
        lbl.setAttribute('font-weight', '600');
        lbl.setAttribute('fill', isSelectedKey ? '#ffffff' : '#1b4d89');
        lbl.textContent = text;
        labelsGroup.appendChild(lbl);
      }
    }

    svg.appendChild(arcsGroup);
    svg.appendChild(labelsGroup);

    // Nodos de token en la parte inferior
    const nodesGroup = document.createElementNS(SVG_NS, 'g');
    for (let i = 0; i < T; i++) {
      const cx = xOf(i);
      const isQuery = i === inspectedPos;
      const isKey = i === inspectedKeyPos;
      const isFuture = i > inspectedPos;
      const label = tokenizer.formatToken(trace.ids[i]);
      const boxW = Math.max(28, label.length * 8 + 12);

      const g = document.createElementNS(SVG_NS, 'g');
      g.style.cursor = 'pointer';

      const rect = document.createElementNS(SVG_NS, 'rect');
      rect.setAttribute('x', String(cx - boxW / 2));
      rect.setAttribute('y', String(baseY - 14));
      rect.setAttribute('width', String(boxW));
      rect.setAttribute('height', '28');
      rect.setAttribute('rx', '6');

      if (isQuery) {
        rect.setAttribute('fill', '#171511');
        rect.setAttribute('stroke', '#171511');
      } else if (isKey) {
        rect.setAttribute('fill', '#fae4dc');
        rect.setAttribute('stroke', '#c2451f');
        rect.setAttribute('stroke-width', '1.6');
      } else if (isFuture) {
        rect.setAttribute('fill', '#f4f0e6');
        rect.setAttribute('stroke', 'rgba(23,21,17,0.14)');
        rect.setAttribute('stroke-dasharray', '3 2');
      } else {
        const w = tr.attn[rowOff + i];
        rect.setAttribute('fill', attentionColor(w * 0.55));
        rect.setAttribute('stroke', 'rgba(23,21,17,0.22)');
      }

      const txt = document.createElementNS(SVG_NS, 'text');
      txt.setAttribute('x', String(cx));
      txt.setAttribute('y', String(baseY + 4));
      txt.setAttribute('text-anchor', 'middle');
      txt.setAttribute('font-family', 'JetBrains Mono, monospace');
      txt.setAttribute('font-size', label.length > 2 ? '10' : '12.5');
      txt.setAttribute('font-weight', '600');
      txt.setAttribute('fill', isQuery ? '#fcfbf7' : isFuture ? '#9c9486' : '#171511');
      txt.textContent = label;

      const idxTxt = document.createElementNS(SVG_NS, 'text');
      idxTxt.setAttribute('x', String(cx));
      idxTxt.setAttribute('y', String(baseY + 28));
      idxTxt.setAttribute('text-anchor', 'middle');
      idxTxt.setAttribute('font-family', 'JetBrains Mono, monospace');
      idxTxt.setAttribute('font-size', '9.5');
      idxTxt.setAttribute('fill', isQuery ? '#171511' : isKey ? '#c2451f' : '#8a8275');
      idxTxt.textContent = isQuery ? `Q${i}` : isKey ? `K${i}` : String(i);

      g.appendChild(rect);
      g.appendChild(txt);
      g.appendChild(idxTxt);

      g.addEventListener('click', () => {
        if (i <= inspectedPos && i !== inspectedPos) {
          this.callbacks.onSelectKeyPos(i);
        } else {
          this.callbacks.onSelectQueryPos(i);
        }
      });

      g.addEventListener('mouseenter', () => {
        if (i > inspectedPos) {
          this.arcHoverEl.textContent = `Token [${i} "${label}"] está en el futuro respecto a Q[${inspectedPos}] (enmascarado causalmente)`;
        } else {
          const w = tr.attn[rowOff + i];
          this.arcHoverEl.textContent = `Clave [${i} "${label}"] recibe α=${(w * 100).toFixed(1)}% de atención desde Q[${inspectedPos}] (clic para inspeccionar Q·K)`;
        }
      });

      nodesGroup.appendChild(g);
    }

    svg.appendChild(nodesGroup);
  }

  _renderAtlas({ model, trace, activeLayer, activeHead }) {
    const { nLayer, nHead } = model.config;
    const key = `${nLayer}x${nHead}`;

    if (this._atlasKey !== key) {
      this._atlasKey = key;
      this.atlasEl.style.setProperty('--heads-per-row', String(nHead));
      this.atlasEl.innerHTML = '';

      for (let l = 0; l < nLayer; l++) {
        for (let h = 0; h < nHead; h++) {
          const tile = document.createElement('div');
          tile.className = 'head-tile';
          tile.dataset.layer = String(l);
          tile.dataset.head = String(h);

          const top = document.createElement('div');
          top.className = 'head-tile-top mono';
          top.innerHTML = `<span>L${l + 1}·H${h + 1}</span><span class="head-ent"></span>`;

          const canvas = document.createElement('canvas');
          canvas.width = 72;
          canvas.height = 72;

          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'head-surgery-btn';
          btn.title = 'Alternar cirugía causal: 1× normal → 0× silenciada → 2× amplificada';
          btn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this.callbacks.onCycleHeadScale(l, h);
          });

          tile.addEventListener('click', () => {
            this.callbacks.onSelectHead(l, h);
          });

          tile.appendChild(top);
          tile.appendChild(canvas);
          tile.appendChild(btn);
          this.atlasEl.appendChild(tile);
        }
      }
    }

    const T = trace.T;
    const tiles = this.atlasEl.querySelectorAll('.head-tile');

    tiles.forEach((tile) => {
      const l = Number(tile.dataset.layer);
      const h = Number(tile.dataset.head);
      const scale = model.headScales[l][h];
      const isActive = l === activeLayer && h === activeHead;

      tile.classList.toggle('is-active', isActive);
      tile.classList.toggle('is-ablated', scale === 0);

      const btn = tile.querySelector('.head-surgery-btn');
      btn.classList.remove('scale-zero', 'scale-boost');
      if (scale === 0) {
        btn.textContent = '0× OFF';
        btn.classList.add('scale-zero');
      } else if (scale > 1) {
        btn.textContent = `${scale}× AMP`;
        btn.classList.add('scale-boost');
      } else {
        btn.textContent = '1× activa';
      }

      // Entropía media normalizada (indicador de foco de la cabeza)
      const tr = trace.layers[l];
      const matOff = h * T * T;
      let maxFocus = 0;
      const lastRowOff = matOff + (T - 1) * T;
      for (let s = 0; s < T; s++) {
        if (tr.attn[lastRowOff + s] > maxFocus) maxFocus = tr.attn[lastRowOff + s];
      }
      tile.querySelector('.head-ent').textContent = `${Math.round(maxFocus * 100)}%`;

      // Dibujar mini-mapa causal
      const canvas = tile.querySelector('canvas');
      const ctx = canvas.getContext('2d');
      const W = canvas.width;
      const cell = W / T;
      ctx.fillStyle = '#f4f0e6';
      ctx.fillRect(0, 0, W, W);

      for (let r = 0; r < T; r++) {
        for (let c = 0; c <= r; c++) {
          const w = tr.attn[matOff + r * T + c];
          ctx.fillStyle = scale === 0 ? `rgba(194, 69, 31, ${(0.08 + w * 0.45).toFixed(2)})` : attentionColor(w);
          ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
    });
  }

  _renderHeatmap({ model, trace, tokenizer, activeLayer, activeHead, inspectedPos, inspectedKeyPos }) {
    const canvas = this.heatmapCanvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const displaySize = 340;
    const size = Math.round(displaySize * dpr);
    if (canvas.width !== size || canvas.height !== size) {
      canvas.width = size;
      canvas.height = size;
    }

    const ctx = canvas.getContext('2d');
    ctx.save();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, size, size);

    const T = trace.T;
    const pad = Math.round(34 * dpr);
    const gridSize = size - pad - Math.round(10 * dpr);
    const cell = gridSize / T;
    this._heatmapGeom = { pad, cell, T };

    const tr = trace.layers[activeLayer];
    const scale = model.headScales[activeLayer][activeHead];
    const matOff = activeHead * T * T;

    // Celdas
    for (let r = 0; r < T; r++) {
      for (let c = 0; c < T; c++) {
        const x = pad + c * cell;
        const y = pad + r * cell;
        if (c > r) {
          // Triángulo superior enmascarado
          ctx.fillStyle = '#f4f0e6';
          ctx.fillRect(x, y, cell, cell);
          ctx.strokeStyle = 'rgba(23, 21, 17, 0.08)';
          ctx.lineWidth = 1 * dpr;
          ctx.beginPath();
          ctx.moveTo(x + 2 * dpr, y + cell - 2 * dpr);
          ctx.lineTo(x + cell - 2 * dpr, y + 2 * dpr);
          ctx.stroke();
        } else {
          const w = tr.attn[matOff + r * T + c];
          ctx.fillStyle =
            scale === 0
              ? `rgba(194, 69, 31, ${(0.07 + w * 0.52).toFixed(2)})`
              : attentionColor(w);
          ctx.fillRect(x, y, cell + 0.4, cell + 0.4);
        }
      }
    }

    // Rejilla muy fina
    ctx.strokeStyle = 'rgba(23, 21, 17, 0.08)';
    ctx.lineWidth = 0.75 * dpr;
    for (let i = 0; i <= T; i++) {
      const p = pad + i * cell;
      ctx.beginPath();
      ctx.moveTo(p, pad);
      ctx.lineTo(p, pad + gridSize);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(pad, p);
      ctx.lineTo(pad + gridSize, p);
      ctx.stroke();
    }

    // Resaltar fila de consulta activa t
    ctx.strokeStyle = '#171511';
    ctx.lineWidth = 1.8 * dpr;
    ctx.strokeRect(pad, pad + inspectedPos * cell, (inspectedPos + 1) * cell, cell);

    // Resaltar celda (t, s) seleccionada para el microscopio Q·K
    if (inspectedKeyPos <= inspectedPos) {
      ctx.strokeStyle = '#c2451f';
      ctx.lineWidth = 2.2 * dpr;
      ctx.strokeRect(
        pad + inspectedKeyPos * cell + 1 * dpr,
        pad + inspectedPos * cell + 1 * dpr,
        cell - 2 * dpr,
        cell - 2 * dpr
      );
    }

    // Etiquetas de tokens en ejes superior (K) e izquierdo (Q)
    const fontSize = Math.max(8, Math.min(11, Math.floor((cell / dpr) * 0.56))) * dpr;
    ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (let i = 0; i < T; i++) {
      const raw = tokenizer.formatToken(trace.ids[i]);
      const tok = raw.length > 3 ? (raw === '⟨BOS⟩' ? 'B' : raw === '⟨EOS⟩' ? 'E' : raw[0]) : raw;
      const center = pad + (i + 0.5) * cell;

      // Eje superior (Keys)
      ctx.fillStyle = i === inspectedKeyPos ? '#c2451f' : '#544f45';
      ctx.fillText(tok, center, pad * 0.54);

      // Eje izquierdo (Queries)
      ctx.fillStyle = i === inspectedPos ? '#171511' : '#544f45';
      ctx.fillText(tok, pad * 0.5, center);
    }

    // Rótulos de eje Q / K en la esquina
    ctx.font = `600 ${9 * dpr}px "IBM Plex Sans", sans-serif`;
    ctx.fillStyle = '#8a8275';
    ctx.fillText('Q\\K', pad * 0.5, pad * 0.5);

    ctx.restore();
  }
}
