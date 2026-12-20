/**
 * Controlador principal de las 6 pestañas de Micro-GPT · Caja de Cristal:
 *   1. Explorar / Generar (Arcos de atención + Árbol Beam 3 pasos + distribución)
 *   2. Rayos X y Cirugía (Cabezas, Capas, Neuronas MLP + Escáner ΔKL + Generación Paralela + QKV)
 *   3. Rastreo Causal (Activation Patching Etapa×Posición + barras por cabeza)
 *   4. Logit Lens (7 etapas + curva de entropía + normas residuales)
 *   5. Embeddings 2D (PCA exacta de Jacobi + vecinos coseno)
 *   6. Entrenar en Vivo (AdamW + curva de pérdida + cristalización + corpus propio)
 *
 * Incluye modo Claro/Oscuro, cambio ES/EN, Exportar/Importar JSON y Compartir por URL #hash.
 */

import { BPETokenizer } from './bpe.js';
import { PRESET_CORPORA, TextDataset, PRNG } from './corpora.js';
import {
  MicroGPT,
  AdamW,
  DEFAULT_CONFIG,
  createDefaultSurgery,
  softmax,
  l2Norm,
  entropyBits,
  klDivergenceBits,
} from './transformer.js';
import {
  computeLogitLens,
  scanSurgeryImpact,
  runCausalTracing,
  compareParallelGeneration,
  computeExactPCA2D,
  cosineNearestNeighbors,
} from './interpretability.js';
import { createTranslator } from './i18n.js';
import {
  divergingColor,
  renderAttentionArcs,
  renderBeamTree,
  drawMiniHeadCanvas,
  drawZoomHeatmap,
  drawCausalMatrix,
  drawEntropyCurve,
  drawLossChart,
  drawPCAMap,
} from './visuals.js';

function escapeHtml(s) {
  return String(s)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

class MicroGPTStudio {
  constructor() {
    this.i18n = createTranslator('es');
    this.theme = 'light';
    this.viewMode = 'guided';
    this.activeLesson = 0;
    this.lessonsDone = new Set();
    this.lessonsVisible = true;
    this._tempToggleLow = true;
    this.activeTab = 'explore';
    this.presetId = 'codigo-js';
    this.presetsBundle = null;

    this.dataset = null;
    this.tokenizer = null;
    this.model = null;
    this.optimizer = null;
    this.rng = new PRNG(2026);
    this.genRng = new PRNG(777);

    this.stepCount = 0;
    this.history = [];
    this.isTraining = false;
    this.isGenerating = false;
    this._trainRaf = null;
    this._genTimer = null;

    this.promptText = '';
    this.activeLayer = 0;
    this.activeHead = 0;
    this.inspectedPos = 0;
    this.inspectedKeyPos = 0;
    this.temperature = 0.65;
    this.topK = 8;
    this.lr = 0.006;
    this.parallelSeed = 2026;
    this.statusText = 'Cargando presets…';

    this._lastKlScan = null;
    this._lastCausal = null;
    this._heatmapGeom = null;
    this._causalGeom = null;
    this._pcaNodes = [];
    this._xrayStructureKey = '';
    this._crystKey = '';

    this._cacheDom();
    this._bindEvents();
    this.setLanguage('es', false);
    this.setView('guided');
    this._selectLesson(0);
    this._bootstrap();
  }

  _cacheDom() {
    const id = (x) => document.getElementById(x);
    this.el = {
      btnViewGuided: id('btn-view-guided'),
      btnViewLab: id('btn-view-lab'),
      btnOpenLab: id('btn-open-lab'),
      presetSelect: id('preset-select'),
      btnLang: id('btn-lang'),
      btnTheme: id('btn-theme'),
      btnShare: id('btn-share'),
      btnExport: id('btn-export'),
      inputImport: id('input-import'),

      lessonStrip: id('lesson-strip'),
      lessonBody: id('lesson-body'),
      btnToggleLessons: id('btn-toggle-lessons'),
      lessonTitle: id('lesson-title'),
      lessonDesc: id('lesson-desc'),
      btnLessonTry: id('btn-lesson-try'),
      btnLessonNext: id('btn-lesson-next'),

      metricStep: id('metric-step'),
      metricLoss: id('metric-loss'),
      metricBaseline: id('metric-baseline'),
      metricPpl: id('metric-ppl'),
      metricParams: id('metric-params'),
      metricArch: id('metric-arch'),
      metricStatus: id('metric-status'),

      promptInput: id('prompt-input'),
      btnGenerate: id('btn-generate'),
      btnGenOne: id('btn-gen-one'),
      btnResetPrompt: id('btn-reset-prompt'),
      tempSlider: id('temp-slider'),
      tempValue: id('temp-value'),
      topkSlider: id('topk-slider'),
      topkValue: id('topk-value'),
      tokenRibbon: id('token-ribbon'),
      tokenPosReadout: id('token-pos-readout'),

      tabBtns: Array.from(document.querySelectorAll('.tab-btn')),
      tabPanels: Array.from(document.querySelectorAll('.tab-panel')),

      exploreLayerSelect: id('explore-layer-select'),
      exploreHeadSelect: id('explore-head-select'),
      exploreHeadTag: id('explore-head-tag'),
      arcPlainSummary: id('arc-plain-summary'),
      arcHoverReadout: id('arc-hover-readout'),
      arcsSvg: id('attention-arcs-svg'),
      exploreEntropyReadout: id('explore-entropy-readout'),
      surgeryDeltaBanner: id('surgery-delta-banner'),
      nextTokenBars: id('next-token-bars'),
      beamHoverReadout: id('beam-hover-readout'),
      beamTreeSvg: id('beam-tree-svg'),
      parallelCard: id('parallel-card'),

      btnScanKl: id('btn-scan-kl'),
      btnResetSurgery: id('btn-reset-surgery'),
      atlasDims: id('atlas-dims'),
      surgerySummaryReadout: id('surgery-summary-readout'),
      layerSurgeryRows: id('layer-surgery-rows'),
      xrayActiveHead: id('xray-active-head'),
      heatmapHoverReadout: id('heatmap-hover-readout'),
      attentionHeatmap: id('attention-heatmap'),
      klScannerBars: id('kl-scanner-bars'),
      btnRunParallel: id('btn-run-parallel'),
      parallelOrig: id('parallel-orig'),
      parallelEdit: id('parallel-edit'),
      parallelDiffNote: id('parallel-diff-note'),
      qkPairLabel: id('qk-pair-label'),
      qkFormulaReadout: id('qk-formula-readout'),
      qkvInspector: id('qkv-inspector'),
      mlpStatsReadout: id('mlp-stats-readout'),
      mlpNeurons: id('mlp-neurons'),
      mlpHoverReadout: id('mlp-hover-readout'),

      btnLoadCausalPreset: id('btn-load-causal-preset'),
      btnRunCausal: id('btn-run-causal'),
      causalCleanInput: id('causal-clean-input'),
      causalCorruptInput: id('causal-corrupt-input'),
      causalTargetSelect: id('causal-target-select'),
      causalFoilSelect: id('causal-foil-select'),
      causalSummaryStrip: id('causal-summary-strip'),
      causalHoverReadout: id('causal-hover-readout'),
      causalMatrixCanvas: id('causal-matrix-canvas'),
      causalHeadsBars: id('causal-heads-bars'),

      lensPosLabel: id('lens-pos-label'),
      logitLensStages: id('logit-lens-stages'),
      entropyCurveCanvas: id('entropy-curve-canvas'),
      residualNorms: id('residual-norms'),

      pcaVarianceReadout: id('pca-variance-readout'),
      pcaChart: id('pca-chart'),
      pcaHoverReadout: id('pca-hover-readout'),
      pcaNeighborsList: id('pca-neighbors-list'),

      btnTrainToggle: id('btn-train-toggle'),
      btnStep1: id('btn-step-1'),
      btnStep25: id('btn-step-25'),
      btnResetWeights: id('btn-reset-weights'),
      btnRestorePreset: id('btn-restore-preset'),
      lrSlider: id('lr-slider'),
      lrValue: id('lr-value'),
      lossChart: id('loss-chart'),
      liveCrystGrid: id('live-cryst-grid'),
      corpusMetaReadout: id('corpus-meta-readout'),
      customCorpusInput: id('custom-corpus-input'),
      btnApplyCustom: id('btn-apply-custom'),
    };
  }

  _bindEvents() {
    // Modo Guiado / Laboratorio
    this.el.btnViewGuided.addEventListener('click', () => this.setView('guided'));
    this.el.btnViewLab.addEventListener('click', () => this.setView('lab'));
    this.el.btnOpenLab.addEventListener('click', () => this.setView('lab'));

    this.el.btnToggleLessons.addEventListener('click', () => {
      this.lessonsVisible = !this.lessonsVisible;
      this.el.lessonBody.hidden = !this.lessonsVisible;
      this.el.btnToggleLessons.textContent = this.lessonsVisible
        ? this.i18n.t('btnHideLessons')
        : this.i18n.t('btnShowLessons');
    });

    document.querySelectorAll('.lesson-tab').forEach((tab) => {
      tab.addEventListener('click', () => this._selectLesson(Number(tab.dataset.lesson)));
    });
    this.el.btnLessonTry.addEventListener('click', () => this._runLesson(this.activeLesson));
    this.el.btnLessonNext.addEventListener('click', () => this._selectLesson((this.activeLesson + 1) % 6));

    document.querySelectorAll('.btn-help[data-help]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = document.getElementById(btn.dataset.help);
        if (!target) return;
        const open = target.hidden;
        target.hidden = !open;
        btn.setAttribute('aria-expanded', open ? 'true' : 'false');
      });
    });

    // Pestañas
    this.el.tabBtns.forEach((btn) => {
      btn.addEventListener('click', () => this.switchTab(btn.dataset.tab));
    });

    // Selector de preset
    this.el.presetSelect.addEventListener('change', () => {
      this.loadPreset(this.el.presetSelect.value);
    });

    // Idioma ES/EN
    this.el.btnLang.addEventListener('click', () => {
      this.setLanguage(this.i18n.lang === 'es' ? 'en' : 'es');
    });

    // Tema Claro/Oscuro
    this.el.btnTheme.addEventListener('click', () => {
      this.setTheme(this.theme === 'light' ? 'dark' : 'light');
    });

    // Compartir URL #hash
    this.el.btnShare.addEventListener('click', () => this._shareHashLink());

    // Exportar / Importar .json
    this.el.btnExport.addEventListener('click', () => this._exportJson());
    this.el.inputImport.addEventListener('change', (ev) => this._importJson(ev));

    // Prompt y generación
    this.el.promptInput.addEventListener('input', () => {
      this.stopGeneration();
      this.promptText = this.el.promptInput.value;
      this._lastKlScan = null;
      this._syncToLastToken();
      this.renderAll();
    });

    this.el.btnGenerate.addEventListener('click', () => {
      if (this.isGenerating) this.stopGeneration();
      else this.startGeneration();
    });
    this.el.btnGenOne.addEventListener('click', () => {
      this.stopGeneration();
      this.generateOneToken();
    });
    this.el.btnResetPrompt.addEventListener('click', () => {
      this.stopGeneration();
      const meta = PRESET_CORPORA[this.presetId];
      this.promptText = meta ? meta.defaultPrompt : (this.dataset?.lines[0] || '').slice(0, 24);
      this.el.promptInput.value = this.promptText;
      this._lastKlScan = null;
      this._syncToLastToken();
      this.renderAll();
    });

    this.el.tempSlider.addEventListener('input', () => {
      this.temperature = Number(this.el.tempSlider.value);
      this.el.tempValue.textContent = this.temperature.toFixed(2);
      this._lastKlScan = null;
      this.renderAll();
    });
    this.el.topkSlider.addEventListener('input', () => {
      this.topK = Number(this.el.topkSlider.value);
      this.el.topkValue.textContent = String(this.topK);
      this.renderAll();
    });

    // Selectores de capa/cabeza en pestaña 1
    this.el.exploreLayerSelect.addEventListener('change', () => {
      this.activeLayer = Number(this.el.exploreLayerSelect.value);
      this._autoPickBestKey();
      this.renderAll();
    });
    this.el.exploreHeadSelect.addEventListener('change', () => {
      this.activeHead = Number(this.el.exploreHeadSelect.value);
      this._autoPickBestKey();
      this.renderAll();
    });

    // Cirugía y Rayos X
    this.el.btnScanKl.addEventListener('click', () => {
      this._runKlScan();
      this.renderAll();
    });
    this.el.btnResetSurgery.addEventListener('click', () => {
      this.model.resetSurgery();
      this.statusText = this.i18n.lang === 'es' ? 'Cirugía restaurada (1×)' : 'Surgery reset (1×)';
      this.renderAll();
    });
    this.el.btnRunParallel.addEventListener('click', () => {
      this.parallelSeed = (this.parallelSeed + 97) % 99991;
      this.renderAll();
    });

    // Interacción con matriz causal ampliada
    this.el.attentionHeatmap.addEventListener('click', (ev) => {
      if (!this._heatmapGeom) return;
      const rect = this.el.attentionHeatmap.getBoundingClientRect();
      const x = (ev.clientX - rect.left) * (this.el.attentionHeatmap.width / rect.width);
      const y = (ev.clientY - rect.top) * (this.el.attentionHeatmap.height / rect.height);
      const { pad, cell, T } = this._heatmapGeom;
      const col = Math.floor((x - pad) / cell);
      const row = Math.floor((y - pad) / cell);
      if (row >= 0 && row < T && col >= 0 && col < T) {
        this.inspectedPos = row;
        this.inspectedKeyPos = Math.min(col, row);
        this.renderAll();
      }
    });

    // Rastreo Causal
    this.el.btnLoadCausalPreset.addEventListener('click', () => {
      this._populateCausalDefaults();
      this._runCausalNow();
    });
    this.el.btnRunCausal.addEventListener('click', () => this._runCausalNow());

    this.el.causalMatrixCanvas.addEventListener('mousemove', (ev) => {
      if (!this._lastCausal || !this._causalGeom) return;
      const rect = this.el.causalMatrixCanvas.getBoundingClientRect();
      const x = (ev.clientX - rect.left) * (this.el.causalMatrixCanvas.width / rect.width);
      const y = (ev.clientY - rect.top) * (this.el.causalMatrixCanvas.height / rect.height);
      const { padL, padT, cellW, cellH, rows, cols } = this._causalGeom;
      const c = Math.floor((x - padL) / cellW);
      const r = Math.floor((y - padT) / cellH);
      if (r >= 0 && r < rows && c >= 0 && c < cols) {
        const row = this._lastCausal.matrix[r];
        const cell = row.cells[c];
        const tok = this.tokenizer.formatToken(this._lastCausal.cleanIds[c + this._lastCausal.cleanShift]);
        this.el.causalHoverReadout.textContent = `${row.label} @ pos ${c} ("${tok}") → recuperación ${(cell.recovery * 100).toFixed(1)}% (Δlogit ${cell.diff.toFixed(2)})`;
      }
    });

    // Hover en mapa PCA 2D
    this.el.pcaChart.addEventListener('mousemove', (ev) => {
      if (!this._pcaNodes.length || !this.model || !this.tokenizer) return;
      const rect = this.el.pcaChart.getBoundingClientRect();
      const mx = (ev.clientX - rect.left) * (this.el.pcaChart.width / rect.width);
      const my = (ev.clientY - rect.top) * (this.el.pcaChart.height / rect.height);
      let best = null;
      let bestD = Infinity;
      for (const n of this._pcaNodes) {
        const d = Math.hypot(n.px - mx, n.py - my);
        if (d < bestD) {
          bestD = d;
          best = n;
        }
      }
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (best && bestD < 18 * dpr) {
        this._renderNeighborsFor(best.id);
      }
    });

    // Entrenamiento en vivo
    this.el.btnTrainToggle.addEventListener('click', () => {
      if (this.isTraining) this.stopTraining();
      else this.startTraining();
    });
    this.el.btnStep1.addEventListener('click', () => {
      this.stopTraining();
      this.trainOneStep(true);
      this.statusText = `Paso ${this.stepCount}`;
      this.renderAll();
    });
    this.el.btnStep25.addEventListener('click', () => this.runStepsBurst(25));
    this.el.btnResetWeights.addEventListener('click', () => {
      this.stopTraining();
      this.model = new MicroGPT({ ...this.model.config, seed: 42 + Math.floor(Math.random() * 999) });
      this.optimizer = new AdamW(this.model.params, { lr: this.lr });
      this.stepCount = 0;
      const tLoss = this.model.evaluateLoss(this.dataset.train.slice(0, 8));
      const vLoss = this.model.evaluateLoss(this.dataset.val.slice(0, 8));
      this.history = [{ step: 0, trainLoss: tLoss, valLoss: vLoss }];
      this._lastKlScan = null;
      this._lastCausal = null;
      this.statusText = this.i18n.lang === 'es' ? 'Pesos reiniciados al azar (paso 0)' : 'Weights randomized (step 0)';
      this.renderAll();
    });
    this.el.btnRestorePreset.addEventListener('click', () => this.loadPreset(this.presetId));
    this.el.lrSlider.addEventListener('input', () => {
      this.lr = Number(this.el.lrSlider.value);
      this.el.lrValue.textContent = this.lr.toFixed(3);
      if (this.optimizer) this.optimizer.lr = this.lr;
    });
    this.el.btnApplyCustom.addEventListener('click', () => this._trainOnCustomCorpus());
  }

  async _bootstrap() {
    try {
      const res = await fetch('data/presets.json');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      this.presetsBundle = await res.json();
    } catch (err) {
      this.statusText = `Error cargando presets: ${err.message}`;
      this._renderTelemetry();
      return;
    }

    const hashState = this._parseHashState();
    if (hashState.lang) this.setLanguage(hashState.lang, false);
    if (hashState.theme) this.setTheme(hashState.theme, false);

    const initialPreset =
      hashState.preset && this.presetsBundle.presets[hashState.preset] ? hashState.preset : 'codigo-js';
    this.el.presetSelect.value = initialPreset;
    this.loadPreset(initialPreset, hashState);
  }

  loadPreset(presetId, overrides = {}) {
    this.stopTraining();
    this.stopGeneration();
    this.presetId = presetId;
    const preset = this.presetsBundle?.presets?.[presetId];
    const corpusMeta = PRESET_CORPORA[presetId];
    if (!preset || !corpusMeta) return;

    this.tokenizer = BPETokenizer.fromJSON(preset.tokenizer);
    this.model = MicroGPT.fromJSON(preset.model);
    this.dataset = new TextDataset(corpusMeta.lines, {
      blockSize: this.model.config.blockSize,
      tokenizer: this.tokenizer,
      seed: 2026,
    });
    this.optimizer = new AdamW(this.model.params, { lr: this.lr });
    this.stepCount = preset.steps ?? 0;
    this.history = Array.isArray(preset.history) ? [...preset.history] : [];

    this.promptText = overrides.prompt ?? preset.defaultPrompt;
    this.el.promptInput.value = this.promptText;
    if (overrides.temp) {
      this.temperature = overrides.temp;
      this.el.tempSlider.value = String(this.temperature);
      this.el.tempValue.textContent = this.temperature.toFixed(2);
    }
    if (overrides.topK) {
      this.topK = overrides.topK;
      this.el.topkSlider.value = String(this.topK);
      this.el.topkValue.textContent = String(this.topK);
    }

    this.activeLayer = Math.min(overrides.layer ?? 0, this.model.config.nLayers - 1);
    this.activeHead = Math.min(overrides.head ?? 0, this.model.config.nHeads - 1);
    if (overrides.surgery) this._applyCompactSurgery(overrides.surgery);

    this._populateLayerHeadSelects();
    this._populateCausalTokenSelects();
    this._populateCausalDefaults();

    this.el.customCorpusInput.value = corpusMeta.lines.slice(0, 28).join('\n\n');
    this.el.corpusMetaReadout.textContent = `${this.dataset.lines.length} secuencias · V=${this.tokenizer.vocabSize} BPE`;

    this._syncToLastToken();
    if (overrides.pos !== undefined) {
      this.inspectedPos = Math.max(0, Math.min(overrides.pos, this._getContextIds().length - 1));
      this._autoPickBestKey();
    }

    this._lastKlScan = null;
    this._lastCausal = null;
    this.statusText =
      this.i18n.lang === 'es'
        ? `Checkpoint ${preset.nameEs} (${this.stepCount} pasos · Int16)`
        : `Checkpoint ${preset.nameEn} (${this.stepCount} steps · Int16)`;

    if (overrides.tab) this.switchTab(overrides.tab, false);
    this.renderAll();
  }

  _populateLayerHeadSelects() {
    this.el.exploreLayerSelect.innerHTML = '';
    for (let l = 0; l < this.model.config.nLayers; l++) {
      const opt = document.createElement('option');
      opt.value = String(l);
      opt.textContent = `L${l + 1}`;
      this.el.exploreLayerSelect.appendChild(opt);
    }
    this.el.exploreLayerSelect.value = String(this.activeLayer);

    this.el.exploreHeadSelect.innerHTML = '';
    for (let h = 0; h < this.model.config.nHeads; h++) {
      const opt = document.createElement('option');
      opt.value = String(h);
      opt.textContent = `H${h + 1}`;
      this.el.exploreHeadSelect.appendChild(opt);
    }
    this.el.exploreHeadSelect.value = String(this.activeHead);
  }

  _populateCausalTokenSelects() {
    const fill = (sel) => {
      sel.innerHTML = '';
      this.tokenizer.vocab.forEach((tok, idx) => {
        if (idx <= 2) return;
        const opt = document.createElement('option');
        opt.value = String(idx);
        opt.textContent = `${idx}: ${this.tokenizer.formatToken(idx)}`;
        sel.appendChild(opt);
      });
    };
    fill(this.el.causalTargetSelect);
    fill(this.el.causalFoilSelect);
  }

  _populateCausalDefaults() {
    const preset = this.presetsBundle?.presets?.[this.presetId];
    const cp = preset?.causalPair || PRESET_CORPORA[this.presetId]?.causalPair;
    if (!cp) return;
    this.el.causalCleanInput.value = cp.cleanPrompt;
    this.el.causalCorruptInput.value = cp.corruptPrompt;
    const tId = cp.targetId ?? this.tokenizer.encode(cp.targetToken)[0] ?? 3;
    const fId = cp.foilId ?? this.tokenizer.encode(cp.foilToken)[0] ?? 4;
    this.el.causalTargetSelect.value = String(tId);
    this.el.causalFoilSelect.value = String(fId);
  }

  setView(mode) {
    this.viewMode = mode === 'lab' ? 'lab' : 'guided';
    document.body.setAttribute('data-view', this.viewMode);
    this.el.btnViewGuided.classList.toggle('is-active', this.viewMode === 'guided');
    this.el.btnViewLab.classList.toggle('is-active', this.viewMode === 'lab');
    if (this.viewMode === 'guided' && ['causal', 'embed', 'train'].includes(this.activeTab)) {
      this.switchTab('explore', Boolean(this.model));
    }
  }

  _selectLesson(idx) {
    this.activeLesson = Math.max(0, Math.min(5, idx));
    const n = this.activeLesson + 1;
    this.el.lessonTitle.textContent = this.i18n.t(`l${n}Title`);
    this.el.lessonDesc.textContent = this.i18n.t(`l${n}Body`);
    this.el.btnLessonTry.textContent = this.i18n.t(`l${n}Action`);
    document.querySelectorAll('.lesson-tab').forEach((tab) => {
      const ti = Number(tab.dataset.lesson);
      tab.classList.toggle('is-active', ti === this.activeLesson);
      tab.classList.toggle('is-done', this.lessonsDone.has(ti));
    });
  }

  _runLesson(idx) {
    if (!this.model || !this.tokenizer) return;
    this.lessonsDone.add(idx);

    if (idx === 0) {
      this.switchTab('explore', false);
      this.generateOneToken();
    } else if (idx === 1) {
      if (this.presetId !== 'codigo-js') {
        this.el.presetSelect.value = 'codigo-js';
        this.loadPreset('codigo-js');
      }
      this.switchTab('explore', false);
      const ids = this._getContextIds();
      const trace = this.model.forward(ids);
      const t = trace.T - 1;
      this.inspectedPos = t;
      // Buscar cabeza (l, h) con mayor peso hacia un token anterior s < t
      let bestL = 0;
      let bestH = 0;
      let bestS = 0;
      let bestW = -1;
      for (let l = 0; l < this.model.config.nLayers; l++) {
        for (let h = 0; h < this.model.config.nHeads; h++) {
          const rowOff = h * trace.T * trace.T + t * trace.T;
          for (let s = 1; s < t; s++) {
            const w = trace.layers[l].attn[rowOff + s];
            if (w > bestW) {
              bestW = w;
              bestL = l;
              bestH = h;
              bestS = s;
            }
          }
        }
      }
      this.activeLayer = bestL;
      this.activeHead = bestH;
      this.inspectedKeyPos = bestS;
      this.renderAll();
    } else if (idx === 2) {
      this.switchTab('explore', false);
      this.temperature = this._tempToggleLow ? 0.2 : 1.5;
      this._tempToggleLow = !this._tempToggleLow;
      this.el.tempSlider.value = String(this.temperature);
      this.el.tempValue.textContent = this.temperature.toFixed(2);
      this._lastKlScan = null;
      this.renderAll();
    } else if (idx === 3) {
      this.switchTab('xray', false);
      this.model.resetSurgery();
      this._runKlScan();
      const top = this._lastKlScan?.heads?.[0];
      if (top) {
        this.model.surgery.headScales[top.layer][top.head] = 0;
        this.activeLayer = top.layer;
        this.activeHead = top.head;
        this.statusText =
          this.i18n.lang === 'en'
            ? `Muted L${top.layer + 1}·H${top.head + 1} (ΔKL ${top.kl.toFixed(2)}b)`
            : `Cabeza L${top.layer + 1}·H${top.head + 1} silenciada (ΔKL ${top.kl.toFixed(2)}b)`;
      }
      this.renderAll();
      this.el.parallelCard?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } else if (idx === 4) {
      this.switchTab('lens', true);
    } else if (idx === 5) {
      this.setView('lab');
      this.switchTab('train', true);
      this.runStepsBurst(25);
    }
    this._selectLesson(idx);
  }

  switchTab(tabId, shouldRender = true) {
    if (['causal', 'embed', 'train'].includes(tabId) && this.viewMode === 'guided') {
      this.viewMode = 'lab';
      document.body.setAttribute('data-view', 'lab');
      this.el.btnViewGuided.classList.remove('is-active');
      this.el.btnViewLab.classList.add('is-active');
    }
    this.activeTab = tabId;
    this.el.tabBtns.forEach((b) => {
      const active = b.dataset.tab === tabId;
      b.classList.toggle('is-active', active);
      b.setAttribute('aria-selected', String(active));
    });
    this.el.tabPanels.forEach((p) => {
      p.classList.toggle('is-active', p.id === `panel-${tabId}`);
    });
    if (shouldRender && this.model) {
      if (tabId === 'xray' && !this._lastKlScan) this._runKlScan();
      if (tabId === 'causal' && !this._lastCausal) this._runCausalNow();
      this.renderAll();
    }
  }

  setLanguage(lang, shouldRender = true) {
    this.i18n.setLang(lang);
    document.documentElement.lang = lang;
    this.el.btnLang.textContent = lang === 'es' ? 'ES / en' : 'es / EN';
    document.querySelectorAll('[data-i18n]').forEach((node) => {
      const key = node.getAttribute('data-i18n');
      if (key === 'themeDark' || key === 'themeLight') return;
      node.textContent = this.i18n.t(key);
    });
    this.el.btnTheme.textContent =
      this.theme === 'light' ? this.i18n.t('themeDark') : this.i18n.t('themeLight');
    this.el.btnToggleLessons.textContent = this.lessonsVisible
      ? this.i18n.t('btnHideLessons')
      : this.i18n.t('btnShowLessons');
    this._selectLesson(this.activeLesson);
    if (shouldRender && this.model) this.renderAll();
  }

  setTheme(theme, shouldRender = true) {
    this.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', this.theme);
    this.el.btnTheme.textContent =
      this.theme === 'light' ? this.i18n.t('themeDark') : this.i18n.t('themeLight');
    if (shouldRender && this.model) this.renderAll();
  }

  /* ------------------------------------------------------------------------
     Compartir estado por URL #hash y Exportar / Importar .json
     ------------------------------------------------------------------------ */
  _parseHashState() {
    try {
      const h = window.location.hash.replace(/^#/, '');
      if (!h) return {};
      const params = new URLSearchParams(h);
      const out = {};
      if (params.has('preset')) out.preset = params.get('preset');
      if (params.has('tab')) out.tab = params.get('tab');
      if (params.has('lang')) out.lang = params.get('lang');
      if (params.has('theme')) out.theme = params.get('theme');
      if (params.has('prompt')) out.prompt = params.get('prompt');
      if (params.has('l')) out.layer = Number(params.get('l'));
      if (params.has('h')) out.head = Number(params.get('h'));
      if (params.has('pos')) out.pos = Number(params.get('pos'));
      if (params.has('t')) out.temp = Number(params.get('t'));
      if (params.has('k')) out.topK = Number(params.get('k'));
      if (params.has('s')) out.surgery = params.get('s');
      return out;
    } catch {
      return {};
    }
  }

  _serializeCompactSurgery() {
    const parts = [];
    const { nLayers, nHeads } = this.model.config;
    for (let l = 0; l < nLayers; l++) {
      if (this.model.surgery.layerAttnScale[l] !== 1) parts.push(`a${l}:${this.model.surgery.layerAttnScale[l]}`);
      if (this.model.surgery.layerMlpScale[l] !== 1) parts.push(`m${l}:${this.model.surgery.layerMlpScale[l]}`);
      for (let h = 0; h < nHeads; h++) {
        const sc = this.model.surgery.headScales[l][h];
        if (sc !== 1) parts.push(`h${l}_${h}:${sc}`);
      }
    }
    return parts.join(',');
  }

  _applyCompactSurgery(str) {
    if (!str) return;
    for (const item of str.split(',')) {
      const [key, valStr] = item.split(':');
      const val = Number(valStr);
      if (!Number.isFinite(val)) continue;
      if (key.startsWith('a')) {
        const l = Number(key.slice(1));
        if (l < this.model.config.nLayers) this.model.surgery.layerAttnScale[l] = val;
      } else if (key.startsWith('m')) {
        const l = Number(key.slice(1));
        if (l < this.model.config.nLayers) this.model.surgery.layerMlpScale[l] = val;
      } else if (key.startsWith('h')) {
        const [l, h] = key.slice(1).split('_').map(Number);
        if (l < this.model.config.nLayers && h < this.model.config.nHeads) {
          this.model.surgery.headScales[l][h] = val;
        }
      }
    }
  }

  async _shareHashLink() {
    const params = new URLSearchParams();
    params.set('preset', this.presetId);
    params.set('tab', this.activeTab);
    params.set('lang', this.i18n.lang);
    params.set('theme', this.theme);
    params.set('prompt', this.promptText);
    params.set('l', String(this.activeLayer));
    params.set('h', String(this.activeHead));
    params.set('pos', String(this.inspectedPos));
    params.set('t', this.temperature.toFixed(2));
    params.set('k', String(this.topK));
    const surg = this._serializeCompactSurgery();
    if (surg) params.set('s', surg);

    const hash = `#${params.toString()}`;
    window.history.replaceState(null, '', hash);
    try {
      await navigator.clipboard.writeText(window.location.href);
    } catch {
      // Portapapeles no disponible en contexto restringido
    }
    this.el.btnShare.textContent = this.i18n.t('shareCopied');
    setTimeout(() => {
      this.el.btnShare.textContent = this.i18n.t('shareBtn');
    }, 1800);
  }

  _exportJson() {
    const payload = {
      version: 2,
      presetId: this.presetId,
      steps: this.stepCount,
      prompt: this.promptText,
      lines: this.dataset.lines,
      tokenizer: this.tokenizer.toJSON(),
      model: this.model.toJSON({ quantize: true }),
      history: this.history,
    };
    const blob = new Blob([JSON.stringify(payload)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `micro-gpt-cristal-${this.presetId}-step-${this.stepCount}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async _importJson(ev) {
    const file = ev.target.files?.[0];
    if (!file) return;
    try {
      const payload = JSON.parse(await file.text());
      this.stopTraining();
      this.stopGeneration();
      this.tokenizer = BPETokenizer.fromJSON(payload.tokenizer);
      this.model = MicroGPT.fromJSON(payload.model);
      this.dataset = new TextDataset(payload.lines || PRESET_CORPORA[this.presetId].lines, {
        blockSize: this.model.config.blockSize,
        tokenizer: this.tokenizer,
      });
      this.optimizer = new AdamW(this.model.params, { lr: this.lr });
      this.stepCount = payload.steps ?? 0;
      this.history = payload.history || [];
      this.promptText = payload.prompt ?? '';
      this.el.promptInput.value = this.promptText;
      this._populateLayerHeadSelects();
      this._populateCausalTokenSelects();
      this._syncToLastToken();
      this._lastKlScan = null;
      this._lastCausal = null;
      this.statusText = `Importado: ${file.name} (${this.stepCount})`;
      this.renderAll();
    } catch (err) {
      this.statusText = `Error JSON: ${err.message}`;
      this._renderTelemetry();
    } finally {
      ev.target.value = '';
    }
  }

  /* ------------------------------------------------------------------------
     Contexto, generación, escaneo ΔKL, Rastreo Causal y Entrenamiento
     ------------------------------------------------------------------------ */
  _getContextIds() {
    const raw = this.tokenizer.encode(this.promptText, { addBos: true });
    const maxLen = this.model.config.blockSize;
    return raw.length > maxLen ? raw.slice(raw.length - maxLen) : raw;
  }

  _syncToLastToken() {
    const ids = this._getContextIds();
    this.inspectedPos = Math.max(0, ids.length - 1);
    this._autoPickBestKey();
  }

  _autoPickBestKey() {
    const ids = this._getContextIds();
    const trace = this.model.forward(ids);
    const t = Math.min(this.inspectedPos, trace.T - 1);
    this.inspectedPos = t;
    const rowOff = this.activeHead * trace.T * trace.T + t * trace.T;
    let bestS = 0;
    let bestW = -1;
    for (let s = 0; s <= t; s++) {
      const w = trace.layers[this.activeLayer].attn[rowOff + s];
      if (w > bestW) {
        bestW = w;
        bestS = s;
      }
    }
    this.inspectedKeyPos = bestS;
  }

  generateOneToken() {
    const ids = this._getContextIds();
    const { tokenId } = this.model.sampleNext(ids, {
      temperature: this.temperature,
      topK: this.topK,
      rng: this.genRng,
    });
    if (tokenId === this.tokenizer.eosId) {
      this.stopGeneration();
      this.statusText = '⟨EOS⟩ alcanzado';
      this.renderAll();
      return false;
    }
    const piece = this.tokenizer.vocab[tokenId];
    if (piece && tokenId > 2) {
      this.promptText += piece;
      this.el.promptInput.value = this.promptText;
      this._lastKlScan = null;
      this._syncToLastToken();
      this.renderAll();
    }
    return true;
  }

  startGeneration() {
    this.stopTraining();
    if (this.isGenerating) return;
    this.isGenerating = true;
    this.el.btnGenerate.textContent = this.i18n.t('btnStop');
    let count = 0;
    const step = () => {
      if (!this.isGenerating) return;
      const ok = this.generateOneToken();
      count++;
      if (!ok || count >= 18) {
        this.stopGeneration();
        return;
      }
      this._genTimer = setTimeout(step, 200);
    };
    step();
  }

  stopGeneration() {
    this.isGenerating = false;
    if (this._genTimer) clearTimeout(this._genTimer);
    this._genTimer = null;
    this.el.btnGenerate.textContent = this.i18n.t('btnGenerate');
  }

  _runKlScan() {
    const ids = this._getContextIds();
    this._lastKlScan = scanSurgeryImpact(this.model, ids, this.inspectedPos, {
      temperature: this.temperature,
      topK: 0,
    });
  }

  _runCausalNow() {
    const cleanIds = this.tokenizer.encode(this.el.causalCleanInput.value, { addBos: true });
    const corruptIds = this.tokenizer.encode(this.el.causalCorruptInput.value, { addBos: true });
    const targetId = Number(this.el.causalTargetSelect.value);
    const foilId = Number(this.el.causalFoilSelect.value);
    if (!cleanIds.length || !corruptIds.length) return;
    this._lastCausal = runCausalTracing(this.model, cleanIds, corruptIds, targetId, foilId);
    this._renderCausalTab();
  }

  trainOneStep(evalVal = false) {
    const batch = this.dataset.sampleBatch(6, this.rng, 'train');
    this.model.zeroGrad();
    let batchLoss = 0;
    for (const s of batch) {
      const { loss } = this.model.forwardBackward(s.input, s.target, 1 / batch.length);
      batchLoss += loss;
    }
    batchLoss /= batch.length;
    this.optimizer.step(this.lr);
    this.stepCount += 1;

    const valLoss =
      evalVal || this.stepCount % 5 === 0
        ? this.model.evaluateLoss(this.dataset.val.slice(0, Math.min(8, this.dataset.val.length)))
        : null;
    this.history.push({ step: this.stepCount, trainLoss: batchLoss, valLoss });
    if (this.history.length > 400) {
      this.history = this.history.filter((_, i) => i === 0 || i === this.history.length - 1 || i % 2 === 0);
    }
    this._lastKlScan = null;
    this._lastCausal = null;
  }

  startTraining() {
    if (this.isTraining) return;
    this.stopGeneration();
    this.isTraining = true;
    this.el.btnTrainToggle.textContent = this.i18n.t('btnTrainPause');
    this.el.btnTrainToggle.classList.add('is-running');
    this.statusText = this.i18n.lang === 'es' ? 'Entrenando en vivo (AdamW)…' : 'Training live (AdamW)…';

    const tick = () => {
      if (!this.isTraining) return;
      const t0 = performance.now();
      let n = 0;
      while (performance.now() - t0 < 20 && n < 2) {
        this.trainOneStep(false);
        n++;
      }
      this.renderAll();
      this._trainRaf = requestAnimationFrame(tick);
    };
    this._trainRaf = requestAnimationFrame(tick);
  }

  stopTraining() {
    if (!this.isTraining) return;
    this.isTraining = false;
    if (this._trainRaf) cancelAnimationFrame(this._trainRaf);
    this._trainRaf = null;
    this.el.btnTrainToggle.textContent = this.i18n.t('btnTrainStart');
    this.el.btnTrainToggle.classList.remove('is-running');
    this.statusText = `Pausado · paso ${this.stepCount}`;
    this.renderAll();
  }

  runStepsBurst(count) {
    this.stopTraining();
    let left = count;
    const chunk = () => {
      const t0 = performance.now();
      while (left > 0 && performance.now() - t0 < 24) {
        this.trainOneStep(left === 1);
        left--;
      }
      this.renderAll();
      if (left > 0) requestAnimationFrame(chunk);
      else {
        this.statusText = `Ráfaga +${count} completada (paso ${this.stepCount})`;
        this._renderTelemetry();
      }
    };
    requestAnimationFrame(chunk);
  }

  _trainOnCustomCorpus() {
    const raw = this.el.customCorpusInput.value.trim();
    if (!raw) return;
    this.stopTraining();
    this.stopGeneration();
    this.dataset = new TextDataset(raw, {
      blockSize: DEFAULT_CONFIG.blockSize,
      targetVocabSize: 96,
      seed: 2026,
    });
    this.tokenizer = this.dataset.tokenizer;
    this.model = new MicroGPT({
      vocabSize: this.tokenizer.vocabSize,
      ...DEFAULT_CONFIG,
      seed: 77,
    });
    this.optimizer = new AdamW(this.model.params, { lr: this.lr });
    this.stepCount = 0;
    const tL = this.model.evaluateLoss(this.dataset.train.slice(0, 6));
    const vL = this.model.evaluateLoss(this.dataset.val.slice(0, 6));
    this.history = [{ step: 0, trainLoss: tL, valLoss: vL }];

    this.promptText = this.dataset.lines[0].slice(0, Math.min(28, Math.max(6, Math.floor(this.dataset.lines[0].length * 0.6))));
    this.el.promptInput.value = this.promptText;
    this.el.corpusMetaReadout.textContent = `${this.dataset.lines.length} secuencias · V=${this.tokenizer.vocabSize} BPE`;
    this._populateLayerHeadSelects();
    this._populateCausalTokenSelects();
    this._syncToLastToken();
    this._lastKlScan = null;
    this._lastCausal = null;
    this.startTraining();
  }

  /* ------------------------------------------------------------------------
     Renderizado de barra superior y cada una de las 6 pestañas
     ------------------------------------------------------------------------ */
  _renderTelemetry() {
    if (!this.model || !this.tokenizer) return;
    const V = this.model.config.vocabSize;
    const base = Math.log(Math.max(2, V));
    const last = this.history[this.history.length - 1];
    const lastVal = [...this.history].reverse().find((h) => h.valLoss != null);

    this.el.metricStep.textContent = String(this.stepCount);
    if (last) {
      this.el.metricLoss.textContent = `${last.trainLoss.toFixed(2)} / ${lastVal ? lastVal.valLoss.toFixed(2) : '—'}`;
      this.el.metricPpl.textContent = Math.exp(last.trainLoss).toFixed(2);
    }
    this.el.metricBaseline.textContent = `${this.i18n.t('mBaselinePrefix')} ${base.toFixed(2)}`;
    this.el.metricParams.textContent = `${this.model.parameterCount.toLocaleString('es-ES')} · V=${V}`;
    this.el.metricArch.textContent = `${this.model.config.nLayers}L · ${this.model.config.nHeads}H · d=${this.model.config.dModel} · dFF=${this.model.config.dFF}`;
    this.el.metricStatus.textContent = this.statusText;
  }

  _renderTokenRibbon(trace) {
    this.el.tokenRibbon.innerHTML = '';
    trace.ids.forEach((id, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      const isSel = idx === this.inspectedPos;
      const isSpec = id <= 2;
      btn.className = `token-chip${isSel ? ' is-selected' : ''}${isSpec ? ' is-special' : ''}`;
      btn.setAttribute('role', 'option');
      btn.setAttribute('aria-selected', String(isSel));
      btn.innerHTML = `<span class="token-chip-char">${escapeHtml(this.tokenizer.formatToken(id))}</span><span class="token-chip-idx">${idx}</span>`;
      btn.addEventListener('click', () => {
        this.inspectedPos = idx;
        this._autoPickBestKey();
        this._lastKlScan = null;
        this.renderAll();
      });
      this.el.tokenRibbon.appendChild(btn);
    });
    const tokStr = this.tokenizer.formatToken(trace.ids[this.inspectedPos]);
    this.el.tokenPosReadout.textContent = `t = ${this.inspectedPos} ("${tokStr}") · ${trace.T} tokens BPE`;
  }

  _renderExploreTab(trace, baseTrace) {
    this.el.exploreLayerSelect.value = String(this.activeLayer);
    this.el.exploreHeadSelect.value = String(this.activeHead);
    const hScale = this.model.surgery.headScales[this.activeLayer][this.activeHead];
    this.el.exploreHeadTag.textContent = `L${this.activeLayer + 1}·H${this.activeHead + 1}${hScale !== 1 ? ` (${hScale}×)` : ''}`;

    // Resumen en lenguaje cotidiano: ¿a qué pista anterior está mirando más esta cabeza?
    if (this.el.arcPlainSummary) {
      const t = this.inspectedPos;
      const rowOff = this.activeHead * trace.T * trace.T + t * trace.T;
      let bestS = 0;
      let bestW = -1;
      for (let s = 0; s <= t; s++) {
        const w = trace.layers[this.activeLayer].attn[rowOff + s];
        if (w > bestW) {
          bestW = w;
          bestS = s;
        }
      }
      const qTok = this.tokenizer.formatToken(trace.ids[t]);
      const kTok = this.tokenizer.formatToken(trace.ids[bestS]);
      const pct = Math.round(Math.max(0, bestW) * 100);
      this.el.arcPlainSummary.textContent =
        this.i18n.lang === 'en'
          ? hScale === 0
            ? `L${this.activeLayer + 1}·H${this.activeHead + 1} is muted (0×) — its reading focus is currently turned off.`
            : `After "${qTok}", head L${this.activeLayer + 1}·H${this.activeHead + 1} focuses most on "${kTok}" (${pct}%).`
          : hScale === 0
            ? `L${this.activeLayer + 1}·H${this.activeHead + 1} está apagada (0×): su foco de lectura está silenciado.`
            : `Para decidir qué sigue tras "${qTok}", L${this.activeLayer + 1}·H${this.activeHead + 1} mira sobre todo a "${kTok}" (${pct}%).`;
    }

    renderAttentionArcs(this.el.arcsSvg, {
      model: this.model,
      trace,
      tokenizer: this.tokenizer,
      activeLayer: this.activeLayer,
      activeHead: this.activeHead,
      inspectedPos: this.inspectedPos,
      inspectedKeyPos: this.inspectedKeyPos,
      onSelectQuery: (p) => {
        this.inspectedPos = p;
        this._autoPickBestKey();
        this.renderAll();
      },
      onSelectKey: (k) => {
        this.inspectedKeyPos = k;
        this.renderAll();
      },
      hoverEl: this.el.arcHoverReadout,
    });

    // Distribución de probabilidad siguiente token
    const V = this.model.config.vocabSize;
    const off = this.inspectedPos * V;
    const logits = trace.logits.subarray(off, off + V);
    const probs = softmax(logits, this.temperature, this.topK);
    const H = entropyBits(probs);
    this.el.exploreEntropyReadout.textContent = `H(p) = ${H.toFixed(2)} / ${Math.log2(V).toFixed(2)} bits`;

    let baseProbs = null;
    if (baseTrace && this.model.hasActiveSurgery()) {
      baseProbs = softmax(baseTrace.logits.subarray(off, off + V), this.temperature, this.topK);
      const kl = klDivergenceBits(probs, baseProbs);
      let bTop = 0;
      let cTop = 0;
      for (let v = 1; v < V; v++) {
        if (baseProbs[v] > baseProbs[bTop]) bTop = v;
        if (probs[v] > probs[cTop]) cTop = v;
      }
      this.el.surgeryDeltaBanner.classList.remove('hidden');
      this.el.surgeryDeltaBanner.innerHTML =
        `<strong>Cirugía activa:</strong> <span class="mono">D<sub>KL</sub> = ${kl.toFixed(3)} bits</span> · ` +
        `Top-1: <span class="mono">${escapeHtml(this.tokenizer.formatToken(bTop))} → ${escapeHtml(this.tokenizer.formatToken(cTop))}</span>`;
    } else {
      this.el.surgeryDeltaBanner.classList.add('hidden');
    }

    const ranked = [];
    for (let v = 0; v < V; v++) {
      ranked.push({ id: v, prob: probs[v], logit: logits[v], baseProb: baseProbs ? baseProbs[v] : null });
    }
    ranked.sort((a, b) => b.prob - a.prob || b.logit - a.logit);

    this.el.nextTokenBars.innerHTML = '';
    ranked.slice(0, 8).forEach((item) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'prob-row';
      const wPct = Math.max(1.2, item.prob * 100).toFixed(1);
      const baseLine =
        item.baseProb !== null
          ? `<span class="prob-fill-baseline" style="left:${(item.baseProb * 100).toFixed(1)}%"></span>`
          : '';
      btn.innerHTML = `
        <span class="prob-tok mono">${escapeHtml(this.tokenizer.formatToken(item.id))}</span>
        <span class="prob-track"><span class="prob-fill" style="width:${wPct}%"></span>${baseLine}</span>
        <span class="prob-pct mono">${(item.prob * 100).toFixed(1)}%</span>
        <span class="prob-logit mono">${item.logit >= 0 ? '+' : ''}${item.logit.toFixed(2)}</span>
      `;
      btn.addEventListener('click', () => {
        if (item.id <= 2) return;
        this.promptText += this.tokenizer.vocab[item.id];
        this.el.promptInput.value = this.promptText;
        this._syncToLastToken();
        this.renderAll();
      });
      this.el.nextTokenBars.appendChild(btn);
    });

    // Árbol Beam Search 3 pasos
    const tree = this.model.beamSearchTree(trace.ids.slice(0, this.inspectedPos + 1), {
      widths: [3, 2, 2],
      temperature: this.temperature,
      topK: this.topK,
      eosId: this.tokenizer.eosId,
    });
    renderBeamTree(this.el.beamTreeSvg, {
      tree,
      tokenizer: this.tokenizer,
      hoverEl: this.el.beamHoverReadout,
      onApplyPath: (pathIds) => {
        const addition = this.tokenizer.decode(pathIds);
        if (!addition) return;
        this.promptText += addition;
        this.el.promptInput.value = this.promptText;
        this._syncToLastToken();
        this.renderAll();
      },
    });
  }

  _renderXrayTab(trace) {
    const { nLayers, nHeads, dModel, dFF, headDim } = this.model.config;
    const edits = this.model.describeSurgery();
    this.el.atlasDims.textContent = `${nLayers} × ${nHeads}`;
    this.el.xrayActiveHead.textContent = `L${this.activeLayer + 1}·H${this.activeHead + 1}`;
    this.el.btnResetSurgery.classList.toggle('hidden', edits.length === 0);
    this.el.surgerySummaryReadout.textContent = edits.length ? edits.join(' · ') : 'Sin cirugía activa';

    // Reconstruir controles por capa y cabeza
    const key = `${nLayers}x${nHeads}`;
    if (this._xrayStructureKey !== key) {
      this._xrayStructureKey = key;
      this.el.layerSurgeryRows.innerHTML = '';

      for (let l = 0; l < nLayers; l++) {
        const box = document.createElement('div');
        box.className = 'layer-row-box';
        box.dataset.layer = String(l);

        const headBar = document.createElement('div');
        headBar.className = 'layer-row-head';
        headBar.innerHTML = `<strong class="mono">Capa ${l + 1}</strong>`;

        const blockBtns = document.createElement('div');
        blockBtns.className = 'btn-group';
        const attnBtn = document.createElement('button');
        attnBtn.type = 'button';
        attnBtn.className = 'surgery-chip';
        attnBtn.dataset.kind = 'attn';
        attnBtn.addEventListener('click', () => {
          const cur = this.model.surgery.layerAttnScale[l];
          this.model.surgery.layerAttnScale[l] = cur === 1 ? 0 : cur === 0 ? 2 : 1;
          this.renderAll();
        });

        const mlpBtn = document.createElement('button');
        mlpBtn.type = 'button';
        mlpBtn.className = 'surgery-chip';
        mlpBtn.dataset.kind = 'mlp';
        mlpBtn.addEventListener('click', () => {
          const cur = this.model.surgery.layerMlpScale[l];
          this.model.surgery.layerMlpScale[l] = cur === 1 ? 0 : cur === 0 ? 2 : 1;
          this.renderAll();
        });

        blockBtns.appendChild(attnBtn);
        blockBtns.appendChild(mlpBtn);
        headBar.appendChild(blockBtns);

        const grid = document.createElement('div');
        grid.className = 'layer-row-heads-grid';
        for (let h = 0; h < nHeads; h++) {
          const tile = document.createElement('div');
          tile.className = 'head-tile';
          tile.dataset.head = String(h);
          tile.innerHTML = `
            <div class="head-tile-top mono"><span>L${l + 1}·H${h + 1}</span><span class="head-peak"></span></div>
            <canvas width="64" height="64"></canvas>
            <button type="button" class="surgery-chip head-btn"></button>
          `;
          tile.addEventListener('click', () => {
            this.activeLayer = l;
            this.activeHead = h;
            this._autoPickBestKey();
            this.renderAll();
          });
          tile.querySelector('.head-btn').addEventListener('click', (ev) => {
            ev.stopPropagation();
            const cur = this.model.surgery.headScales[l][h];
            this.model.surgery.headScales[l][h] = cur === 1 ? 0 : cur === 0 ? 2 : 1;
            this.activeLayer = l;
            this.activeHead = h;
            this.renderAll();
          });
          grid.appendChild(tile);
        }

        box.appendChild(headBar);
        box.appendChild(grid);
        this.el.layerSurgeryRows.appendChild(box);
      }
    }

    // Actualizar estados de capa y mini-mapas de cabezas
    this.el.layerSurgeryRows.querySelectorAll('.layer-row-box').forEach((box) => {
      const l = Number(box.dataset.layer);
      const aScale = this.model.surgery.layerAttnScale[l];
      const mScale = this.model.surgery.layerMlpScale[l];

      const aBtn = box.querySelector('[data-kind="attn"]');
      aBtn.textContent = aScale === 0 ? 'Attn 0× OFF' : aScale > 1 ? `Attn ${aScale}×` : 'Attn 1×';
      aBtn.className = `surgery-chip${aScale === 0 ? ' scale-zero' : aScale > 1 ? ' scale-boost' : ''}`;

      const mBtn = box.querySelector('[data-kind="mlp"]');
      mBtn.textContent = mScale === 0 ? 'MLP 0× OFF' : mScale > 1 ? `MLP ${mScale}×` : 'MLP 1×';
      mBtn.className = `surgery-chip${mScale === 0 ? ' scale-zero' : mScale > 1 ? ' scale-boost' : ''}`;

      const tr = trace.layers[l];
      box.querySelectorAll('.head-tile').forEach((tile) => {
        const h = Number(tile.dataset.head);
        const sc = this.model.surgery.headScales[l][h];
        const effOff = sc * aScale === 0;
        tile.classList.toggle('is-active', l === this.activeLayer && h === this.activeHead);
        tile.classList.toggle('is-ablated', effOff);

        const hBtn = tile.querySelector('.head-btn');
        hBtn.textContent = sc === 0 ? '0× OFF' : sc > 1 ? `${sc}× AMP` : '1×';
        hBtn.className = `surgery-chip head-btn${sc === 0 ? ' scale-zero' : sc > 1 ? ' scale-boost' : ''}`;

        const off = h * trace.T * trace.T + this.inspectedPos * trace.T;
        let peak = 0;
        for (let s = 0; s <= this.inspectedPos; s++) {
          if (tr.attn[off + s] > peak) peak = tr.attn[off + s];
        }
        tile.querySelector('.head-peak').textContent = `${Math.round(peak * 100)}%`;
        drawMiniHeadCanvas(tile.querySelector('canvas'), tr.attn, h, trace.T, effOff);
      });
    });

    // Matriz ampliada T x T
    this._heatmapGeom = drawZoomHeatmap(this.el.attentionHeatmap, {
      model: this.model,
      trace,
      tokenizer: this.tokenizer,
      activeLayer: this.activeLayer,
      activeHead: this.activeHead,
      inspectedPos: this.inspectedPos,
      inspectedKeyPos: this.inspectedKeyPos,
    });

    // Escáner ΔKL
    if (!this._lastKlScan) this._runKlScan();
    const scan = this._lastKlScan;
    const maxKl = Math.max(0.05, ...scan.heads.map((h) => h.kl));
    this.el.klScannerBars.innerHTML = '';
    scan.heads.forEach((item) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'scan-row mono';
      const pct = Math.max(2, (item.kl / maxKl) * 100).toFixed(1);
      btn.innerHTML = `
        <span>${item.label}</span>
        <span class="scan-track"><span class="scan-fill${item.topChanged ? ' is-high' : ''}" style="width:${pct}%"></span></span>
        <span>${item.kl.toFixed(2)} b${item.topChanged ? ' !' : ''}</span>
      `;
      btn.title = 'Clic para silenciar (0×) o restaurar esta cabeza';
      btn.addEventListener('click', () => {
        const cur = this.model.surgery.headScales[item.layer][item.head];
        this.model.surgery.headScales[item.layer][item.head] = cur === 0 ? 1 : 0;
        this.activeLayer = item.layer;
        this.activeHead = item.head;
        this.renderAll();
      });
      this.el.klScannerBars.appendChild(btn);
    });

    // Generación Paralela: Original vs Cirugía
    const par = compareParallelGeneration(this.model, trace.ids, {
      maxTokens: 12,
      temperature: this.temperature,
      topK: this.topK,
      seed: this.parallelSeed,
      eosId: this.tokenizer.eosId,
    });
    const renderTokList = (container, list, markFrom) => {
      container.innerHTML = '';
      list.forEach((step, idx) => {
        const sp = document.createElement('span');
        sp.className = `ptok${markFrom >= 0 && idx >= markFrom ? ' is-diff' : ''}`;
        sp.textContent = this.tokenizer.formatToken(step.tokenId);
        sp.title = `P = ${(step.prob * 100).toFixed(1)}%`;
        container.appendChild(sp);
      });
    };
    renderTokList(this.el.parallelOrig, par.original, -1);
    renderTokList(this.el.parallelEdit, par.edited, par.firstDiff);
    this.el.parallelDiffNote.textContent = !this.model.hasActiveSurgery()
      ? 'Silencia una cabeza, capa o neurona MLP para contrastar la divergencia paralela.'
      : par.firstDiff === -1
        ? 'Las continuaciones coinciden con esta semilla; prueba silenciar una cabeza con mayor ΔKL.'
        : `Primera divergencia en el token generado #${par.firstDiff + 1} (semilla ${this.parallelSeed}).`;

    // Microscopio Q·K·V
    const t = this.inspectedPos;
    const s = Math.min(this.inspectedKeyPos, t);
    const tr = trace.layers[this.activeLayer];
    const hOff = this.activeHead * headDim;
    const qS = tr.q.subarray(t * dModel + hOff, t * dModel + hOff + headDim);
    const kS = tr.k.subarray(s * dModel + hOff, s * dModel + hOff + headDim);
    const vS = tr.v.subarray(s * dModel + hOff, s * dModel + hOff + headDim);
    const prod = new Float64Array(headDim);
    let dot = 0;
    let maxA = 0.5;
    for (let i = 0; i < headDim; i++) {
      prod[i] = qS[i] * kS[i];
      dot += prod[i];
      maxA = Math.max(maxA, Math.abs(qS[i]), Math.abs(kS[i]), Math.abs(prod[i]), Math.abs(vS[i]));
    }
    const rowOff = this.activeHead * trace.T * trace.T + t * trace.T;
    const sc = tr.scores[rowOff + s];
    const alpha = tr.attn[rowOff + s];
    this.el.qkPairLabel.textContent = `L${this.activeLayer + 1}·H${this.activeHead + 1} · Q[${t} "${this.tokenizer.formatToken(trace.ids[t])}"] · K[${s} "${this.tokenizer.formatToken(trace.ids[s])}"]`;
    this.el.qkFormulaReadout.textContent = `(${dot.toFixed(2)})/√${headDim} = ${sc.toFixed(2)} → ${(alpha * 100).toFixed(1)}%`;

    this.el.qkvInspector.innerHTML = '';
    const isDark = this.theme === 'dark';
    [
      { lbl: `Q[${t}]`, vec: qS, tail: `‖${l2Norm(qS).toFixed(1)}‖` },
      { lbl: `K[${s}]`, vec: kS, tail: `‖${l2Norm(kS).toFixed(1)}‖` },
      { lbl: 'Q ⊙ K', vec: prod, tail: `Σ${dot.toFixed(1)}` },
      { lbl: `V[${s}]`, vec: vS, tail: `‖${l2Norm(vS).toFixed(1)}‖` },
    ].forEach((r) => {
      const div = document.createElement('div');
      div.className = 'vec-row mono';
      const cellsHtml = Array.from(r.vec)
        .map((val) => {
          const { bg, fg } = divergingColor(val, maxA, isDark);
          return `<div class="vec-cell" style="background:${bg};color:${fg}" title="${val.toFixed(4)}">${val.toFixed(1)}</div>`;
        })
        .join('');
      div.innerHTML = `<span>${r.lbl}</span><div class="vec-cells">${cellsHtml}</div><span style="text-align:right;font-size:0.7rem">${r.tail}</span>`;
      this.el.qkvInspector.appendChild(div);
    });

    // Neuronas MLP con cirugía por neurona individual
    const preSlice = tr.mlpPre.subarray(t * dFF, (t + 1) * dFF);
    const actSlice = tr.mlpAct.subarray(t * dFF, (t + 1) * dFF);
    const nScales = this.model.surgery.mlpNeuronScales[this.activeLayer];
    let activeN = 0;
    let maxAct = 0.5;
    for (let i = 0; i < dFF; i++) {
      if (actSlice[i] > 0.05) activeN++;
      maxAct = Math.max(maxAct, Math.abs(actSlice[i]));
    }
    this.el.mlpStatsReadout.textContent = `Capa ${this.activeLayer + 1} · activas (>0.05): ${activeN}/${dFF} (${Math.round((activeN / dFF) * 100)}%)`;

    this.el.mlpNeurons.innerHTML = '';
    for (let i = 0; i < dFF; i++) {
      const scN = nScales[i];
      const { bg } = divergingColor(actSlice[i], maxAct, isDark);
      const cell = document.createElement('div');
      cell.className = `mlp-cell${scN === 0 ? ' is-off' : scN > 1 ? ' is-boost' : ''}`;
      cell.style.backgroundColor = bg;
      cell.title = `Neurona #${i} (${scN}×): pre=${preSlice[i].toFixed(3)}, GELU=${actSlice[i].toFixed(3)}`;
      cell.addEventListener('mouseenter', () => {
        this.el.mlpHoverReadout.textContent = `L${this.activeLayer + 1} Neurona #${i} (${scN}×) · pre=${preSlice[i].toFixed(3)} → GELU=${actSlice[i].toFixed(3)} (clic para 0× / 2× / 1×)`;
      });
      cell.addEventListener('click', () => {
        nScales[i] = scN === 1 ? 0 : scN === 0 ? 2 : 1;
        this.renderAll();
      });
      this.el.mlpNeurons.appendChild(cell);
    }
  }

  _renderCausalTab() {
    if (!this._lastCausal) {
      this._runCausalNow();
      return;
    }
    const res = this._lastCausal;
    const tName = this.tokenizer.formatToken(res.targetId);
    const fName = this.tokenizer.formatToken(res.foilId);
    const isEn = this.i18n.lang === 'en';
    this.el.causalSummaryStrip.innerHTML =
      `<span>${isEn ? 'Target' : 'Objetivo'}: <strong>"${escapeHtml(tName)}"</strong> vs ${isEn ? 'Foil' : 'Contraste'}: <strong>"${escapeHtml(fName)}"</strong></span>` +
      `<span>${isEn ? 'Clean Δ' : 'Δ limpio'}: <strong>${res.cleanDiff >= 0 ? '+' : ''}${res.cleanDiff.toFixed(2)}</strong> (P=${(res.cleanProbs.target * 100).toFixed(1)}%)</span>` +
      `<span>${isEn ? 'Corrupt Δ' : 'Δ corrupto'}: <strong>${res.corruptDiff >= 0 ? '+' : ''}${res.corruptDiff.toFixed(2)}</strong> (P=${(res.corruptProbs.target * 100).toFixed(1)}%)</span>`;

    this._causalGeom = drawCausalMatrix(this.el.causalMatrixCanvas, res, this.tokenizer);

    const sorted = [...res.headEffects].sort((a, b) => Math.abs(b.recovery) - Math.abs(a.recovery));
    const maxAbs = Math.max(0.25, ...sorted.map((h) => Math.abs(h.recovery)));
    this.el.causalHeadsBars.innerHTML = '';
    sorted.forEach((h) => {
      const div = document.createElement('div');
      div.className = 'scan-row mono';
      const wPct = Math.min(100, Math.max(2, (Math.abs(h.recovery) / maxAbs) * 100)).toFixed(1);
      const cls = h.recovery < 0 ? ' is-neg' : h.recovery > 0.35 ? ' is-high' : '';
      div.innerHTML = `
        <span>${h.label}</span>
        <span class="scan-track"><span class="scan-fill${cls}" style="width:${wPct}%"></span></span>
        <span>${h.recovery >= 0 ? '+' : ''}${(h.recovery * 100).toFixed(0)}%</span>
      `;
      this.el.causalHeadsBars.appendChild(div);
    });
  }

  _renderLensTab(trace) {
    const pos = this.inspectedPos;
    this.el.lensPosLabel.textContent = `t = ${pos} ("${this.tokenizer.formatToken(trace.ids[pos])}")`;
    const stages = computeLogitLens(this.model, trace, pos, {
      temperature: this.temperature,
      topK: 0,
      topN: 5,
    });

    this.el.logitLensStages.innerHTML = '';
    stages.forEach((st, idx) => {
      const row = document.createElement('div');
      row.className = `lens-row${idx === stages.length - 1 ? ' is-final' : ''}`;
      const pills = st.top
        .map(
          (c, rank) =>
            `<div class="lens-pill mono" style="background:rgba(27,77,137,${(rank === 0 ? 0.08 + c.prob * 0.28 : 0.03 + c.prob * 0.12).toFixed(2)})"><span>${escapeHtml(this.tokenizer.formatToken(c.id))}</span><span>${(c.prob * 100).toFixed(1)}%</span></div>`
        )
        .join('');
      row.innerHTML = `<div><strong>${st.label}</strong><div class="muted-note mono">H=${st.entropy.toFixed(2)}b</div></div><div class="lens-candidates">${pills}</div>`;
      this.el.logitLensStages.appendChild(row);
    });

    drawEntropyCurve(this.el.entropyCurveCanvas, stages, this.model.config.vocabSize);

    const maxNorm = Math.max(...stages.map((s) => s.residualNorm), 1e-6);
    this.el.residualNorms.innerHTML = '';
    stages.forEach((st) => {
      const item = document.createElement('div');
      item.className = 'norm-item mono';
      item.innerHTML = `
        <span class="muted-note">${st.short}</span>
        <span class="norm-bar-track"><span class="norm-bar-fill" style="width:${((st.residualNorm / maxNorm) * 100).toFixed(1)}%"></span></span>
        <strong>${st.residualNorm.toFixed(2)}</strong>
      `;
      this.el.residualNorms.appendChild(item);
    });
  }

  _renderEmbedTab(trace) {
    const pca = computeExactPCA2D(this.model.wte.data, this.model.config.vocabSize, this.model.config.dModel);
    const pct1 = Math.round(pca.explained[0] * 100);
    const pct2 = Math.round(pca.explained[1] * 100);
    this.el.pcaVarianceReadout.textContent = `PC1 ${pct1}% + PC2 ${pct2}% = ${pct1 + pct2}%`;
    this._pcaNodes = drawPCAMap(this.el.pcaChart, {
      pca,
      tokenizer: this.tokenizer,
      activeIds: trace.ids,
    });
    this._renderNeighborsFor(trace.ids[this.inspectedPos]);
  }

  _renderNeighborsFor(tokenId) {
    const tokStr = this.tokenizer.formatToken(tokenId);
    this.el.pcaHoverReadout.textContent = `Token #${tokenId} "${tokStr}" · similitud coseno en R^${this.model.config.dModel}`;
    const nbrs = cosineNearestNeighbors(this.model, tokenId, 8);
    this.el.pcaNeighborsList.innerHTML = '';
    nbrs.forEach((n) => {
      const row = document.createElement('div');
      row.className = 'neighbor-item mono';
      row.innerHTML = `<span>${escapeHtml(this.tokenizer.formatToken(n.id))} <span class="muted-note">#${n.id}</span></span><strong>${n.sim.toFixed(3)}</strong>`;
      this.el.pcaNeighborsList.appendChild(row);
    });
  }

  _renderTrainTab(trace) {
    drawLossChart(this.el.lossChart, this.history, this.model.config.vocabSize);

    const { nLayers, nHeads } = this.model.config;
    const key = `${nLayers}x${nHeads}`;
    if (this._crystKey !== key) {
      this._crystKey = key;
      this.el.liveCrystGrid.innerHTML = '';
      for (let l = 0; l < nLayers; l++) {
        for (let h = 0; h < nHeads; h++) {
          const tile = document.createElement('div');
          tile.className = 'cryst-tile mono';
          tile.innerHTML = `<span>L${l + 1}·H${h + 1}</span><canvas width="68" height="68"></canvas>`;
          this.el.liveCrystGrid.appendChild(tile);
        }
      }
    }

    const tiles = this.el.liveCrystGrid.querySelectorAll('.cryst-tile');
    let idx = 0;
    for (let l = 0; l < nLayers; l++) {
      for (let h = 0; h < nHeads; h++) {
        drawMiniHeadCanvas(tiles[idx].querySelector('canvas'), trace.layers[l].attn, h, trace.T, false);
        idx++;
      }
    }
  }

  renderAll() {
    if (!this.model || !this.tokenizer) return;
    const ids = this._getContextIds();
    const trace = this.model.forward(ids);
    if (this.inspectedPos >= trace.T) this.inspectedPos = trace.T - 1;
    if (this.inspectedKeyPos > this.inspectedPos) this.inspectedKeyPos = this.inspectedPos;

    let baseTrace = null;
    if (this.model.hasActiveSurgery()) {
      const unit = createDefaultSurgery(this.model.config.nLayers, this.model.config.nHeads, this.model.config.dFF);
      baseTrace = this.model.forward(ids, { surgery: unit });
    }

    this._renderTelemetry();
    this._renderTokenRibbon(trace);

    if (this.activeTab === 'explore') this._renderExploreTab(trace, baseTrace);
    else if (this.activeTab === 'xray') this._renderXrayTab(trace);
    else if (this.activeTab === 'causal') this._renderCausalTab();
    else if (this.activeTab === 'lens') this._renderLensTab(trace);
    else if (this.activeTab === 'embed') this._renderEmbedTab(trace);
    else if (this.activeTab === 'train') this._renderTrainTab(trace);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.__microGptStudio = new MicroGPTStudio();
});
