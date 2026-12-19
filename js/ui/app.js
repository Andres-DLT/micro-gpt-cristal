/**
 * Orquestador principal de Micro-GPT · Caja de Cristal.
 * Conecta el motor Transformer con los 4 instrumentos analíticos,
 * el entrenamiento en vivo sin bloqueo, la generación paso a paso,
 * los experimentos guiados y la importación/exportación de checkpoints.
 */

import { MicroGPT, ARCHITECTURE_PRESETS } from '../engine/transformer.js';
import { AdamW } from '../engine/optimizer.js';
import { CORPORA, CorpusDataset } from '../engine/corpora.js';
import { CharTokenizer } from '../engine/tokenizer.js';
import { PRNG } from '../engine/rng.js';
import { softmax, klDivergenceBits } from '../engine/math.js';

import { AttentionView } from './attention-view.js';
import { LogitLensView } from './logit-lens-view.js';
import { InternalsView } from './internals-view.js';
import { ChartsView } from './charts-view.js';
import { PRETRAINED_CHECKPOINTS } from '../../assets/checkpoints/index.js';

class MicroGPTApp {
  constructor() {
    this.corpusId = 'nombres';
    this.presetId = 'cristal';
    this.customText = 'hola cristal\nhola mundo\ncristal vivo\nmundo limpio\ncaja de cristal';

    this.dataset = null;
    this.model = null;
    this.optimizer = null;
    this.rng = new PRNG(2026);
    this.genRng = new PRNG(9001);

    this.stepCount = 0;
    this.history = [];
    this.isTraining = false;
    this.isGenerating = false;
    this._trainRaf = null;
    this._genTimer = null;
    this._lastFpsTime = performance.now();
    this._stepsSinceFps = 0;
    this.stepsPerSec = 0;

    // Estado de inspección compartida entre instrumentos
    this.promptText = CORPORA.nombres.defaultPrompt;
    this.basePromptLen = this.promptText.length;
    this.activeLayer = 0;
    this.activeHead = 0;
    this.inspectedPos = 0;
    this.inspectedKeyPos = 0;
    this.temperature = 0.7;
    this.topK = 8;
    this.lr = 0.008;
    this.statusText = 'Inicializando…';

    this._cacheElements();
    this._initViews();
    this._bindControls();
    this._loadCorpus(this.corpusId, { tryPretrained: true });
  }

  _cacheElements() {
    this.el = {
      corpusSelect: document.getElementById('corpus-select'),
      presetSelect: document.getElementById('preset-select'),
      btnExport: document.getElementById('btn-export'),
      inputImport: document.getElementById('input-import'),

      metricStep: document.getElementById('metric-step'),
      metricLoss: document.getElementById('metric-loss'),
      metricBaseline: document.getElementById('metric-baseline'),
      metricPpl: document.getElementById('metric-ppl'),
      metricParams: document.getElementById('metric-params'),
      metricVocab: document.getElementById('metric-vocab'),
      metricStatus: document.getElementById('metric-status'),

      btnTrainToggle: document.getElementById('btn-train-toggle'),
      btnStep1: document.getElementById('btn-step-1'),
      btnStep50: document.getElementById('btn-step-50'),
      btnReset: document.getElementById('btn-reset'),
      btnLoadPretrained: document.getElementById('btn-load-pretrained'),
      lrSlider: document.getElementById('lr-slider'),
      lrValue: document.getElementById('lr-value'),

      promptInput: document.getElementById('prompt-input'),
      btnGenerate: document.getElementById('btn-generate'),
      btnGenOne: document.getElementById('btn-gen-one'),
      btnClearGen: document.getElementById('btn-clear-gen'),
      tempSlider: document.getElementById('temp-slider'),
      tempValue: document.getElementById('temp-value'),
      topkSlider: document.getElementById('topk-slider'),
      topkValue: document.getElementById('topk-value'),

      tokenRibbon: document.getElementById('token-ribbon'),
      tokenPosReadout: document.getElementById('token-pos-readout'),
      btnResetSurgery: document.getElementById('btn-reset-surgery'),

      expBirth: document.getElementById('exp-birth'),
      expSurgery: document.getElementById('exp-surgery'),
      expInduction: document.getElementById('exp-induction'),

      corpusSummaryMeta: document.getElementById('corpus-summary-meta'),
      corpusDescription: document.getElementById('corpus-description'),
      corpusTextarea: document.getElementById('corpus-textarea'),
      btnApplyCorpus: document.getElementById('btn-apply-corpus'),
      corpusDrawer: document.getElementById('corpus-drawer'),
    };
  }

  _initViews() {
    this.attentionView = new AttentionView({
      onSelectHead: (l, h) => {
        this.activeLayer = l;
        this.activeHead = h;
        this._autoPickBestKey();
        this.renderAll();
      },
      onCycleHeadScale: (l, h) => {
        const cur = this.model.headScales[l][h];
        const next = cur === 1 ? 0 : cur === 0 ? 2 : 1;
        this.model.setHeadScale(l, h, next);
        this.activeLayer = l;
        this.activeHead = h;
        this.statusText = this.model.hasActiveSurgery()
          ? `Cirugía activa en L${l + 1}·H${h + 1} (${next}×)`
          : 'Todas las cabezas en modo normal (1×)';
        this.renderAll();
      },
      onSelectQueryPos: (pos) => {
        this.inspectedPos = pos;
        this._autoPickBestKey();
        this.renderAll();
      },
      onSelectKeyPos: (keyPos) => {
        this.inspectedKeyPos = Math.min(keyPos, this.inspectedPos);
        this.renderAll();
      },
      onSelectQueryAndKey: (qPos, kPos) => {
        this.inspectedPos = qPos;
        this.inspectedKeyPos = Math.min(kPos, qPos);
        this.renderAll();
      },
    });

    this.logitLensView = new LogitLensView({
      onAppendToken: (tokenId) => {
        this.stopGeneration();
        const tok = this.dataset.tokenizer.vocab[tokenId];
        if (!tok || tokenId === this.dataset.tokenizer.bosId) return;
        if (tokenId === this.dataset.tokenizer.eosId) {
          this.statusText = 'Token ⟨EOS⟩ seleccionado (fin de secuencia)';
          this._renderTelemetry();
          return;
        }
        this.promptText += tok;
        this.el.promptInput.value = this.promptText;
        this._syncSelectionToEnd();
        this.renderAll();
      },
    });

    this.internalsView = new InternalsView();
    this.chartsView = new ChartsView();
  }

  _bindControls() {
    this.el.corpusSelect.addEventListener('change', () => {
      const next = this.el.corpusSelect.value;
      if (next === 'custom') {
        this.corpusId = 'custom';
        this.el.corpusDrawer.open = true;
        this.el.corpusDescription.textContent =
          'Pega o escribe cualquier texto (una secuencia por línea) y pulsa "Entrenar nuevo modelo con este texto".';
        this.el.corpusTextarea.value = this.customText;
        this._buildFreshModel(this.customText, { defaultPrompt: this.customText.split('\n')[0].slice(0, 6) });
      } else {
        this._loadCorpus(next, { tryPretrained: this.presetId === 'cristal' });
      }
    });

    this.el.presetSelect.addEventListener('change', () => {
      this.presetId = this.el.presetSelect.value;
      this._loadCorpus(this.corpusId, { tryPretrained: this.presetId === 'cristal' && this.corpusId !== 'custom' });
    });

    this.el.btnTrainToggle.addEventListener('click', () => {
      if (this.isTraining) this.stopTraining();
      else this.startTraining();
    });

    this.el.btnStep1.addEventListener('click', () => {
      this.stopTraining();
      this.trainStep(true);
      this.statusText = `Paso ${this.stepCount} completado (+1)`;
      this.renderAll();
    });

    this.el.btnStep50.addEventListener('click', () => {
      this.runStepsBurst(50);
    });

    this.el.btnReset.addEventListener('click', () => {
      this.stopTraining();
      this.stopGeneration();
      const source = this.corpusId === 'custom' ? this.el.corpusTextarea.value : CORPORA[this.corpusId].lines;
      this._buildFreshModel(source, { defaultPrompt: this.promptText });
      this.statusText = 'Pesos reiniciados al azar (paso 0)';
      this.renderAll();
    });

    this.el.btnLoadPretrained.addEventListener('click', () => {
      if (this.corpusId === 'custom') {
        this.corpusId = 'nombres';
        this.el.corpusSelect.value = 'nombres';
      }
      this.presetId = 'cristal';
      this.el.presetSelect.value = 'cristal';
      this._loadCorpus(this.corpusId, { tryPretrained: true });
    });

    this.el.lrSlider.addEventListener('input', () => {
      this.lr = Number(this.el.lrSlider.value);
      this.el.lrValue.textContent = this.lr.toFixed(3);
      if (this.optimizer) this.optimizer.lr = this.lr;
    });

    this.el.promptInput.addEventListener('input', () => {
      this.stopGeneration();
      this.promptText = this.el.promptInput.value;
      this.basePromptLen = this.promptText.length;
      this._syncSelectionToEnd();
      this.renderAll();
    });

    this.el.tempSlider.addEventListener('input', () => {
      this.temperature = Number(this.el.tempSlider.value);
      this.el.tempValue.textContent = this.temperature.toFixed(2);
      this.renderAll();
    });

    this.el.topkSlider.addEventListener('input', () => {
      this.topK = Number(this.el.topkSlider.value);
      this.el.topkValue.textContent = String(this.topK);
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

    this.el.btnClearGen.addEventListener('click', () => {
      this.stopGeneration();
      const fallback = this.corpusId === 'custom'
        ? (this.dataset.lines[0] || '').slice(0, 6)
        : CORPORA[this.corpusId].defaultPrompt;
      this.promptText = fallback;
      this.basePromptLen = fallback.length;
      this.el.promptInput.value = this.promptText;
      this._syncSelectionToEnd();
      this.renderAll();
    });

    this.el.btnResetSurgery.addEventListener('click', () => {
      this.model.resetHeadScales();
      this.statusText = 'Cirugía restaurada · todas las cabezas en 1×';
      this.renderAll();
    });

    this.el.btnApplyCorpus.addEventListener('click', () => {
      const txt = this.el.corpusTextarea.value.trim();
      if (!txt) return;
      this.customText = txt;
      this.corpusId = 'custom';
      this.el.corpusSelect.value = 'custom';
      const firstLine = txt.split(/\r?\n/).find((l) => l.trim().length > 0) || '';
      const prompt = firstLine.slice(0, Math.min(8, Math.max(2, Math.floor(firstLine.length / 2))));
      this._buildFreshModel(txt, { defaultPrompt: prompt });
      this.startTraining();
    });

    // Exportar / Importar JSON
    this.el.btnExport.addEventListener('click', () => this._exportCheckpoint());
    this.el.inputImport.addEventListener('change', (ev) => this._importCheckpoint(ev));

    // Experimentos guiados de 1 clic
    this.el.expBirth.addEventListener('click', () => this._runExpBirth());
    this.el.expSurgery.addEventListener('click', () => this._runExpDominantSurgery());
    this.el.expInduction.addEventListener('click', () => this._runExpArithmetic());
  }

  async _loadCorpus(corpusId, { tryPretrained = true } = {}) {
    this.stopTraining();
    this.stopGeneration();
    this.corpusId = corpusId;

    const corpus = CORPORA[corpusId];
    if (!corpus) return;

    this.el.corpusDescription.textContent = corpus.description;
    this.el.corpusTextarea.value = corpus.lines.join('\n');

    const canLoadPretrained = tryPretrained && this.presetId === 'cristal';
    this.el.btnLoadPretrained.disabled = corpusId === 'custom';

    if (canLoadPretrained && PRETRAINED_CHECKPOINTS[corpusId]) {
      const payload = PRETRAINED_CHECKPOINTS[corpusId];
      this._applyCheckpointPayload(payload, corpus.lines, corpus.defaultPrompt);
      this.statusText = `Pre-entrenado (${this.stepCount} pasos) · listo para inspeccionar`;
      this.renderAll();
      return;
    }

    this._buildFreshModel(corpus.lines, { defaultPrompt: corpus.defaultPrompt });
    this.statusText = 'Modelo recién inicializado (paso 0) · pulsa Entrenar en vivo';
    this.renderAll();
  }

  _applyCheckpointPayload(payload, lines, defaultPrompt) {
    const tokenizer = CharTokenizer.fromJSON(payload.tokenizer);
    const model = MicroGPT.fromJSON(payload.model);
    this.dataset = new CorpusDataset(lines, {
      blockSize: model.config.blockSize,
      seed: 2026,
      tokenizer,
    });
    this.model = model;
    this.optimizer = new AdamW(this.model.params, { lr: this.lr, weightDecay: 0.01, maxGradNorm: 1.0 });
    this.stepCount = payload.steps ?? 0;
    this.history = Array.isArray(payload.history) ? [...payload.history] : [];
    this.rng = new PRNG(2026 + this.stepCount);

    this.activeLayer = Math.min(this.activeLayer, this.model.config.nLayer - 1);
    this.activeHead = Math.min(this.activeHead, this.model.config.nHead - 1);

    this.promptText = defaultPrompt;
    this.basePromptLen = defaultPrompt.length;
    this.el.promptInput.value = this.promptText;
    this._updateCorpusSummary();
    this._syncSelectionToEnd();
  }

  _buildFreshModel(source, { defaultPrompt = '' } = {}) {
    const preset = ARCHITECTURE_PRESETS[this.presetId] ?? ARCHITECTURE_PRESETS.cristal;
    this.dataset = new CorpusDataset(source, {
      blockSize: preset.blockSize,
      seed: 2026,
    });
    this.model = new MicroGPT({
      vocabSize: this.dataset.tokenizer.vocabSize,
      blockSize: preset.blockSize,
      nLayer: preset.nLayer,
      nHead: preset.nHead,
      nEmbd: preset.nEmbd,
      ffnDim: preset.ffnDim,
      seed: 42 + Math.floor(Math.random() * 1000),
    });
    this.optimizer = new AdamW(this.model.params, {
      lr: this.lr,
      weightDecay: 0.01,
      maxGradNorm: 1.0,
    });
    this.rng = new PRNG(2026);
    this.stepCount = 0;

    const initTrain = this.model.evaluateLoss(this.dataset.train.slice(0, Math.min(10, this.dataset.train.length)));
    const initVal = this.model.evaluateLoss(this.dataset.val.slice(0, Math.min(10, this.dataset.val.length)));
    this.history = [{ step: 0, trainLoss: initTrain, valLoss: initVal }];

    this.activeLayer = 0;
    this.activeHead = 0;
    this.promptText = defaultPrompt;
    this.basePromptLen = defaultPrompt.length;
    this.el.promptInput.value = this.promptText;
    this._updateCorpusSummary();
    this._syncSelectionToEnd();
  }

  _updateCorpusSummary() {
    if (!this.dataset) return;
    this.el.corpusSummaryMeta.textContent = `${this.dataset.lines.length} líneas · ${this.dataset.train.length} train / ${this.dataset.val.length} val · V=${this.dataset.tokenizer.vocabSize}`;
  }

  _getContextIds() {
    const raw = this.dataset.tokenizer.encode(this.promptText, { addBos: true });
    const maxLen = this.model.config.blockSize;
    return raw.length > maxLen ? raw.slice(raw.length - maxLen) : raw;
  }

  _syncSelectionToEnd() {
    if (!this.dataset || !this.model) return;
    const ids = this._getContextIds();
    this.inspectedPos = Math.max(0, ids.length - 1);
    this._autoPickBestKey();
  }

  _autoPickBestKey() {
    if (!this.model || !this.dataset) return;
    const ids = this._getContextIds();
    const trace = this.model.forward(ids);
    const t = Math.min(this.inspectedPos, trace.T - 1);
    this.inspectedPos = t;
    const tr = trace.layers[this.activeLayer];
    const rowOff = this.activeHead * trace.T * trace.T + t * trace.T;
    let bestS = 0;
    let bestW = -1;
    for (let s = 0; s <= t; s++) {
      if (tr.attn[rowOff + s] > bestW) {
        bestW = tr.attn[rowOff + s];
        bestS = s;
      }
    }
    this.inspectedKeyPos = bestS;
  }

  /* ------------------------------------------------------------------------
     Entrenamiento en vivo (sin bloquear la interfaz)
     ------------------------------------------------------------------------ */
  trainStep(recordVal = false) {
    const batchSize = 8;
    const batch = this.dataset.sampleBatch(batchSize, this.rng, 'train');
    this.model.zeroGrad();
    let batchLoss = 0;
    for (const sample of batch) {
      const { loss } = this.model.forwardBackward(sample.input, sample.target, 1 / batch.length);
      batchLoss += loss;
    }
    batchLoss /= batch.length;
    this.optimizer.step(this.lr);
    this.stepCount += 1;

    let valLoss = null;
    if (recordVal || this.stepCount % 5 === 0) {
      valLoss = this.model.evaluateLoss(this.dataset.val.slice(0, Math.min(10, this.dataset.val.length)));
    }
    this.history.push({ step: this.stepCount, trainLoss: batchLoss, valLoss });
    if (this.history.length > 500) {
      // Diezmado ligero para mantener fluidez en sesiones largas
      this.history = this.history.filter((_, idx) => idx === 0 || idx === this.history.length - 1 || idx % 2 === 0);
    }
    return batchLoss;
  }

  startTraining() {
    if (this.isTraining) return;
    this.stopGeneration();
    this.isTraining = true;
    this._lastFpsTime = performance.now();
    this._stepsSinceFps = 0;
    this.el.btnTrainToggle.textContent = 'Pausar entrenamiento';
    this.el.btnTrainToggle.classList.add('is-running');
    this.statusText = 'Entrenando en vivo…';

    const tick = () => {
      if (!this.isTraining) return;
      const frameStart = performance.now();
      let stepsThisFrame = 0;

      // Presupuesto de ~18ms por fotograma para mantener 50-60 FPS en la UI
      while (performance.now() - frameStart < 18 && stepsThisFrame < 4) {
        this.trainStep(false);
        stepsThisFrame++;
        this._stepsSinceFps++;
      }

      const now = performance.now();
      if (now - this._lastFpsTime >= 600) {
        this.stepsPerSec = (this._stepsSinceFps * 1000) / (now - this._lastFpsTime);
        this._lastFpsTime = now;
        this._stepsSinceFps = 0;
        this.statusText = `Entrenando en vivo · ${this.stepsPerSec.toFixed(1)} pasos/s`;
      }

      this.renderAll({ skipPcaEveryOther: this.stepCount % 3 !== 0 });
      this._trainRaf = requestAnimationFrame(tick);
    };

    this._trainRaf = requestAnimationFrame(tick);
  }

  stopTraining() {
    if (!this.isTraining) return;
    this.isTraining = false;
    if (this._trainRaf) cancelAnimationFrame(this._trainRaf);
    this._trainRaf = null;
    this.el.btnTrainToggle.textContent = 'Entrenar en vivo';
    this.el.btnTrainToggle.classList.remove('is-running');
    this.statusText = `Pausado en paso ${this.stepCount}`;
    this.renderAll();
  }

  runStepsBurst(totalSteps) {
    this.stopTraining();
    this.stopGeneration();
    let remaining = totalSteps;
    this.statusText = `Ejecutando +${totalSteps} pasos…`;
    this._renderTelemetry();

    const chunk = () => {
      const start = performance.now();
      while (remaining > 0 && performance.now() - start < 24) {
        this.trainStep(remaining === 1);
        remaining--;
      }
      this.renderAll({ skipPcaEveryOther: remaining > 0 });
      if (remaining > 0) {
        requestAnimationFrame(chunk);
      } else {
        this.statusText = `Ráfaga completada · paso ${this.stepCount}`;
        this.renderAll();
      }
    };
    requestAnimationFrame(chunk);
  }

  /* ------------------------------------------------------------------------
     Generación autorregresiva paso a paso
     ------------------------------------------------------------------------ */
  generateOneToken() {
    const ids = this._getContextIds();
    const { tokenId } = this.model.sampleNext(ids, {
      temperature: this.temperature,
      topK: this.topK,
      rng: this.genRng,
    });
    if (tokenId === this.dataset.tokenizer.eosId) {
      this.statusText = 'Generación completada (⟨EOS⟩ alcanzado)';
      this.stopGeneration();
      this.renderAll();
      return false;
    }
    const ch = this.dataset.tokenizer.vocab[tokenId];
    if (ch && tokenId !== this.dataset.tokenizer.bosId) {
      this.promptText += ch;
      this.el.promptInput.value = this.promptText;
      this._syncSelectionToEnd();
      this.renderAll();
    }
    return true;
  }

  startGeneration() {
    this.stopTraining();
    if (this.isGenerating) return;
    this.isGenerating = true;
    this.el.btnGenerate.textContent = 'Detener';
    this.statusText = 'Generando token a token…';
    let count = 0;
    const maxNew = Math.max(8, this.model.config.blockSize - 2);

    const next = () => {
      if (!this.isGenerating) return;
      const ok = this.generateOneToken();
      count++;
      if (!ok || count >= maxNew) {
        this.stopGeneration();
        if (ok) {
          this.statusText = `Generados ${count} tokens`;
          this._renderTelemetry();
        }
        return;
      }
      this._genTimer = setTimeout(next, 210);
    };
    next();
  }

  stopGeneration() {
    this.isGenerating = false;
    if (this._genTimer) clearTimeout(this._genTimer);
    this._genTimer = null;
    this.el.btnGenerate.textContent = 'Generar';
  }

  /* ------------------------------------------------------------------------
     Experimentos guiados de 1 clic
     ------------------------------------------------------------------------ */
  _runExpBirth() {
    this.stopGeneration();
    this.stopTraining();
    const source = this.corpusId === 'custom' ? this.el.corpusTextarea.value : CORPORA[this.corpusId].lines;
    this._buildFreshModel(source, { defaultPrompt: this.promptText });
    this.renderAll();
    this.startTraining();
    this.statusText = 'Experimento: observando emerger la atención desde ruido aleatorio…';
    this._renderTelemetry();
  }

  _runExpDominantSurgery() {
    this.stopTraining();
    this.stopGeneration();
    this.model.resetHeadScales();

    const ids = this._getContextIds();
    const baseTrace = this.model.forward(ids);
    const V = this.model.config.vocabSize;
    const pos = Math.min(this.inspectedPos, baseTrace.T - 1);
    const baseProbs = softmax(baseTrace.logits.subarray(pos * V, (pos + 1) * V), this.temperature, this.topK);

    let bestLayer = 0;
    let bestHead = 0;
    let maxKl = -1;

    for (let l = 0; l < this.model.config.nLayer; l++) {
      for (let h = 0; h < this.model.config.nHead; h++) {
        this.model.setHeadScale(l, h, 0);
        const abTrace = this.model.forward(ids);
        const abProbs = softmax(abTrace.logits.subarray(pos * V, (pos + 1) * V), this.temperature, this.topK);
        const kl = klDivergenceBits(abProbs, baseProbs);
        if (kl > maxKl) {
          maxKl = kl;
          bestLayer = l;
          bestHead = h;
        }
        this.model.setHeadScale(l, h, 1);
      }
    }

    this.model.setHeadScale(bestLayer, bestHead, 0);
    this.activeLayer = bestLayer;
    this.activeHead = bestHead;
    this._autoPickBestKey();
    this.statusText = `Cirugía automática: L${bestLayer + 1}·H${bestHead + 1} silenciada (D_KL = ${maxKl.toFixed(3)} bits)`;
    this.renderAll();
    document.getElementById('panel-attention').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  async _runExpArithmetic() {
    this.presetId = 'cristal';
    this.el.presetSelect.value = 'cristal';
    this.el.corpusSelect.value = 'aritmetica';
    await this._loadCorpus('aritmetica', { tryPretrained: true });
    this.promptText = CORPORA.aritmetica.defaultPrompt;
    this.basePromptLen = this.promptText.length;
    this.el.promptInput.value = this.promptText;
    this._syncSelectionToEnd();

    // Enfocar la cabeza con pico de atención más agudo sobre el símbolo '=' final
    const ids = this._getContextIds();
    const trace = this.model.forward(ids);
    const t = trace.T - 1;
    let bestL = 0;
    let bestH = 0;
    let bestPeak = -1;
    for (let l = 0; l < this.model.config.nLayer; l++) {
      for (let h = 0; h < this.model.config.nHead; h++) {
        const off = h * trace.T * trace.T + t * trace.T;
        for (let s = 1; s < t; s++) {
          const w = trace.layers[l].attn[off + s];
          if (w > bestPeak) {
            bestPeak = w;
            bestL = l;
            bestH = h;
          }
        }
      }
    }
    this.activeLayer = bestL;
    this.activeHead = bestH;
    this._autoPickBestKey();
    this.statusText = `Aritmética cargada · L${bestL + 1}·H${bestH + 1} enfocada en el enlace previo a '='`;
    this.renderAll();
    document.getElementById('panel-attention').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  /* ------------------------------------------------------------------------
     Exportar e Importar Checkpoint JSON
     ------------------------------------------------------------------------ */
  _exportCheckpoint() {
    const payload = {
      version: 1,
      corpusId: this.corpusId,
      presetId: this.presetId,
      steps: this.stepCount,
      prompt: this.promptText,
      lines: this.dataset.lines,
      tokenizer: this.dataset.tokenizer.toJSON(),
      model: this.model.toJSON({ precision: 5 }),
      history: this.history,
    };
    const blob = new Blob([JSON.stringify(payload)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `micro-gpt-cristal-${this.corpusId}-paso-${this.stepCount}.json`;
    a.click();
    URL.revokeObjectURL(url);
    this.statusText = `Checkpoint exportado (${this.stepCount} pasos)`;
    this._renderTelemetry();
  }

  async _importCheckpoint(ev) {
    const file = ev.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const payload = JSON.parse(text);
      const lines = payload.lines || CORPORA[payload.corpusId]?.lines || this.dataset.lines;
      const prompt = payload.prompt ?? CORPORA[payload.corpusId]?.defaultPrompt ?? '';
      this.stopTraining();
      this.stopGeneration();
      this._applyCheckpointPayload(payload, lines, prompt);
      this.statusText = `Checkpoint importado: ${file.name} (paso ${this.stepCount})`;
      this.renderAll();
    } catch (err) {
      this.statusText = `Error al importar JSON: ${err.message}`;
      this._renderTelemetry();
    } finally {
      ev.target.value = '';
    }
  }

  /* ------------------------------------------------------------------------
     Renderizado sincronizado de todos los instrumentos
     ------------------------------------------------------------------------ */
  _renderTelemetry() {
    if (!this.model || !this.dataset) return;
    const V = this.model.config.vocabSize;
    const uniformBase = Math.log(Math.max(V, 2));
    const last = this.history[this.history.length - 1];
    const lastVal = [...this.history].reverse().find((h) => h.valLoss !== null && h.valLoss !== undefined);

    this.el.metricStep.textContent = String(this.stepCount);
    if (last) {
      const valStr = lastVal ? lastVal.valLoss.toFixed(2) : '—';
      this.el.metricLoss.textContent = `${last.trainLoss.toFixed(2)} / ${valStr}`;
      this.el.metricPpl.textContent = Math.exp(last.trainLoss).toFixed(2);
    }
    this.el.metricBaseline.textContent = `azar ln(${V}) = ${uniformBase.toFixed(2)}`;
    this.el.metricParams.textContent = this.model.parameterCount.toLocaleString('es-ES');
    this.el.metricVocab.textContent = `vocab = ${V} · T_max = ${this.model.config.blockSize}`;
    this.el.metricStatus.textContent = this.statusText;
  }

  _renderTokenRibbon(trace) {
    const tokenizer = this.dataset.tokenizer;
    this.el.tokenRibbon.innerHTML = '';

    trace.ids.forEach((id, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      const isSelected = idx === this.inspectedPos;
      const isSpecial = id === tokenizer.bosId || id === tokenizer.eosId;
      const isGenerated = idx > this.basePromptLen;

      btn.className = `token-chip${isSelected ? ' is-selected' : ''}${isSpecial ? ' is-special' : ''}${isGenerated ? ' is-generated' : ''}`;
      btn.setAttribute('role', 'option');
      btn.setAttribute('aria-selected', String(isSelected));
      btn.innerHTML = `
        <span class="token-chip-char">${escapeHtml(tokenizer.formatToken(id))}</span>
        <span class="token-chip-idx">${idx}</span>
      `;
      btn.addEventListener('click', () => {
        this.inspectedPos = idx;
        this._autoPickBestKey();
        this.renderAll();
      });
      this.el.tokenRibbon.appendChild(btn);
    });

    const curTok = tokenizer.formatToken(trace.ids[this.inspectedPos]);
    this.el.tokenPosReadout.textContent = `Posición t = ${this.inspectedPos} ("${curTok}") · ${trace.T} tokens en ventana`;
  }

  renderAll({ skipPcaEveryOther = false } = {}) {
    if (!this.model || !this.dataset) return;
    const ids = this._getContextIds();
    const trace = this.model.forward(ids);

    // Mantener índices dentro de rango si el prompt se acortó
    if (this.inspectedPos >= trace.T) this.inspectedPos = trace.T - 1;
    if (this.inspectedKeyPos > this.inspectedPos) this.inspectedKeyPos = this.inspectedPos;

    // Si hay cirugía activa, calcular también línea base intacta para contraste KL
    let baselineTrace = null;
    if (this.model.hasActiveSurgery()) {
      const unitScales = Array.from({ length: this.model.config.nLayer }, () =>
        Array.from({ length: this.model.config.nHead }, () => 1.0)
      );
      baselineTrace = this.model.forward(ids, { headScales: unitScales });
    }

    const viewState = {
      model: this.model,
      trace,
      baselineTrace,
      tokenizer: this.dataset.tokenizer,
      activeLayer: this.activeLayer,
      activeHead: this.activeHead,
      inspectedPos: this.inspectedPos,
      inspectedKeyPos: this.inspectedKeyPos,
      temperature: this.temperature,
      topK: this.topK,
    };

    this._renderTelemetry();
    this._renderTokenRibbon(trace);
    this.attentionView.render(viewState);
    this.logitLensView.render(viewState);
    this.internalsView.render(viewState);
    this.chartsView.renderLoss(this.history, this.model.config.vocabSize);
    if (!skipPcaEveryOther) {
      this.chartsView.renderPCA(this.model, this.dataset.tokenizer, trace.ids);
    }
  }
}

function escapeHtml(str) {
  return str
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

window.addEventListener('DOMContentLoaded', () => {
  window.__microGptApp = new MicroGPTApp();
});
