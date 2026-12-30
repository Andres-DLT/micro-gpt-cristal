import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import { BPETokenizer } from '../src/bpe.js';
import { PRESET_CORPORA, TextDataset, PRNG } from '../src/corpora.js';
import {
  MicroGPT,
  AdamW,
  gelu,
  geluGrad,
  quantizeInt16Base64,
  dequantizeInt16Base64,
  softmax,
} from '../src/transformer.js';
import {
  computeLogitLens,
  scanSurgeryImpact,
  runCausalTracing,
  compareParallelGeneration,
  computeExactPCA2D,
} from '../src/interpretability.js';
import { I18N, createTranslator } from '../src/i18n.js';
import {
  PRESET_QUICK_PROMPTS,
  getSupportedChars,
  formatAllowedChars,
  normalizePromptForTokenizer,
} from '../src/prompt-utils.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

test('1. BPE: entrenamiento determinista, fusiones válidas y ida-y-vuelta encode/decode', () => {
  const sample = PRESET_CORPORA['codigo-js'].lines.slice(0, 40);
  const tokA = BPETokenizer.train(sample, { targetVocabSize: 72 });
  const tokB = BPETokenizer.train(sample, { targetVocabSize: 72 });

  assert.deepEqual(tokA.vocab, tokB.vocab);
  assert.deepEqual(tokA.merges, tokB.merges);
  assert.ok(tokA.merges.length > 10, 'BPE debería aprender múltiples fusiones');

  const text = 'const total = 10;\nreturn total;';
  const ids = tokA.encode(text, { addBos: true, addEos: true });
  assert.equal(ids[0], tokA.bosId);
  assert.equal(ids[ids.length - 1], tokA.eosId);
  assert.equal(tokA.decode(ids), text);

  // Round-trip JSON
  const restored = BPETokenizer.fromJSON(tokA.toJSON());
  assert.deepEqual(restored.encode(text, { addBos: true }), tokA.encode(text, { addBos: true }));
});

test('2. Gradcheck numérico vs analítico en TODOS los tensores (incluyendo cirugía granular)', () => {
  const eps = 1e-6;
  for (const x of [-2.3, -0.5, 0, 0.8, 2.7]) {
    const num = (gelu(x + eps) - gelu(x - eps)) / (2 * eps);
    assert.ok(Math.abs(num - geluGrad(x)) < 1e-7);
  }

  const model = new MicroGPT({
    vocabSize: 9,
    dModel: 8,
    nLayers: 2,
    nHeads: 2,
    dFF: 12,
    blockSize: 10,
    seed: 137,
  });

  // Activar cirugía no trivial en cabeza, bloque MLP y neurona individual
  model.surgery.headScales[0][1] = 0.5;
  model.surgery.layerMlpScale[1] = 1.4;
  model.surgery.mlpNeuronScales[0][3] = 0.0;
  model.surgery.mlpNeuronScales[1][2] = 1.8;

  const inputIds = [1, 3, 5, 7, 4];
  const targetIds = [3, 5, 7, 4, 2];

  model.zeroGrad();
  model.forwardBackward(inputIds, targetIds, 1.0);

  let checked = 0;
  for (const p of model.params) {
    const stride = Math.max(1, Math.floor(p.data.length / 4));
    for (let i = 0; i < p.data.length; i += stride) {
      const orig = p.data[i];
      p.data[i] = orig + eps;
      const lp = model.evaluateLoss([{ input: inputIds, target: targetIds }]);
      p.data[i] = orig - eps;
      const lm = model.evaluateLoss([{ input: inputIds, target: targetIds }]);
      p.data[i] = orig;

      const num = (lp - lm) / (2 * eps);
      const ana = p.grad[i];
      const rel = Math.abs(num - ana) / Math.max(1, Math.abs(num), Math.abs(ana));
      assert.ok(rel < 1e-6, `Gradcheck falló en ${p.name}[${i}]: ana=${ana}, num=${num}, rel=${rel}`);
      checked++;
    }
  }
  assert.ok(checked > 70);
});

test('3. AdamW: convergencia real y determinismo absoluto', () => {
  const run = () => {
    const ds = new TextDataset(PRESET_CORPORA['codigo-py'].lines.slice(0, 20), {
      blockSize: 24,
      targetVocabSize: 54,
      seed: 11,
    });
    const m = new MicroGPT({
      vocabSize: ds.tokenizer.vocabSize,
      dModel: 16,
      nLayers: 2,
      nHeads: 2,
      dFF: 32,
      blockSize: 24,
      seed: 99,
    });
    const opt = new AdamW(m.params, { lr: 0.015 });
    const rng = new PRNG(55);
    const l0 = m.evaluateLoss(ds.train.slice(0, 8));
    for (let s = 0; s < 30; s++) {
      const batch = ds.sampleBatch(6, rng, 'train');
      m.zeroGrad();
      for (const sample of batch) m.forwardBackward(sample.input, sample.target, 1 / batch.length);
      opt.step();
    }
    const l1 = m.evaluateLoss(ds.train.slice(0, 8));
    return { l0, l1 };
  };
  const a = run();
  const b = run();
  assert.equal(a.l1, b.l1);
  assert.ok(a.l1 < a.l0 * 0.65, `Se esperaba descenso fuerte de pérdida: ${a.l0} -> ${a.l1}`);
});

test('4. Cuantización Int16 + Base64 (little-endian) preserva pesos y logits con alta fidelidad', () => {
  const arr = new Float64Array([-1.75, -0.333, 0, 0.0042, 0.912, 2.48]);
  const enc = quantizeInt16Base64(arr);
  const dec = dequantizeInt16Base64(enc);
  for (let i = 0; i < arr.length; i++) {
    assert.ok(Math.abs(arr[i] - dec[i]) < 2e-4);
  }

  const m = new MicroGPT({ vocabSize: 16, dModel: 16, nLayers: 2, nHeads: 4, dFF: 32, blockSize: 16, seed: 7 });
  const seq = [1, 4, 8, 12, 5];
  const orig = m.forward(seq);
  const restored = MicroGPT.fromJSON(m.toJSON({ quantize: true }));
  const quant = restored.forward(seq);

  let maxDiff = 0;
  for (let i = 0; i < orig.logits.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(orig.logits[i] - quant.logits[i]));
  }
  assert.ok(maxDiff < 0.01, `Error de cuantización en logits demasiado alto: ${maxDiff}`);
});

test('5. Interpretabilidad: Logit Lens, escáner ΔKL, Rastreo Causal, Beam Tree, Generación Paralela y PCA exacta', () => {
  const m = new MicroGPT({ vocabSize: 14, dModel: 16, nLayers: 2, nHeads: 4, dFF: 32, blockSize: 16, seed: 21 });
  const clean = [1, 3, 5, 7, 9];
  const corrupt = [1, 4, 5, 7, 9];
  const trace = m.forward(clean);

  // Logit Lens + entropía
  const lens = computeLogitLens(m, trace, clean.length - 1, { topN: 4 });
  assert.equal(lens.length, 5);
  for (const st of lens) {
    assert.ok(Number.isFinite(st.entropy) && st.entropy >= 0);
    assert.ok(Math.abs(st.probs.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  }

  // Escáner ΔKL
  const scan = scanSurgeryImpact(m, clean, clean.length - 1);
  assert.equal(scan.heads.length, 8);
  assert.equal(scan.blocks.length, 4);
  assert.ok(scan.heads[0].kl >= scan.heads[scan.heads.length - 1].kl);

  // Rastreo Causal (Activation Patching)
  const ct = runCausalTracing(m, clean, corrupt, 6, 8);
  assert.equal(ct.matrix.length, 5);
  assert.equal(ct.headEffects.length, 8);
  for (const row of ct.matrix) {
    assert.equal(row.cells.length, 5);
    for (const c of row.cells) assert.ok(Number.isFinite(c.recovery));
  }

  // Árbol Beam Search 3 pasos
  const tree = m.beamSearchTree(clean, { widths: [3, 2, 2], eosId: 2 });
  assert.equal(tree.children.length, 3);
  assert.ok(tree.children[0].cumProb >= tree.children[1].cumProb);

  // Generación Paralela Original vs Cirugía
  m.surgery.headScales[0][0] = 0;
  const par = compareParallelGeneration(m, clean, { maxTokens: 6, seed: 42 });
  assert.ok(par.original.length >= 1 && par.edited.length >= 1);

  // PCA 2D exacta de Jacobi
  const pca = computeExactPCA2D(m.wte.data, m.config.vocabSize, m.config.dModel);
  assert.equal(pca.points.length, 14);
  assert.ok(pca.explained[0] >= pca.explained[1] && pca.explained[0] > 0);
});

test('6. Auditoría DOM e i18n: todos los IDs de src/app.js existen en index.html y todas las claves ES/EN están completas', async () => {
  const html = await fs.readFile(path.join(ROOT, 'index.html'), 'utf8');
  const appJs = await fs.readFile(path.join(ROOT, 'src/app.js'), 'utf8');

  const htmlIds = new Set(Array.from(html.matchAll(/\bid="([^"]+)"/g), (m) => m[1]));
  const referencedIds = Array.from(appJs.matchAll(/\bid\('([^']+)'\)/g), (m) => m[1]);
  assert.ok(referencedIds.length > 40, 'Debería encontrar >40 referencias de DOM en src/app.js');

  for (const refId of referencedIds) {
    assert.ok(htmlIds.has(refId), `ID "${refId}" referenciado en src/app.js no existe en index.html`);
  }

  // Paridad exacta de claves ES y EN
  const esKeys = Object.keys(I18N.es).sort();
  const enKeys = Object.keys(I18N.en).sort();
  assert.deepEqual(esKeys, enKeys, 'Las claves i18n en ES y EN deben coincidir exactamente');

  for (const [, helpId] of html.matchAll(/data-help="([^"]+)"/g)) {
    assert.ok(htmlIds.has(helpId), `Drawer de ayuda "${helpId}" faltante en index.html`);
  }

  const i18nKeys = Array.from(html.matchAll(/data-i18n="([^"]+)"/g), (m) => m[1]);
  assert.ok(i18nKeys.length > 30);
  for (const key of i18nKeys) {
    assert.ok(key in I18N.es, `Clave i18n faltante en ES: ${key}`);
    assert.ok(key in I18N.en, `Clave i18n faltante en EN: ${key}`);
  }
});

test('7. Paridad numérica 1:1 Python ↔ JS (maxLogitDiff < 1e-4) sobre los 3 presets en data/presets.json', async () => {
  const presetsPath = path.join(ROOT, 'data/presets.json');
  const bundle = JSON.parse(await fs.readFile(presetsPath, 'utf8'));

  for (const presetId of ['codigo-js', 'prosa-es', 'codigo-py']) {
    const preset = bundle.presets[presetId];
    assert.ok(preset, `Falta preset ${presetId} en data/presets.json`);

    const tok = BPETokenizer.fromJSON(preset.tokenizer);
    const model = MicroGPT.fromJSON(preset.model);
    const jsIds = tok.encode(preset.defaultPrompt, { addBos: true });
    const jsTrace = model.forward(jsIds);
    const V = model.config.vocabSize;
    const jsLastLogits = jsTrace.logits.subarray((jsTrace.T - 1) * V, jsTrace.T * V);

    const pyStdout = execFileSync(
      process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3'),
      [
        path.join(ROOT, 'python/micro_gpt.py'),
        '--presets',
        presetsPath,
        '--preset',
        presetId,
        '--dump-logits',
      ],
      { encoding: 'utf8' }
    );
    const pyData = JSON.parse(pyStdout);

    assert.deepEqual(pyData.ids, jsTrace.ids, `Tokenización BPE difiere entre Python y JS en ${presetId}`);
    assert.equal(pyData.last_logits.length, jsLastLogits.length);

    let maxLogitDiff = 0;
    for (let v = 0; v < V; v++) {
      maxLogitDiff = Math.max(maxLogitDiff, Math.abs(pyData.last_logits[v] - jsLastLogits[v]));
    }
    assert.ok(
      maxLogitDiff < 1e-4,
      `Paridad Python ↔ JS falló en ${presetId}: maxLogitDiff=${maxLogitDiff}`
    );

    // Comprobar además que el par de Rastreo Causal separa claramente clean vs corrupt
    const cp = preset.causalPair;
    const cleanIds = tok.encode(cp.cleanPrompt, { addBos: true });
    const corruptIds = tok.encode(cp.corruptPrompt, { addBos: true });
    const ct = runCausalTracing(model, cleanIds, corruptIds, cp.targetId, cp.foilId);
    assert.ok(
      ct.cleanDiff > ct.corruptDiff + 2.0,
      `Separación causal insuficiente en ${presetId}: clean=${ct.cleanDiff.toFixed(2)}, corrupt=${ct.corruptDiff.toFixed(2)}`
    );

    // Predicción top-1 coincide con target esperado
    const probs = softmax(jsLastLogits, 1, 0);
    let topId = 0;
    for (let v = 1; v < V; v++) if (probs[v] > probs[topId]) topId = v;
    assert.equal(
      topId,
      cp.targetId,
      `${presetId}: se esperaba top-1 "${tok.formatToken(cp.targetId)}" y salió "${tok.formatToken(topId)}"`
    );
  }
});

test('8. Paridad i18n 100% ES/EN: claves, placeholders, data-i18n-aria y cero texto español residual en JS/HTML', async () => {
  const html = await fs.readFile(path.join(ROOT, 'index.html'), 'utf8');
  const appJs = await fs.readFile(path.join(ROOT, 'src/app.js'), 'utf8');
  const visualsJs = await fs.readFile(path.join(ROOT, 'src/visuals.js'), 'utf8');

  // 1) Mismas claves, valores no vacíos y mismos {placeholders} entre ES y EN
  const esKeys = Object.keys(I18N.es).sort();
  const enKeys = Object.keys(I18N.en).sort();
  assert.deepEqual(esKeys, enKeys);

  const extractPlaceholders = (s) => Array.from(s.matchAll(/\{([a-zA-Z0-9_]+)\}/g), (m) => m[1]).sort();
  for (const key of esKeys) {
    assert.ok(typeof I18N.es[key] === 'string' && I18N.es[key].trim().length > 0, `ES vacío en ${key}`);
    assert.ok(typeof I18N.en[key] === 'string' && I18N.en[key].trim().length > 0, `EN vacío en ${key}`);
    assert.deepEqual(
      extractPlaceholders(I18N.es[key]),
      extractPlaceholders(I18N.en[key]),
      `Placeholders difieren en clave i18n "${key}"`
    );
  }

  // 2) Interpolación del traductor en EN
  const trEn = createTranslator('en');
  assert.equal(trEn.t('statusHeadMuted', { l: 2, h: 3, kl: '1.40' }), 'Muted head L2·H3 (ΔKL 1.40b)');
  assert.equal(trEn.t('stageLayerAttn', { l: 1 }), 'Layer 1 · Attention');
  assert.equal(trEn.t('noActiveSurgery'), 'No active surgery');

  // 3) Todos los data-i18n y data-i18n-aria en index.html existen en ES y EN
  for (const [, key] of html.matchAll(/data-i18n(?:-aria)?="([^"]+)"/g)) {
    assert.ok(key in I18N.es, `Clave faltante en ES: ${key}`);
    assert.ok(key in I18N.en, `Clave faltante en EN: ${key}`);
  }

  // 4) Todas las llamadas literales this.i18n.t('...') y _setStatus('...') en src/app.js existen en ES y EN
  for (const [, key] of appJs.matchAll(/this\.i18n\.t\(\s*'([^']+)'/g)) {
    assert.ok(key in I18N.es, `Clave t('${key}') faltante en ES`);
    assert.ok(key in I18N.en, `Clave t('${key}') faltante en EN`);
  }
  for (const [, key] of appJs.matchAll(/this\._setStatus\(\s*'([^']+)'/g)) {
    assert.ok(key in I18N.es, `Clave _setStatus('${key}') faltante en ES`);
    assert.ok(key in I18N.en, `Clave _setStatus('${key}') faltante en EN`);
  }

  // 5) Regresión: cero cadenas españolas hardcodeadas en el código de renderizado dinámico
  const forbiddenInApp = [
    'Sin cirugía activa',
    'Cirugía activa:',
    'Capa ${',
    'Neurona #',
    'similitud coseno en',
    'Silencia una cabeza',
    'Primera divergencia',
    'recuperación ',
    'Pausado · paso',
    'Ráfaga +',
    'secuencias · V=',
    'Clic para silenciar',
  ];
  for (const phrase of forbiddenInApp) {
    assert.ok(!appJs.includes(phrase), `Cadena española hardcodeada detectada en src/app.js: "${phrase}"`);
  }
  assert.ok(!visualsJs.includes('`Rama:'), 'src/visuals.js no debe hardcodear "Rama:" sin idioma');

  // 6) Subetiquetas estáticas críticas de X-Ray, Causal, Logit Lens, PCA y Train deben llevar data-i18n en index.html
  const mustBeTranslatedInHtml = [
    'xrayLayersHeads',
    'noActiveSurgery',
    'causalMatrixSub',
    'heatmapUpperMask',
    'scannerDesc',
    'causalHoverDefault',
    'causalHeadsSub',
    'residualNormTitle',
    'pcaNeighborsTitle',
    'crystSub',
    'customCorpusHint',
    'beamHoverDefault',
    'pfHome',
  ];
  for (const k of mustBeTranslatedInHtml) {
    assert.ok(html.includes(`data-i18n="${k}"`), `Falta data-i18n="${k}" en index.html`);
  }
});

test('9. Prompt personalizado ("Prueba tu propio texto"): normalización y validación de vocabulario en los 3 presets', async () => {
  const bundle = JSON.parse(await fs.readFile(path.join(ROOT, 'data/presets.json'), 'utf8'));

  for (const presetId of ['codigo-js', 'prosa-es', 'codigo-py']) {
    const preset = bundle.presets[presetId];
    const tok = BPETokenizer.fromJSON(preset.tokenizer);
    const model = MicroGPT.fromJSON(preset.model);

    // 1) Prompt por defecto y ejemplos rápidos pasan sin caracteres no soportados ni cambios
    const defRes = normalizePromptForTokenizer(preset.defaultPrompt, tok);
    assert.equal(defRes.normalized, preset.defaultPrompt);
    assert.equal(defRes.hasUnsupported, false);
    assert.equal(defRes.hasNormalizations, false);
    assert.deepEqual(
      tok.encode(defRes.normalized, { addBos: true }),
      tok.encode(preset.defaultPrompt, { addBos: true })
    );

    const quickList = PRESET_QUICK_PROMPTS[presetId];
    assert.ok(Array.isArray(quickList) && quickList.length >= 3, `Faltan ejemplos rápidos para ${presetId}`);
    for (const ex of quickList) {
      const r = normalizePromptForTokenizer(ex.text, tok);
      assert.equal(r.hasUnsupported, false, `Ejemplo rápido de ${presetId} tiene chars fuera de vocab: ${r.unsupportedChars}`);
    }

    assert.ok(getSupportedChars(tok).length >= 25);
    assert.ok(formatAllowedChars(tok).length > 10);

    // 2) Mayúsculas y tildes se normalizan suavemente; emojis/símbolos desconocidos se reportan sin fallar
    const mixed = preset.defaultPrompt.toUpperCase() + ' ¡🚀!';
    const mixedRes = normalizePromptForTokenizer(mixed, tok);
    assert.equal(mixedRes.hasNormalizations, true, `Debería normalizar mayúsculas en ${presetId}`);
    assert.equal(mixedRes.hasUnsupported, true, `Debería señalar caracteres no soportados en ${presetId}`);
    assert.ok(mixedRes.unsupportedChars.includes('🚀'));

    const ids = tok.encode(mixedRes.normalized, { addBos: true });
    const trace = model.forward(ids);
    const V = model.config.vocabSize;
    const lastLogits = trace.logits.subarray((trace.T - 1) * V, trace.T * V);
    const probs = softmax(lastLogits, 0.65, 8);
    const sumP = probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sumP - 1) < 1e-9, `Probabilidades válidas tras normalización en ${presetId}`);

    // 3) Entrada 100% fuera de vocabulario nunca rompe el pase directo (<BOS> seguro)
    const emptyRes = normalizePromptForTokenizer('🚀🔥!!!', tok);
    assert.equal(emptyRes.normalized, '');
    assert.equal(emptyRes.hasUnsupported, true);
    const safeIds = tok.encode(emptyRes.normalized, { addBos: true });
    assert.deepEqual(safeIds, [tok.bosId]);
    const safeTrace = model.forward(safeIds);
    assert.equal(safeTrace.T, 1);
  }
});

test('10. Auditoría DOM/CSS: responsividad (<=768px y <=480px), accesibilidad, OG/Twitter + og.png 1200x630, portafolio, quiz, tour y URL compartible', async () => {
  const html = await fs.readFile(path.join(ROOT, 'index.html'), 'utf8');
  const css = await fs.readFile(path.join(ROOT, 'css/styles.css'), 'utf8');
  const appJs = await fs.readFile(path.join(ROOT, 'src/app.js'), 'utf8');

  // 1) Open Graph y Twitter meta tags + PNG real 1200x630
  const ogUrl = 'https://andres-dlt.github.io/micro-gpt-cristal/assets/og.png';
  assert.ok(html.includes(`property="og:image" content="${ogUrl}"`), 'Falta og:image apuntando a assets/og.png');
  assert.ok(html.includes(`name="twitter:image" content="${ogUrl}"`), 'Falta twitter:image apuntando a assets/og.png');
  assert.ok(html.includes('name="twitter:card" content="summary_large_image"'), 'Falta twitter:card');
  assert.ok(html.includes('property="og:url" content="https://andres-dlt.github.io/micro-gpt-cristal/"'));

  const pngBuf = await fs.readFile(path.join(ROOT, 'assets/og.png'));
  assert.equal(pngBuf.subarray(0, 8).toString('hex'), '89504e470d0a1a0a', 'assets/og.png debe ser un PNG válido');
  const pngW = pngBuf.readUInt32BE(16);
  const pngH = pngBuf.readUInt32BE(20);
  assert.equal(pngW, 1200, `og.png ancho esperado 1200, actual ${pngW}`);
  assert.equal(pngH, 630, `og.png alto esperado 630, actual ${pngH}`);

  // 2) Enlace al inicio del portafolio + los 6 demos en .portfolio-strip
  const stripMatch = html.match(/<nav class="portfolio-strip"[\s\S]*?<\/nav>/);
  assert.ok(stripMatch, 'Falta .portfolio-strip en footer');
  const stripHtml = stripMatch[0];
  assert.ok(stripHtml.includes('href="https://andres-dlt.github.io/"'), 'Falta enlace al inicio del portafolio');
  assert.ok(stripHtml.includes('data-i18n="pfHome"'), 'El enlace del portafolio debe estar traducido ES/EN');
  const demoUrls = [
    'https://andres-dlt.github.io/micro-gpt-cristal/',
    'https://andres-dlt.github.io/repo-metropolis/',
    'https://andres-dlt.github.io/radiance-sand/',
    'https://andres-dlt.github.io/vector-atlas-3d/',
    'https://andres-dlt.github.io/raft-chaos-lab/',
    'https://andres-dlt.github.io/criaturas-evolutivas/',
  ];
  for (const u of demoUrls) {
    assert.ok(stripHtml.includes(`href="${u}"`), `Falta enlace de demo ${u} en .portfolio-strip`);
  }

  // 3) Tour de bienvenida de 3 pasos (localStorage micro_gpt_tour_v1 + Escape)
  assert.ok(html.includes('id="tour-overlay"'), 'Falta #tour-overlay');
  assert.ok(html.includes('role="dialog"') && html.includes('aria-modal="true"'), 'El tour debe ser un diálogo accesible');
  assert.ok(appJs.includes("'micro_gpt_tour_v1'"), 'Falta clave localStorage micro_gpt_tour_v1');
  assert.ok(appJs.includes("ev.key === 'Escape'"), 'El tour debe cerrarse con Escape');

  // 4) Cuestionario relámpago de 3 preguntas
  assert.ok(html.includes('id="quiz-section"'), 'Falta #quiz-section');
  assert.ok(html.includes('id="btn-quiz-reset"'), 'Falta botón de reinicio del cuestionario');
  assert.ok(I18N.es.quizQ1 && I18N.es.quizQ2 && I18N.es.quizQ3);
  assert.ok(I18N.en.quizQ1 && I18N.en.quizQ2 && I18N.en.quizQ3);

  // 5) URL compartible (visible en Guiado y Lab + history.replaceState)
  const shareBtnMatch = html.match(/<button[^>]*id="btn-share"[^>]*>/);
  assert.ok(shareBtnMatch, 'Falta #btn-share');
  assert.ok(!shareBtnMatch[0].includes('lab-only'), '#btn-share debe ser visible en modo Guiado y Laboratorio');
  assert.ok(appJs.includes('window.history.replaceState'), 'Debe sincronizar estado vía history.replaceState');
  for (const param of ["'view'", "'lang'", "'lesson'", "'tab'", "'prompt'"]) {
    assert.ok(appJs.includes(`params.set(${param}`), `URL compartible debe incluir parámetro ${param}`);
  }

  // 6) CSS accesible y responsivo (<= 768px, <= 480px, :focus-visible, prefers-reduced-motion)
  assert.ok(css.includes(':focus-visible'), 'CSS debe incluir anillos :focus-visible');
  assert.ok(css.includes('@media (prefers-reduced-motion: reduce)'), 'CSS debe respetar prefers-reduced-motion');
  assert.ok(css.includes('@media (max-width: 768px)'), 'CSS debe incluir breakpoint <= 768px');
  assert.ok(css.includes('@media (max-width: 480px)'), 'CSS debe incluir breakpoint <= 480px');
  assert.ok(css.includes('overflow-x: clip'), 'CSS debe prevenir desbordamiento horizontal');

  // Verificar que el override móvil de body[data-view="guided"] .telemetry-strip está DESPUÉS de la regla desktop
  const guidedDeskIdx = css.indexOf("body[data-view='guided'] .telemetry-strip { grid-template-columns: repeat(4");
  const mobile768Idx = css.indexOf('@media (max-width: 768px)');
  assert.ok(guidedDeskIdx > 0 && mobile768Idx > guidedDeskIdx, 'Los breakpoints móviles deben ir después de la regla guided desktop');
});

