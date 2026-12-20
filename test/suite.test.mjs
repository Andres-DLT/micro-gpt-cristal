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
import { I18N } from '../src/i18n.js';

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
      'python3',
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
