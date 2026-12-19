import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { MicroGPT } from '../js/engine/transformer.js';
import { CharTokenizer } from '../js/engine/tokenizer.js';
import { CORPORA } from '../js/engine/corpora.js';
import { computePCA2D } from '../js/engine/math.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CHECKPOINT_DIR = path.resolve(__dirname, '../assets/checkpoints');

test('todos los checkpoints pre-entrenados se restauran y generan predicciones válidas', async () => {
  for (const [corpusId, corpus] of Object.entries(CORPORA)) {
    const filePath = path.join(CHECKPOINT_DIR, `${corpusId}.js`);
    const mod = await import(pathToFileURL(filePath).href);
    const payload = mod.default;

    assert.equal(payload.corpusId, corpusId);
    assert.ok(payload.steps >= 100);
    assert.ok(Array.isArray(payload.history) && payload.history.length >= 5);

    const tokenizer = CharTokenizer.fromJSON(payload.tokenizer);
    const model = MicroGPT.fromJSON(payload.model);
    assert.equal(model.config.vocabSize, tokenizer.vocabSize);

    const ids = tokenizer.encode(corpus.defaultPrompt, { addBos: true });
    const trace = model.forward(ids);
    assert.equal(trace.T, ids.length);

    // Logit Lens válido en la última posición
    const lens = model.computeLogitLens(trace, trace.T - 1, { temperature: 0.7, topK: 8, topN: 3 });
    assert.equal(lens.length, 1 + model.config.nLayer * 2);
    assert.ok(Number.isFinite(lens[lens.length - 1].top[0].prob));

    // PCA 2D finito sobre W_te
    const pca = computePCA2D(model.wte.data, model.config.vocabSize, model.config.nEmbd);
    assert.equal(pca.points.length, model.config.vocabSize);

    // La pérdida final debe ser mucho menor que el azar uniforme ln(V)
    const lastLoss = payload.history[payload.history.length - 1].trainLoss;
    assert.ok(
      lastLoss < Math.log(tokenizer.vocabSize) * 0.65,
      `${corpusId}: pérdida final ${lastLoss} demasiado alta frente a ln(V)=${Math.log(tokenizer.vocabSize).toFixed(2)}`
    );
  }
});
