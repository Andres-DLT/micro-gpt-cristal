import test from 'node:test';
import assert from 'node:assert/strict';

import { MicroGPT } from '../js/engine/transformer.js';
import { AdamW } from '../js/engine/optimizer.js';
import { CORPORA, CorpusDataset } from '../js/engine/corpora.js';
import { PRNG } from '../js/engine/rng.js';

test('el entrenamiento con AdamW reduce significativamente la pérdida y es 100 % determinista', () => {
  const runTraining = () => {
    const dataset = new CorpusDataset(CORPORA.nombres.lines.slice(0, 40), {
      blockSize: 16,
      seed: 99,
    });
    const model = new MicroGPT({
      vocabSize: dataset.tokenizer.vocabSize,
      blockSize: 16,
      nLayer: 1,
      nHead: 2,
      nEmbd: 16,
      ffnDim: 32,
      seed: 123,
    });
    const opt = new AdamW(model.params, { lr: 0.015 });
    const rng = new PRNG(777);

    const initialLoss = model.evaluateLoss(dataset.train.slice(0, 12));
    for (let step = 0; step < 35; step++) {
      const batch = dataset.sampleBatch(6, rng, 'train');
      model.zeroGrad();
      for (const sample of batch) {
        model.forwardBackward(sample.input, sample.target, 1 / batch.length);
      }
      opt.step();
    }
    const finalLoss = model.evaluateLoss(dataset.train.slice(0, 12));
    return { initialLoss, finalLoss, vocabSize: dataset.tokenizer.vocabSize };
  };

  const r1 = runTraining();
  const r2 = runTraining();

  assert.equal(r1.finalLoss, r2.finalLoss, 'El entrenamiento debe ser reproducible con misma semilla');
  assert.ok(
    r1.finalLoss < r1.initialLoss * 0.72,
    `La pérdida debería bajar notablemente: inicial=${r1.initialLoss.toFixed(3)}, final=${r1.finalLoss.toFixed(3)}`
  );
  assert.ok(r1.finalLoss < Math.log(r1.vocabSize));
});

test('todos los corpora incluidos se cargan limpiamente con splits train y val válidos', () => {
  for (const [id, corpus] of Object.entries(CORPORA)) {
    const ds = new CorpusDataset(corpus.lines, { blockSize: 24 });
    assert.ok(ds.tokenizer.vocabSize >= 8, `Vocabulario muy pequeño en ${id}`);
    assert.ok(ds.train.length >= 10, `Muy pocos ejemplos train en ${id}`);
    assert.ok(ds.val.length >= 2, `Muy pocos ejemplos val en ${id}`);

    const promptIds = ds.tokenizer.encode(corpus.defaultPrompt, { addBos: true });
    assert.ok(promptIds.length >= 2, `Prompt por defecto inválido en ${id}`);
  }
});
