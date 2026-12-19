/**
 * Entrena checkpoints ligeros para los 4 corpora incluidos (arquitectura 'cristal')
 * y los guarda en assets/checkpoints/<corpus>.json para que la interfaz web abra
 * con cabezas de atención ya especializadas y listas para explorar o seguir entrenando.
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { MicroGPT, ARCHITECTURE_PRESETS } from '../js/engine/transformer.js';
import { AdamW } from '../js/engine/optimizer.js';
import { CORPORA, CorpusDataset } from '../js/engine/corpora.js';
import { PRNG } from '../js/engine/rng.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.resolve(__dirname, '../assets/checkpoints');

const CONFIG_BY_CORPUS = {
  nombres: { steps: 320, batchSize: 12, lr: 0.011, seed: 42 },
  versos: { steps: 260, batchSize: 12, lr: 0.010, seed: 108 },
  aritmetica: { steps: 420, batchSize: 14, lr: 0.012, seed: 256 },
  codigo: { steps: 280, batchSize: 12, lr: 0.010, seed: 512 },
};

async function trainOne(corpusId) {
  const corpus = CORPORA[corpusId];
  const preset = ARCHITECTURE_PRESETS.cristal;
  const plan = CONFIG_BY_CORPUS[corpusId];

  const dataset = new CorpusDataset(corpus.lines, {
    blockSize: preset.blockSize,
    seed: 2026,
  });

  const model = new MicroGPT({
    vocabSize: dataset.tokenizer.vocabSize,
    blockSize: preset.blockSize,
    nLayer: preset.nLayer,
    nHead: preset.nHead,
    nEmbd: preset.nEmbd,
    ffnDim: preset.ffnDim,
    seed: plan.seed,
  });

  const optimizer = new AdamW(model.params, {
    lr: plan.lr,
    weightDecay: 0.01,
    maxGradNorm: 1.0,
  });

  const rng = new PRNG(plan.seed + 999);
  const history = [];

  const evalVal = () => model.evaluateLoss(dataset.val.slice(0, Math.min(12, dataset.val.length)));
  const initTrain = model.evaluateLoss(dataset.train.slice(0, Math.min(12, dataset.train.length)));
  const initVal = evalVal();
  history.push({
    step: 0,
    trainLoss: Number(initTrain.toFixed(4)),
    valLoss: Number(initVal.toFixed(4)),
  });

  const t0 = Date.now();
  for (let step = 1; step <= plan.steps; step++) {
    // Decaimiento coseno suave hasta 25% de lr inicial
    const progress = step / plan.steps;
    const lrNow = plan.lr * (0.25 + 0.75 * 0.5 * (1 + Math.cos(Math.PI * progress)));

    const batch = dataset.sampleBatch(plan.batchSize, rng, 'train');
    model.zeroGrad();
    let batchLoss = 0;
    for (const sample of batch) {
      const { loss } = model.forwardBackward(sample.input, sample.target, 1 / batch.length);
      batchLoss += loss;
    }
    batchLoss /= batch.length;
    optimizer.step(lrNow);

    if (step % 10 === 0 || step === plan.steps) {
      const valLoss = evalVal();
      history.push({
        step,
        trainLoss: Number(batchLoss.toFixed(4)),
        valLoss: Number(valLoss.toFixed(4)),
      });
    }
  }

  const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
  const last = history[history.length - 1];

  // Muestra rápida de generación para verificar calidad aprendida
  const genRng = new PRNG(plan.seed + 7);
  const ctx = dataset.tokenizer.encode(corpus.defaultPrompt, { addBos: true });
  for (let i = 0; i < 16; i++) {
    const { tokenId } = model.sampleNext(ctx, { temperature: 0.55, topK: 5, rng: genRng });
    if (tokenId === dataset.tokenizer.eosId) break;
    ctx.push(tokenId);
  }
  const sampleText = dataset.tokenizer.decode(ctx).replace(/\n/g, '\\n');

  const payload = {
    version: 1,
    corpusId,
    presetId: preset.id,
    steps: plan.steps,
    tokenizer: dataset.tokenizer.toJSON(),
    model: model.toJSON({ precision: 4 }),
    history,
  };

  await fs.mkdir(OUT_DIR, { recursive: true });
  const outPath = path.join(OUT_DIR, `${corpusId}.js`);
  const json = JSON.stringify(payload);
  await fs.writeFile(outPath, `export default ${json};\n`, 'utf8');

  console.log(
    `[${corpusId}] ${plan.steps} pasos en ${elapsed}s | params=${model.parameterCount} | ` +
      `loss ${initTrain.toFixed(2)} -> ${last.trainLoss.toFixed(2)} (val ${last.valLoss.toFixed(2)}) | ` +
      `${(json.length / 1024).toFixed(0)} KB | muestra: "${sampleText}"`
  );
}

for (const corpusId of Object.keys(CONFIG_BY_CORPUS)) {
  await trainOne(corpusId);
}
