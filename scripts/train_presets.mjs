/**
 * Entrena en paralelo los 3 checkpoints reales de Micro-GPT · Caja de Cristal
 * usando node:worker_threads (`dModel=40, nLayers=3, nHeads=4, dFF=120, blockSize=48`),
 * los cuantiza a Int16 + Base64 (little-endian) y escribe data/presets.json.
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

import { MicroGPT, AdamW, DEFAULT_CONFIG, softmax } from '../src/transformer.js';
import { PRESET_CORPORA, TextDataset, PRNG } from '../src/corpora.js';
import { runCausalTracing } from '../src/interpretability.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const OUT_FILE = path.resolve(__dirname, '../data/presets.json');

const PLANS = {
  'codigo-js': { steps: 460, batchSize: 12, lr: 0.011, seed: 101 },
  'prosa-es': { steps: 320, batchSize: 10, lr: 0.010, seed: 202 },
  'codigo-py': { steps: 360, batchSize: 12, lr: 0.011, seed: 303 },
};

if (!isMainThread) {
  const { presetId, plan } = workerData;
  const corpus = PRESET_CORPORA[presetId];
  const dataset = new TextDataset(corpus.lines, {
    blockSize: DEFAULT_CONFIG.blockSize,
    targetVocabSize: corpus.targetVocabSize,
    seed: 2026,
  });

  const model = new MicroGPT({
    vocabSize: dataset.tokenizer.vocabSize,
    ...DEFAULT_CONFIG,
    seed: plan.seed,
  });

  const opt = new AdamW(model.params, {
    lr: plan.lr,
    weightDecay: 0.01,
    maxGradNorm: 1.0,
  });
  const rng = new PRNG(plan.seed + 777);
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
    const progress = step / plan.steps;
    const lrNow = plan.lr * (0.2 + 0.8 * 0.5 * (1 + Math.cos(Math.PI * progress)));

    const batch = dataset.sampleBatch(plan.batchSize, rng, 'train');
    model.zeroGrad();
    let batchLoss = 0;
    for (const sample of batch) {
      const { loss } = model.forwardBackward(sample.input, sample.target, 1 / batch.length);
      batchLoss += loss;
    }
    batchLoss /= batch.length;
    opt.step(lrNow);

    if (step % 10 === 0 || step === plan.steps) {
      history.push({
        step,
        trainLoss: Number(batchLoss.toFixed(4)),
        valLoss: Number(evalVal().toFixed(4)),
      });
    }
  }
  const elapsedSec = ((Date.now() - t0) / 1000).toFixed(2);

  // Cuantizar a Int16+Base64 y verificar calidad real del modelo restaurado
  const serialized = model.toJSON({ quantize: true });
  const restored = MicroGPT.fromJSON(serialized);
  const tok = dataset.tokenizer;

  // Muestra greedy en el prompt principal
  const ctx = tok.encode(corpus.defaultPrompt, { addBos: true });
  const trace = restored.forward(ctx);
  const V = restored.config.vocabSize;
  const probs = softmax(trace.logits.subarray((trace.T - 1) * V, trace.T * V), 1.0, 0);
  let topId = 0;
  for (let v = 1; v < V; v++) if (probs[v] > probs[topId]) topId = v;

  // Verificación rápida del par de Rastreo Causal
  const cp = corpus.causalPair;
  const cleanIds = tok.encode(cp.cleanPrompt, { addBos: true });
  const corruptIds = tok.encode(cp.corruptPrompt, { addBos: true });
  const targetId = tok.encode(cp.targetToken)[0] ?? topId;
  const foilId = tok.encode(cp.foilToken)[0] ?? 0;
  const ct = runCausalTracing(restored, cleanIds, corruptIds, targetId, foilId);

  const last = history[history.length - 1];
  parentPort.postMessage({
    presetId,
    summary:
      `[${presetId}] ${plan.steps} pasos en ${elapsedSec}s | params=${model.parameterCount} | V=${V} | ` +
      `loss ${initTrain.toFixed(2)} -> ${last.trainLoss.toFixed(2)} (val ${last.valLoss.toFixed(2)}) | ` +
      `top="${tok.formatToken(topId)}" (${(probs[topId] * 100).toFixed(1)}%) | ` +
      `causal Δ: clean=${ct.cleanDiff.toFixed(2)} vs corrupt=${ct.corruptDiff.toFixed(2)}`,
    payload: {
      id: presetId,
      nameEs: corpus.nameEs,
      nameEn: corpus.nameEn,
      descEs: corpus.descEs,
      descEn: corpus.descEn,
      defaultPrompt: corpus.defaultPrompt,
      causalPair: {
        ...corpus.causalPair,
        targetId,
        foilId,
      },
      steps: plan.steps,
      tokenizer: tok.toJSON(),
      model: serialized,
      history,
    },
  });
} else {
  const tStart = Date.now();
  const ids = Object.keys(PLANS);
  console.log(`Entrenando ${ids.length} presets en paralelo con worker_threads...`);

  const results = await Promise.all(
    ids.map(
      (presetId) =>
        new Promise((resolve, reject) => {
          const w = new Worker(__filename, {
            workerData: { presetId, plan: PLANS[presetId] },
          });
          w.on('message', resolve);
          w.on('error', reject);
          w.on('exit', (code) => {
            if (code !== 0) reject(new Error(`Worker ${presetId} salió con código ${code}`));
          });
        })
    )
  );

  const presets = {};
  for (const res of results) {
    console.log(res.summary);
    presets[res.presetId] = res.payload;
  }

  const bundle = {
    version: 2,
    generatedAt: new Date().toISOString(),
    architecture: DEFAULT_CONFIG,
    presets,
  };

  await fs.mkdir(path.dirname(OUT_FILE), { recursive: true });
  const json = JSON.stringify(bundle);
  await fs.writeFile(OUT_FILE, json, 'utf8');
  console.log(
    `Escrito ${OUT_FILE} (${(json.length / 1024).toFixed(0)} KB) en ${((Date.now() - tStart) / 1000).toFixed(2)}s`
  );
}
