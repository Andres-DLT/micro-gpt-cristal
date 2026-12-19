import test from 'node:test';
import assert from 'node:assert/strict';

import { MicroGPT } from '../js/engine/transformer.js';

test('gradcheck exacto por diferencias finitas en TODOS los tensores del MicroGPT', () => {
  const model = new MicroGPT({
    vocabSize: 7,
    blockSize: 8,
    nLayer: 2,
    nHead: 2,
    nEmbd: 8,
    ffnDim: 12,
    seed: 101,
  });

  // Incluir también cirugía de cabezas no trivial para comprobar que el gradiente la respeta
  model.setHeadScale(0, 1, 0.5);
  model.setHeadScale(1, 0, 1.5);

  const inputIds = [0, 3, 5, 2, 6];
  const targetIds = [3, 5, 2, 6, 1];

  model.zeroGrad();
  model.forwardBackward(inputIds, targetIds, 1.0);

  const eps = 1e-6;
  let checkedCount = 0;

  for (const param of model.params) {
    // Muestrear hasta 5 entradas representativas de cada tensor
    const stride = Math.max(1, Math.floor(param.data.length / 5));
    for (let i = 0; i < param.data.length; i += stride) {
      const orig = param.data[i];

      param.data[i] = orig + eps;
      const lossPlus = model.evaluateLoss([{ input: inputIds, target: targetIds }]);

      param.data[i] = orig - eps;
      const lossMinus = model.evaluateLoss([{ input: inputIds, target: targetIds }]);

      param.data[i] = orig;

      const numeric = (lossPlus - lossMinus) / (2 * eps);
      const analytic = param.grad[i];
      const denom = Math.max(1, Math.abs(numeric), Math.abs(analytic));
      const relErr = Math.abs(numeric - analytic) / denom;

      assert.ok(
        relErr < 1e-6,
        `Gradiente divergente en ${param.name}[${i}]: ana=${analytic}, num=${numeric}, relErr=${relErr}`
      );
      checkedCount++;
    }
  }

  assert.ok(checkedCount > 80, `Se esperaban >80 comprobaciones, se hicieron ${checkedCount}`);
});

test('invarianza causal estricta y filas estocásticas triangulares en atención', () => {
  const model = new MicroGPT({
    vocabSize: 10,
    blockSize: 12,
    nLayer: 2,
    nHead: 4,
    nEmbd: 16,
    ffnDim: 32,
    seed: 7,
  });

  const seqA = [0, 2, 4, 6, 8, 3];
  const seqB = [0, 2, 4, 6, 9, 5]; // Cambian solo posiciones 4 y 5

  const traceA = model.forward(seqA);
  const traceB = model.forward(seqB);

  const T = seqA.length;
  const V = model.config.vocabSize;

  // Posiciones 0..3 deben tener logits idénticos bit a bit (máscara causal)
  for (let t = 0; t <= 3; t++) {
    for (let v = 0; v < V; v++) {
      assert.equal(
        traceA.logits[t * V + v],
        traceB.logits[t * V + v],
        `Fuga de información futura en t=${t}, v=${v}`
      );
    }
  }

  // Verificar que cada fila de atención sume 1 y sea exactamente 0 en el triángulo superior
  for (const layerTrace of traceA.layers) {
    for (let h = 0; h < model.config.nHead; h++) {
      const matOff = h * T * T;
      for (let t = 0; t < T; t++) {
        let rowSum = 0;
        for (let s = 0; s < T; s++) {
          const w = layerTrace.attn[matOff + t * T + s];
          if (s > t) {
            assert.equal(w, 0, `Atención no nula hacia el futuro h=${h}, t=${t}, s=${s}`);
          } else {
            assert.ok(w >= 0 && w <= 1);
            rowSum += w;
          }
        }
        assert.ok(Math.abs(rowSum - 1) < 1e-12, `Fila de atención no suma 1: ${rowSum}`);
      }
    }
  }
});

test('cirugía de cabezas (ablación) modifica las salidas y respeta la conexión residual', () => {
  const model = new MicroGPT({
    vocabSize: 10,
    blockSize: 12,
    nLayer: 2,
    nHead: 2,
    nEmbd: 16,
    ffnDim: 32,
    seed: 19,
  });

  const seq = [0, 4, 2, 7, 5];
  const baseline = model.forward(seq);

  // Silenciar todas las cabezas de la capa 0
  model.setHeadScale(0, 0, 0);
  model.setHeadScale(0, 1, 0);
  const ablated = model.forward(seq);

  // ctx de capa 0 debe ser exactamente 0
  for (let i = 0; i < ablated.layers[0].ctx.length; i++) {
    assert.equal(ablated.layers[0].ctx[i], 0);
  }
  // Con bo inicializado en 0, postAttn == xIn (conexión residual intacta)
  for (let i = 0; i < ablated.layers[0].postAttn.length; i++) {
    assert.ok(Math.abs(ablated.layers[0].postAttn[i] - ablated.layers[0].xIn[i]) < 1e-12);
  }

  // Los logits finales deben diferir claramente de la línea base
  let maxDiff = 0;
  for (let i = 0; i < baseline.logits.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(baseline.logits[i] - ablated.logits[i]));
  }
  assert.ok(maxDiff > 1e-4, `La ablación debería alterar los logits (maxDiff=${maxDiff})`);
});

test('Logit Lens devuelve probabilidades válidas por etapa y la etapa final coincide con el modelo', () => {
  const model = new MicroGPT({
    vocabSize: 12,
    blockSize: 10,
    nLayer: 2,
    nHead: 2,
    nEmbd: 16,
    ffnDim: 32,
    seed: 55,
  });

  const seq = [0, 3, 5, 7];
  const trace = model.forward(seq);
  const pos = 3;
  const lens = model.computeLogitLens(trace, pos, { temperature: 1, topN: 4 });

  // Embedding + 2 etapas por capa (Attn, MLP) = 5 etapas
  assert.equal(lens.length, 5);
  for (const stage of lens) {
    const sum = stage.probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1) < 1e-12);
    assert.equal(stage.top.length, 4);
    assert.ok(stage.residualNorm > 0);
  }

  // La última etapa (Capa 2 · MLP) proyectada por LN_f + W_lm debe coincidir con probs finales
  const finalStage = lens[lens.length - 1];
  const V = model.config.vocabSize;
  for (let v = 0; v < V; v++) {
    assert.ok(Math.abs(finalStage.probs[v] - trace.probs[pos * V + v]) < 1e-12);
  }
});

test('serialización toJSON / fromJSON preserva logits exactamente', () => {
  const model = new MicroGPT({
    vocabSize: 9,
    blockSize: 8,
    nLayer: 1,
    nHead: 2,
    nEmbd: 8,
    ffnDim: 16,
    seed: 321,
  });

  const seq = [0, 1, 2, 4, 7];
  const before = model.forward(seq);

  const restored = MicroGPT.fromJSON(model.toJSON({ precision: null }));
  const after = restored.forward(seq);

  for (let i = 0; i < before.logits.length; i++) {
    assert.equal(before.logits[i], after.logits[i]);
  }
});
