import test from 'node:test';
import assert from 'node:assert/strict';

import {
  gelu,
  geluGrad,
  softmax,
  layerNormForward,
  layerNormBackward,
  computePCA2D,
  entropyBits,
  klDivergenceBits,
} from '../js/engine/math.js';

test('geluGrad coincide con diferencias finitas centrales en un rango amplio', () => {
  const eps = 1e-6;
  for (const x of [-4, -1.5, -0.3, 0, 0.25, 1.1, 3.2]) {
    const num = (gelu(x + eps) - gelu(x - eps)) / (2 * eps);
    const ana = geluGrad(x);
    assert.ok(
      Math.abs(num - ana) < 1e-7,
      `GELU grad en x=${x}: analítico=${ana}, numérico=${num}`
    );
  }
});

test('softmax normaliza a 1, respeta temperatura y filtrado top-K', () => {
  const logits = [2.0, 1.0, 0.1, -1.5, 4.0];
  const p1 = softmax(logits, 1.0, 0);
  const sum = p1.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-12);
  assert.ok(p1[4] > p1[0] && p1[0] > p1[1]);

  // Temperatura baja concentra la probabilidad en el máximo
  const pCold = softmax(logits, 0.2, 0);
  assert.ok(pCold[4] > p1[4]);

  // Top-K=2 deja exactamente 2 tokens con probabilidad > 0
  const pTop2 = softmax(logits, 1.0, 2);
  const nonZero = Array.from(pTop2).filter((v) => v > 0);
  assert.equal(nonZero.length, 2);
  assert.ok(Math.abs(pTop2.reduce((a, b) => a + b, 0) - 1) < 1e-12);
});

test('layerNormBackward coincide con diferencias finitas en x, gamma y beta', () => {
  const T = 2;
  const D = 5;
  const x = new Float64Array([0.4, -1.2, 0.7, 2.1, -0.5, -0.8, 0.3, 1.5, -1.7, 0.9]);
  const gamma = new Float64Array([1.1, 0.8, 1.3, 0.9, 1.05]);
  const beta = new Float64Array([0.1, -0.2, 0.05, 0.3, -0.15]);
  const weights = new Float64Array([0.5, -0.4, 0.8, -0.2, 0.3, -0.6, 0.9, 0.1, -0.5, 0.7]);

  const scalarLoss = (arrX, arrG, arrB) => {
    const { out } = layerNormForward(arrX, arrG, arrB, T, D);
    let s = 0;
    for (let i = 0; i < out.length; i++) s += out[i] * weights[i];
    return s;
  };

  const fwd = layerNormForward(x, gamma, beta, T, D);
  const dx = new Float64Array(x.length);
  const dGamma = new Float64Array(gamma.length);
  const dBeta = new Float64Array(beta.length);
  layerNormBackward(weights, fwd.xhat, fwd.invStd, gamma, dx, dGamma, dBeta, T, D);

  const eps = 1e-6;
  for (let i = 0; i < x.length; i++) {
    const xp = new Float64Array(x);
    const xm = new Float64Array(x);
    xp[i] += eps;
    xm[i] -= eps;
    const num = (scalarLoss(xp, gamma, beta) - scalarLoss(xm, gamma, beta)) / (2 * eps);
    assert.ok(Math.abs(num - dx[i]) < 1e-6, `dx[${i}]: ana=${dx[i]}, num=${num}`);
  }
  for (let i = 0; i < gamma.length; i++) {
    const gp = new Float64Array(gamma);
    const gm = new Float64Array(gamma);
    gp[i] += eps;
    gm[i] -= eps;
    const num = (scalarLoss(x, gp, beta) - scalarLoss(x, gm, beta)) / (2 * eps);
    assert.ok(Math.abs(num - dGamma[i]) < 1e-6, `dGamma[${i}]`);
  }
  for (let i = 0; i < beta.length; i++) {
    const bp = new Float64Array(beta);
    const bm = new Float64Array(beta);
    bp[i] += eps;
    bm[i] -= eps;
    const num = (scalarLoss(x, gamma, bp) - scalarLoss(x, gamma, bm)) / (2 * eps);
    assert.ok(Math.abs(num - dBeta[i]) < 1e-6, `dBeta[${i}]`);
  }
});

test('entropía en bits y divergencia KL cumplen propiedades fundamentales', () => {
  const uniform4 = [0.25, 0.25, 0.25, 0.25];
  assert.ok(Math.abs(entropyBits(uniform4) - 2.0) < 1e-12);

  const certain = [1, 0, 0, 0];
  assert.ok(Math.abs(entropyBits(certain)) < 1e-12);

  assert.ok(Math.abs(klDivergenceBits(uniform4, uniform4)) < 1e-12);
  const skewed = [0.7, 0.1, 0.1, 0.1];
  assert.ok(klDivergenceBits(skewed, uniform4) > 0.3);
});

test('computePCA2D proyecta embeddings en coordenadas finitas normalizadas y deterministas', () => {
  // Dos clústeres bien separados en R^4
  const data = new Float64Array([
    3, 0.1, 0.0, 0.0,
    3.1, -0.1, 0.0, 0.0,
    -3, 0.1, 0.0, 0.0,
    -3.1, -0.1, 0.0, 0.0,
    0.0, 2.0, 0.0, 0.0,
    0.0, -2.0, 0.0, 0.0,
  ]);
  const res1 = computePCA2D(data, 6, 4);
  const res2 = computePCA2D(data, 6, 4);

  assert.equal(res1.points.length, 6);
  assert.deepEqual(res1.points, res2.points);
  for (const pt of res1.points) {
    assert.ok(Number.isFinite(pt.x) && Number.isFinite(pt.y));
    assert.ok(Math.abs(pt.x) <= 1.0001 && Math.abs(pt.y) <= 1.0001);
  }
  // PC1 + PC2 explican casi el 100 % de la varianza en este ejemplo 2D embebido en R^4
  assert.ok(res1.explained[0] + res1.explained[1] > 0.99);
});
