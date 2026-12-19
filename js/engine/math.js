/**
 * Primitivas matemáticas puras en Float64Array para el Micro-Transformer.
 * Incluye Softmax estable, GELU exacto y derivada, LayerNorm, proyección PCA 2D,
 * entropía en bits y divergencia KL.
 */

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
const GELU_K = 0.044715;

/** GELU (aproximación tanh estándar de GPT-2). */
export function gelu(x) {
  const u = SQRT_2_OVER_PI * (x + GELU_K * x * x * x);
  return 0.5 * x * (1 + Math.tanh(u));
}

/** Derivada analítica exacta de GELU(x). */
export function geluGrad(x) {
  const x2 = x * x;
  const u = SQRT_2_OVER_PI * (x + GELU_K * x * x2);
  const t = Math.tanh(u);
  const sech2 = 1 - t * t;
  const duDx = SQRT_2_OVER_PI * (1 + 3 * GELU_K * x2);
  return 0.5 * (1 + t) + 0.5 * x * sech2 * duDx;
}

/**
 * Softmax numéricamente estable sobre un slice o arreglo.
 * @param {Float64Array | number[]} logits
 * @param {number} [temperature=1]
 * @param {number} [topK=0] Si > 0, conserva solo los top-K logits mayores.
 * @returns {Float64Array}
 */
export function softmax(logits, temperature = 1, topK = 0) {
  const n = logits.length;
  const out = new Float64Array(n);
  const temp = Math.max(temperature, 1e-5);

  let threshold = -Infinity;
  if (topK > 0 && topK < n) {
    const sorted = Array.from(logits).sort((a, b) => b - a);
    threshold = sorted[topK - 1];
  }

  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i];
    if (v < threshold) continue;
    const scaled = v / temp;
    if (scaled > maxVal) maxVal = scaled;
  }

  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = logits[i];
    if (v < threshold) {
      out[i] = 0;
      continue;
    }
    const e = Math.exp(v / temp - maxVal);
    out[i] = e;
    sum += e;
  }

  if (sum > 0) {
    const inv = 1 / sum;
    for (let i = 0; i < n; i++) out[i] *= inv;
  }
  return out;
}

/**
 * LayerNorm sobre una matriz [T, D] almacenada fila por fila.
 * Devuelve salida normalizada más caché (xhat, invStd) para backward exacto.
 */
export function layerNormForward(x, gamma, beta, T, D, eps = 1e-5) {
  const out = new Float64Array(T * D);
  const xhat = new Float64Array(T * D);
  const invStd = new Float64Array(T);

  for (let t = 0; t < T; t++) {
    const off = t * D;
    let mean = 0;
    for (let j = 0; j < D; j++) mean += x[off + j];
    mean /= D;

    let variance = 0;
    for (let j = 0; j < D; j++) {
      const diff = x[off + j] - mean;
      variance += diff * diff;
    }
    variance /= D;

    const r = 1 / Math.sqrt(variance + eps);
    invStd[t] = r;

    for (let j = 0; j < D; j++) {
      const norm = (x[off + j] - mean) * r;
      xhat[off + j] = norm;
      out[off + j] = norm * gamma[j] + beta[j];
    }
  }
  return { out, xhat, invStd };
}

/**
 * Backward analítico exacto de LayerNorm.
 * Acumula gradientes en dx, dGamma y dBeta.
 */
export function layerNormBackward(dOut, xhat, invStd, gamma, dx, dGamma, dBeta, T, D) {
  const invD = 1 / D;
  for (let t = 0; t < T; t++) {
    const off = t * D;
    const r = invStd[t];
    let sumDxhat = 0;
    let sumDxhatXhat = 0;

    for (let j = 0; j < D; j++) {
      const dy = dOut[off + j];
      const xh = xhat[off + j];
      dGamma[j] += dy * xh;
      dBeta[j] += dy;
      const dxh = dy * gamma[j];
      sumDxhat += dxh;
      sumDxhatXhat += dxh * xh;
    }

    for (let j = 0; j < D; j++) {
      const dxh = dOut[off + j] * gamma[j];
      const xh = xhat[off + j];
      dx[off + j] += r * (dxh - invD * sumDxhat - invD * xh * sumDxhatXhat);
    }
  }
}

/**
 * Capa lineal Y = X * W + b.
 * X: [T, inDim], W: [inDim, outDim], b: [outDim], out: [T, outDim].
 */
export function linearForward(x, w, b, T, inDim, outDim) {
  const out = new Float64Array(T * outDim);
  for (let t = 0; t < T; t++) {
    const xOff = t * inDim;
    const oOff = t * outDim;
    for (let o = 0; o < outDim; o++) {
      out[oOff + o] = b[o];
    }
    for (let i = 0; i < inDim; i++) {
      const xv = x[xOff + i];
      const wOff = i * outDim;
      for (let o = 0; o < outDim; o++) {
        out[oOff + o] += xv * w[wOff + o];
      }
    }
  }
  return out;
}

/**
 * Backward analítico de Y = X * W + b.
 * Acumula en dx, dw y db.
 */
export function linearBackward(dOut, x, w, dx, dw, db, T, inDim, outDim) {
  for (let t = 0; t < T; t++) {
    const xOff = t * inDim;
    const oOff = t * outDim;
    for (let o = 0; o < outDim; o++) {
      db[o] += dOut[oOff + o];
    }
    for (let i = 0; i < inDim; i++) {
      const xv = x[xOff + i];
      const wOff = i * outDim;
      let accDx = 0;
      for (let o = 0; o < outDim; o++) {
        const dy = dOut[oOff + o];
        dw[wOff + o] += xv * dy;
        accDx += dy * w[wOff + o];
      }
      dx[xOff + i] += accDx;
    }
  }
}

/** Norma L2 de un vector (o slice de un arreglo). */
export function l2Norm(arr, offset = 0, len = arr.length) {
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const v = arr[offset + i];
    sum += v * v;
  }
  return Math.sqrt(sum);
}

/** Entropía de Shannon en bits: H(p) = -sum p log2(p). */
export function entropyBits(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i];
    if (p > 1e-12) h -= p * Math.log2(p);
  }
  return h;
}

/** Divergencia KL en bits: D_KL(p || q). */
export function klDivergenceBits(p, q) {
  let kl = 0;
  for (let i = 0; i < p.length; i++) {
    const pi = p[i];
    if (pi > 1e-12) {
      const qi = Math.max(q[i], 1e-12);
      kl += pi * Math.log2(pi / qi);
    }
  }
  return Math.max(0, kl);
}

/**
 * Proyección PCA 2D determinista de una matriz de embeddings [N, D]
 * mediante iteración de potencias con deflación de Hotelling sobre la covarianza.
 * Devuelve coordenadas normalizadas en [-1, 1] y la varianza explicada por PC1 y PC2.
 */
export function computePCA2D(matrix, N, D) {
  if (N === 0 || D === 0) {
    return { points: [], explained: [0, 0] };
  }

  // 1. Centrar datos
  const mean = new Float64Array(D);
  for (let i = 0; i < N; i++) {
    const off = i * D;
    for (let j = 0; j < D; j++) mean[j] += matrix[off + j];
  }
  for (let j = 0; j < D; j++) mean[j] /= N;

  const centered = new Float64Array(N * D);
  for (let i = 0; i < N; i++) {
    const off = i * D;
    for (let j = 0; j < D; j++) centered[off + j] = matrix[off + j] - mean[j];
  }

  // 2. Matriz de covarianza C = (1/N) X^T X  [D, D]
  const cov = new Float64Array(D * D);
  const invN = 1 / Math.max(N, 1);
  for (let i = 0; i < N; i++) {
    const off = i * D;
    for (let a = 0; a < D; a++) {
      const va = centered[off + a];
      const cOff = a * D;
      for (let b = a; b < D; b++) {
        cov[cOff + b] += va * centered[off + b];
      }
    }
  }
  let totalVar = 0;
  for (let a = 0; a < D; a++) {
    for (let b = a; b < D; b++) {
      const v = cov[a * D + b] * invN;
      cov[a * D + b] = v;
      cov[b * D + a] = v;
    }
    totalVar += cov[a * D + a];
  }

  const powerIteration = (mat, initOffset) => {
    const vec = new Float64Array(D);
    for (let j = 0; j < D; j++) {
      vec[j] = Math.cos((j + 1 + initOffset) * 1.61803398875);
    }
    const normalize = (v) => {
      let norm = 0;
      for (let j = 0; j < D; j++) norm += v[j] * v[j];
      norm = Math.sqrt(norm) || 1;
      for (let j = 0; j < D; j++) v[j] /= norm;
    };
    normalize(vec);

    const next = new Float64Array(D);
    let eigenval = 0;
    for (let iter = 0; iter < 48; iter++) {
      for (let a = 0; a < D; a++) {
        let sum = 0;
        const off = a * D;
        for (let b = 0; b < D; b++) sum += mat[off + b] * vec[b];
        next[a] = sum;
      }
      eigenval = 0;
      for (let j = 0; j < D; j++) eigenval += vec[j] * next[j];
      normalize(next);
      vec.set(next);
    }

    // Orientación determinista de signo (evita saltos de espejo entre pasos de entrenamiento)
    let maxIdx = 0;
    let maxAbs = -1;
    for (let j = 0; j < D; j++) {
      const a = Math.abs(vec[j]);
      if (a > maxAbs) {
        maxAbs = a;
        maxIdx = j;
      }
    }
    if (vec[maxIdx] < 0) {
      for (let j = 0; j < D; j++) vec[j] = -vec[j];
    }

    return { vec, eigenval: Math.max(0, eigenval) };
  };

  // PC1
  const pc1 = powerIteration(cov, 0);

  // Deflación de Hotelling para PC2
  const cov2 = new Float64Array(cov);
  for (let a = 0; a < D; a++) {
    for (let b = 0; b < D; b++) {
      cov2[a * D + b] -= pc1.eigenval * pc1.vec[a] * pc1.vec[b];
    }
  }
  const pc2 = D > 1 ? powerIteration(cov2, 7) : { vec: new Float64Array(D), eigenval: 0 };

  // 3. Proyectar cada punto
  const rawX = new Float64Array(N);
  const rawY = new Float64Array(N);
  let maxExtent = 1e-6;
  for (let i = 0; i < N; i++) {
    const off = i * D;
    let px = 0;
    let py = 0;
    for (let j = 0; j < D; j++) {
      const v = centered[off + j];
      px += v * pc1.vec[j];
      py += v * pc2.vec[j];
    }
    rawX[i] = px;
    rawY[i] = py;
    const ax = Math.abs(px);
    const ay = Math.abs(py);
    if (ax > maxExtent) maxExtent = ax;
    if (ay > maxExtent) maxExtent = ay;
  }

  const points = [];
  for (let i = 0; i < N; i++) {
    points.push({
      id: i,
      x: rawX[i] / maxExtent,
      y: rawY[i] / maxExtent,
      rawX: rawX[i],
      rawY: rawY[i],
    });
  }

  const denom = totalVar > 1e-12 ? totalVar : 1;
  return {
    points,
    explained: [
      Math.min(1, pc1.eigenval / denom),
      Math.min(1, pc2.eigenval / denom),
    ],
  };
}
