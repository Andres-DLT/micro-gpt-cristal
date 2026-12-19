/**
 * Motor GPT Decoder-Only Pre-Norm construido desde cero en JavaScript puro.
 * Arquitectura principal de los presets: dModel=40, nLayers=3, nHeads=4, dFF=120, blockSize=48.
 *
 * Incluye:
 * - Forward con traza completa + cirugía granular (cabezas, capas y neuronas MLP)
 * - Hooks de Activation Patching (Rastreo Causal) sobre flujo residual y cabezas individuales
 * - Backward analítico exacto verificable por diferencias finitas (< 1e-6)
 * - Optimizador AdamW con clipping de norma global
 * - Cuantización compacta Int16 + Base64 (little-endian, paridad 1:1 con Python)
 * - Árbol Beam Search de 3 pasos
 */

import { PRNG } from './corpora.js';

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
const GELU_K = 0.044715;

export const DEFAULT_CONFIG = {
  dModel: 40,
  nLayers: 3,
  nHeads: 4,
  dFF: 120,
  blockSize: 48,
};

export function gelu(x) {
  const u = SQRT_2_OVER_PI * (x + GELU_K * x * x * x);
  return 0.5 * x * (1 + Math.tanh(u));
}

export function geluGrad(x) {
  const x2 = x * x;
  const u = SQRT_2_OVER_PI * (x + GELU_K * x * x2);
  const t = Math.tanh(u);
  const sech2 = 1 - t * t;
  const duDx = SQRT_2_OVER_PI * (1 + 3 * GELU_K * x2);
  return 0.5 * (1 + t) + 0.5 * x * sech2 * duDx;
}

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
    const sc = v / temp;
    if (sc > maxVal) maxVal = sc;
  }

  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = logits[i];
    if (v < threshold) continue;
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

export function l2Norm(arr, offset = 0, len = arr.length) {
  let s = 0;
  for (let i = 0; i < len; i++) {
    const v = arr[offset + i];
    s += v * v;
  }
  return Math.sqrt(s);
}

export function entropyBits(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i];
    if (p > 1e-12) h -= p * Math.log2(p);
  }
  return h;
}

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
      const xh = (x[off + j] - mean) * r;
      xhat[off + j] = xh;
      out[off + j] = xh * gamma[j] + beta[j];
    }
  }
  return { out, xhat, invStd };
}

export function layerNormBackward(dOut, xhat, invStd, gamma, dx, dGamma, dBeta, T, D) {
  const invD = 1 / D;
  for (let t = 0; t < T; t++) {
    const off = t * D;
    const r = invStd[t];
    let sumDxh = 0;
    let sumDxhXh = 0;

    for (let j = 0; j < D; j++) {
      const dy = dOut[off + j];
      const xh = xhat[off + j];
      dGamma[j] += dy * xh;
      dBeta[j] += dy;
      const dxh = dy * gamma[j];
      sumDxh += dxh;
      sumDxhXh += dxh * xh;
    }

    for (let j = 0; j < D; j++) {
      const dxh = dOut[off + j] * gamma[j];
      const xh = xhat[off + j];
      dx[off + j] += r * (dxh - invD * sumDxh - invD * xh * sumDxhXh);
    }
  }
}

export function linearForward(x, w, b, T, inDim, outDim) {
  const out = new Float64Array(T * outDim);
  for (let t = 0; t < T; t++) {
    const xOff = t * inDim;
    const oOff = t * outDim;
    for (let o = 0; o < outDim; o++) out[oOff + o] = b[o];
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

export function linearBackward(dOut, x, w, dx, dw, db, T, inDim, outDim) {
  for (let t = 0; t < T; t++) {
    const xOff = t * inDim;
    const oOff = t * outDim;
    for (let o = 0; o < outDim; o++) db[o] += dOut[oOff + o];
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

/* --------------------------------------------------------------------------
   Codificación Int16 + Base64 (little-endian) con paridad exacta en Python
   -------------------------------------------------------------------------- */
function bytesToBase64(bytes) {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  }
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64ToBytes(b64) {
  if (typeof Buffer !== 'undefined') {
    const buf = Buffer.from(b64, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);
  return out;
}

export function quantizeInt16Base64(floatArr) {
  let maxAbs = 0;
  for (let i = 0; i < floatArr.length; i++) {
    const a = Math.abs(floatArr[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs > 1e-12 ? maxAbs / 32767 : 1;
  const invScale = 1 / scale;
  const bytes = new Uint8Array(floatArr.length * 2);
  const view = new DataView(bytes.buffer);

  for (let i = 0; i < floatArr.length; i++) {
    const q = Math.max(-32767, Math.min(32767, Math.round(floatArr[i] * invScale)));
    view.setInt16(i * 2, q, true); // little-endian
  }
  return {
    scale: Number(scale.toPrecision(8)),
    b64: bytesToBase64(bytes),
    len: floatArr.length,
  };
}

export function dequantizeInt16Base64({ scale, b64, len }) {
  const bytes = base64ToBytes(b64);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const count = len ?? bytes.byteLength / 2;
  const out = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = view.getInt16(i * 2, true) * scale;
  }
  return out;
}

/* --------------------------------------------------------------------------
   Modelo MicroGPT Pre-Norm con cirugía granular y Activation Patching
   -------------------------------------------------------------------------- */
export function createDefaultSurgery(nLayers, nHeads, dFF) {
  return {
    headScales: Array.from({ length: nLayers }, () => Array.from({ length: nHeads }, () => 1.0)),
    layerAttnScale: Array.from({ length: nLayers }, () => 1.0),
    layerMlpScale: Array.from({ length: nLayers }, () => 1.0),
    mlpNeuronScales: Array.from({ length: nLayers }, () => new Float64Array(dFF).fill(1.0)),
  };
}

export class MicroGPT {
  constructor(config) {
    const {
      vocabSize,
      dModel = DEFAULT_CONFIG.dModel,
      nLayers = DEFAULT_CONFIG.nLayers,
      nHeads = DEFAULT_CONFIG.nHeads,
      dFF = DEFAULT_CONFIG.dFF,
      blockSize = DEFAULT_CONFIG.blockSize,
      seed = 42,
    } = config;

    if (dModel % nHeads !== 0) {
      throw new Error(`dModel (${dModel}) debe ser divisible por nHeads (${nHeads})`);
    }

    this.config = {
      vocabSize,
      dModel,
      nLayers,
      nHeads,
      headDim: dModel / nHeads,
      dFF,
      blockSize,
      seed,
    };

    this.params = [];
    this.layers = [];
    this.surgery = createDefaultSurgery(nLayers, nHeads, dFF);
    this._initWeights(seed);
  }

  _register(name, shape, initFn, decay = true) {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Float64Array(size);
    if (initFn) initFn(data);
    const param = { name, shape, data, grad: new Float64Array(size), decay };
    this.params.push(param);
    return param;
  }

  _initWeights(seed) {
    const rng = new PRNG(seed);
    const { vocabSize, blockSize, nLayers, dModel, dFF } = this.config;
    const resScale = 1 / Math.sqrt(2 * nLayers);
    const fillNormal = (std) => (arr) => {
      for (let i = 0; i < arr.length; i++) arr[i] = rng.normal(std);
    };
    const fillOnes = (arr) => arr.fill(1);
    const fillZeros = (arr) => arr.fill(0);

    this.wte = this._register('wte', [vocabSize, dModel], fillNormal(0.08), true);
    this.wpe = this._register('wpe', [blockSize, dModel], fillNormal(0.04), true);

    for (let l = 0; l < nLayers; l++) {
      const p = `L${l}`;
      const stdIn = 1 / Math.sqrt(dModel);
      const stdProj = (1 / Math.sqrt(dModel)) * resScale;
      const stdDown = (1 / Math.sqrt(dFF)) * resScale;

      this.layers.push({
        ln1Gamma: this._register(`${p}.ln1.gamma`, [dModel], fillOnes, false),
        ln1Beta: this._register(`${p}.ln1.beta`, [dModel], fillZeros, false),
        wq: this._register(`${p}.attn.wq`, [dModel, dModel], fillNormal(stdIn), true),
        bq: this._register(`${p}.attn.bq`, [dModel], fillZeros, false),
        wk: this._register(`${p}.attn.wk`, [dModel, dModel], fillNormal(stdIn), true),
        bk: this._register(`${p}.attn.bk`, [dModel], fillZeros, false),
        wv: this._register(`${p}.attn.wv`, [dModel, dModel], fillNormal(stdIn), true),
        bv: this._register(`${p}.attn.bv`, [dModel], fillZeros, false),
        wo: this._register(`${p}.attn.wo`, [dModel, dModel], fillNormal(stdProj), true),
        bo: this._register(`${p}.attn.bo`, [dModel], fillZeros, false),

        ln2Gamma: this._register(`${p}.ln2.gamma`, [dModel], fillOnes, false),
        ln2Beta: this._register(`${p}.ln2.beta`, [dModel], fillZeros, false),
        wFc1: this._register(`${p}.mlp.w1`, [dModel, dFF], fillNormal(stdIn), true),
        bFc1: this._register(`${p}.mlp.b1`, [dFF], fillZeros, false),
        wFc2: this._register(`${p}.mlp.w2`, [dFF, dModel], fillNormal(stdDown), true),
        bFc2: this._register(`${p}.mlp.b2`, [dModel], fillZeros, false),
      });
    }

    this.lnfGamma = this._register('lnf.gamma', [dModel], fillOnes, false);
    this.lnfBeta = this._register('lnf.beta', [dModel], fillZeros, false);
    this.wlm = this._register('wlm', [dModel, vocabSize], fillNormal(0.06), true);
    this.blm = this._register('blm', [vocabSize], fillZeros, false);
  }

  get parameterCount() {
    let total = 0;
    for (const p of this.params) total += p.data.length;
    return total;
  }

  zeroGrad() {
    for (const p of this.params) p.grad.fill(0);
  }

  resetSurgery() {
    this.surgery = createDefaultSurgery(this.config.nLayers, this.config.nHeads, this.config.dFF);
  }

  hasActiveSurgery(surgery = this.surgery) {
    const { nLayers, nHeads, dFF } = this.config;
    for (let l = 0; l < nLayers; l++) {
      if (Math.abs(surgery.layerAttnScale[l] - 1) > 1e-9) return true;
      if (Math.abs(surgery.layerMlpScale[l] - 1) > 1e-9) return true;
      for (let h = 0; h < nHeads; h++) {
        if (Math.abs(surgery.headScales[l][h] - 1) > 1e-9) return true;
      }
      const nScales = surgery.mlpNeuronScales[l];
      for (let n = 0; n < dFF; n++) {
        if (Math.abs(nScales[n] - 1) > 1e-9) return true;
      }
    }
    return false;
  }

  describeSurgery(surgery = this.surgery) {
    const edits = [];
    const { nLayers, nHeads, dFF } = this.config;
    for (let l = 0; l < nLayers; l++) {
      if (surgery.layerAttnScale[l] !== 1) edits.push(`L${l + 1}·Attn=${surgery.layerAttnScale[l]}×`);
      if (surgery.layerMlpScale[l] !== 1) edits.push(`L${l + 1}·MLP=${surgery.layerMlpScale[l]}×`);
      for (let h = 0; h < nHeads; h++) {
        const s = surgery.headScales[l][h];
        if (s !== 1) edits.push(`L${l + 1}·H${h + 1}=${s}×`);
      }
      let ablatedNeurons = 0;
      let boostedNeurons = 0;
      for (let n = 0; n < dFF; n++) {
        const s = surgery.mlpNeuronScales[l][n];
        if (s === 0) ablatedNeurons++;
        else if (s !== 1) boostedNeurons++;
      }
      if (ablatedNeurons > 0) edits.push(`L${l + 1}·MLP(${ablatedNeurons} OFF)`);
      if (boostedNeurons > 0) edits.push(`L${l + 1}·MLP(${boostedNeurons} AMP)`);
    }
    return edits;
  }

  /**
   * Forward pass completo con captura de tensores internos, cirugía granular
   * y soporte opcional de Activation Patching para Rastreo Causal.
   *
   * @param {number[]} tokenIds
   * @param {{
   *   surgery?: ReturnType<typeof createDefaultSurgery>,
   *   patch?: {
   *     kind: 'resid' | 'head',
   *     stageId?: string,
   *     layer?: number,
   *     head?: number,
   *     pos?: number,
   *     vector: Float64Array,
   *   } | null
   * }} [options]
   */
  forward(tokenIds, options = {}) {
    const { blockSize, nLayers, nHeads, dModel, dFF, headDim, vocabSize } = this.config;
    const T = Math.min(tokenIds.length, blockSize);
    if (T === 0) throw new Error('tokenIds debe contener al menos 1 token');

    const ids = tokenIds.slice(tokenIds.length - T);
    const surgery = options.surgery ?? this.surgery;
    const patch = options.patch ?? null;
    const invSqrtHeadDim = 1 / Math.sqrt(headDim);

    // 1. Embeddings (W_te + W_pe)
    const tokEmb = new Float64Array(T * dModel);
    const posEmb = new Float64Array(T * dModel);
    const x0 = new Float64Array(T * dModel);

    for (let t = 0; t < T; t++) {
      const tid = ids[t];
      const wteOff = tid * dModel;
      const wpeOff = t * dModel;
      const outOff = t * dModel;
      for (let d = 0; d < dModel; d++) {
        const te = this.wte.data[wteOff + d];
        const pe = this.wpe.data[wpeOff + d];
        tokEmb[outOff + d] = te;
        posEmb[outOff + d] = pe;
        x0[outOff + d] = te + pe;
      }
    }

    if (patch && patch.kind === 'resid' && patch.stageId === 'emb' && patch.pos < T) {
      x0.set(patch.vector, patch.pos * dModel);
    }

    let x = x0;
    const layerTraces = [];

    // 2. Bloques Transformer Pre-Norm
    for (let l = 0; l < nLayers; l++) {
      const layer = this.layers[l];
      const xIn = x;
      const ln1 = layerNormForward(xIn, layer.ln1Gamma.data, layer.ln1Beta.data, T, dModel);

      const q = linearForward(ln1.out, layer.wq.data, layer.bq.data, T, dModel, dModel);
      const k = linearForward(ln1.out, layer.wk.data, layer.bk.data, T, dModel, dModel);
      const v = linearForward(ln1.out, layer.wv.data, layer.bv.data, T, dModel, dModel);

      const scores = new Float64Array(nHeads * T * T);
      const attn = new Float64Array(nHeads * T * T);
      const ctx = new Float64Array(T * dModel);

      const attnLayerScale = surgery.layerAttnScale[l];
      const headScales = surgery.headScales[l];

      for (let h = 0; h < nHeads; h++) {
        const hOff = h * headDim;
        const matOff = h * T * T;
        const effScale = headScales[h] * attnLayerScale;

        for (let t = 0; t < T; t++) {
          const rowOff = matOff + t * T;
          const qRow = t * dModel + hOff;

          let maxScore = -Infinity;
          for (let s = 0; s <= t; s++) {
            const kRow = s * dModel + hOff;
            let dot = 0;
            for (let j = 0; j < headDim; j++) dot += q[qRow + j] * k[kRow + j];
            const sc = dot * invSqrtHeadDim;
            scores[rowOff + s] = sc;
            if (sc > maxScore) maxScore = sc;
          }
          for (let s = t + 1; s < T; s++) {
            scores[rowOff + s] = -Infinity;
            attn[rowOff + s] = 0;
          }

          let sumExp = 0;
          for (let s = 0; s <= t; s++) {
            const e = Math.exp(scores[rowOff + s] - maxScore);
            attn[rowOff + s] = e;
            sumExp += e;
          }
          const invSum = 1 / sumExp;
          for (let s = 0; s <= t; s++) attn[rowOff + s] *= invSum;

          const cRow = t * dModel + hOff;
          for (let s = 0; s <= t; s++) {
            const w = attn[rowOff + s] * effScale;
            if (w === 0) continue;
            const vRow = s * dModel + hOff;
            for (let j = 0; j < headDim; j++) {
              ctx[cRow + j] += w * v[vRow + j];
            }
          }
        }

        // Parcheo por cabeza individual (Activation Patching)
        if (patch && patch.kind === 'head' && patch.layer === l && patch.head === h) {
          if (patch.pos !== undefined && patch.pos !== null) {
            if (patch.pos < T) ctx.set(patch.vector, patch.pos * dModel + hOff);
          } else {
            for (let t = 0; t < T; t++) {
              const pOff = t * headDim;
              for (let j = 0; j < headDim; j++) {
                ctx[t * dModel + hOff + j] = patch.vector[pOff + j];
              }
            }
          }
        }
      }

      const attnOut = linearForward(ctx, layer.wo.data, layer.bo.data, T, dModel, dModel);
      const postAttn = new Float64Array(T * dModel);
      for (let i = 0; i < postAttn.length; i++) {
        postAttn[i] = xIn[i] + (attnLayerScale === 0 ? 0 : attnOut[i]);
      }

      if (patch && patch.kind === 'resid' && patch.stageId === `l${l}_attn` && patch.pos < T) {
        postAttn.set(patch.vector, patch.pos * dModel);
      }

      // Bloque MLP Pre-Norm + cirugía de capa y neuronas individuales
      const ln2 = layerNormForward(postAttn, layer.ln2Gamma.data, layer.ln2Beta.data, T, dModel);
      const mlpPre = linearForward(ln2.out, layer.wFc1.data, layer.bFc1.data, T, dModel, dFF);
      const mlpAct = new Float64Array(T * dFF);
      const neuronScales = surgery.mlpNeuronScales[l];
      const mlpLayerScale = surgery.layerMlpScale[l];

      for (let t = 0; t < T; t++) {
        const off = t * dFF;
        for (let n = 0; n < dFF; n++) {
          mlpAct[off + n] = gelu(mlpPre[off + n]) * neuronScales[n];
        }
      }

      const mlpOut = linearForward(mlpAct, layer.wFc2.data, layer.bFc2.data, T, dFF, dModel);
      const postMlp = new Float64Array(T * dModel);
      for (let i = 0; i < postMlp.length; i++) {
        postMlp[i] = postAttn[i] + mlpOut[i] * mlpLayerScale;
      }

      if (patch && patch.kind === 'resid' && patch.stageId === `l${l}_mlp` && patch.pos < T) {
        postMlp.set(patch.vector, patch.pos * dModel);
      }

      layerTraces.push({
        xIn,
        ln1,
        q,
        k,
        v,
        scores,
        attn,
        ctx,
        attnOut,
        postAttn,
        ln2,
        mlpPre,
        mlpAct,
        mlpOut,
        postMlp,
        headScales: [...headScales],
        attnLayerScale,
        mlpLayerScale,
        neuronScales: new Float64Array(neuronScales),
      });

      x = postMlp;
    }

    // 3. LayerNorm final + LM Head
    const lnFinal = layerNormForward(x, this.lnfGamma.data, this.lnfBeta.data, T, dModel);
    const logits = linearForward(lnFinal.out, this.wlm.data, this.blm.data, T, dModel, vocabSize);

    const probs = new Float64Array(T * vocabSize);
    for (let t = 0; t < T; t++) {
      const off = t * vocabSize;
      let maxL = -Infinity;
      for (let v = 0; v < vocabSize; v++) {
        if (logits[off + v] > maxL) maxL = logits[off + v];
      }
      let sum = 0;
      for (let v = 0; v < vocabSize; v++) {
        const e = Math.exp(logits[off + v] - maxL);
        probs[off + v] = e;
        sum += e;
      }
      const inv = 1 / sum;
      for (let v = 0; v < vocabSize; v++) probs[off + v] *= inv;
    }

    return {
      ids,
      T,
      tokEmb,
      posEmb,
      x0,
      layers: layerTraces,
      lnFinal,
      logits,
      probs,
    };
  }

  /**
   * Forward + backward analítico exacto (acumula en param.grad).
   */
  forwardBackward(inputIds, targetIds, lossScale = 1) {
    const trace = this.forward(inputIds);
    const { T, probs, lnFinal, layers, ids } = trace;
    const { nLayers, nHeads, dModel, dFF, headDim, vocabSize } = this.config;
    const invSqrtHeadDim = 1 / Math.sqrt(headDim);

    let loss = 0;
    const dLogits = new Float64Array(T * vocabSize);
    const scale = lossScale / T;

    for (let t = 0; t < T; t++) {
      const target = targetIds[t];
      const off = t * vocabSize;
      const pTarget = Math.max(probs[off + target], 1e-15);
      loss -= Math.log(pTarget);
      for (let v = 0; v < vocabSize; v++) {
        dLogits[off + v] = (probs[off + v] - (v === target ? 1 : 0)) * scale;
      }
    }
    loss /= T;

    const dLnFinalOut = new Float64Array(T * dModel);
    linearBackward(dLogits, lnFinal.out, this.wlm.data, dLnFinalOut, this.wlm.grad, this.blm.grad, T, dModel, vocabSize);

    let dX = new Float64Array(T * dModel);
    layerNormBackward(dLnFinalOut, lnFinal.xhat, lnFinal.invStd, this.lnfGamma.data, dX, this.lnfGamma.grad, this.lnfBeta.grad, T, dModel);

    for (let l = nLayers - 1; l >= 0; l--) {
      const layer = this.layers[l];
      const tr = layers[l];

      const dPostAttn = new Float64Array(dX);
      const mlpScale = tr.mlpLayerScale;

      if (mlpScale !== 0) {
        const dMlpOut = new Float64Array(dX.length);
        for (let i = 0; i < dX.length; i++) dMlpOut[i] = dX[i] * mlpScale;

        const dMlpAct = new Float64Array(T * dFF);
        linearBackward(dMlpOut, tr.mlpAct, layer.wFc2.data, dMlpAct, layer.wFc2.grad, layer.bFc2.grad, T, dFF, dModel);

        const dMlpPre = new Float64Array(T * dFF);
        for (let t = 0; t < T; t++) {
          const off = t * dFF;
          for (let n = 0; n < dFF; n++) {
            dMlpPre[off + n] = dMlpAct[off + n] * tr.neuronScales[n] * geluGrad(tr.mlpPre[off + n]);
          }
        }

        const dLn2Out = new Float64Array(T * dModel);
        linearBackward(dMlpPre, tr.ln2.out, layer.wFc1.data, dLn2Out, layer.wFc1.grad, layer.bFc1.grad, T, dModel, dFF);
        layerNormBackward(dLn2Out, tr.ln2.xhat, tr.ln2.invStd, layer.ln2Gamma.data, dPostAttn, layer.ln2Gamma.grad, layer.ln2Beta.grad, T, dModel);
      }

      const dXIn = new Float64Array(dPostAttn);

      if (tr.attnLayerScale !== 0) {
        const dCtx = new Float64Array(T * dModel);
        linearBackward(dPostAttn, tr.ctx, layer.wo.data, dCtx, layer.wo.grad, layer.bo.grad, T, dModel, dModel);

        const dQ = new Float64Array(T * dModel);
        const dK = new Float64Array(T * dModel);
        const dV = new Float64Array(T * dModel);

        for (let h = 0; h < nHeads; h++) {
          const effScale = tr.headScales[h] * tr.attnLayerScale;
          if (effScale === 0) continue;
          const hOff = h * headDim;
          const matOff = h * T * T;

          for (let t = 0; t < T; t++) {
            const rowOff = matOff + t * T;
            const cRow = t * dModel + hOff;

            const dP = new Float64Array(t + 1);
            let dotP = 0;
            for (let s = 0; s <= t; s++) {
              const vRow = s * dModel + hOff;
              const p = tr.attn[rowOff + s];
              let accDp = 0;
              for (let j = 0; j < headDim; j++) {
                const dc = dCtx[cRow + j] * effScale;
                accDp += dc * tr.v[vRow + j];
                dV[vRow + j] += p * dc;
              }
              dP[s] = accDp;
              dotP += p * accDp;
            }

            const qRow = t * dModel + hOff;
            for (let s = 0; s <= t; s++) {
              const p = tr.attn[rowOff + s];
              const dScore = p * (dP[s] - dotP) * invSqrtHeadDim;
              const kRow = s * dModel + hOff;
              for (let j = 0; j < headDim; j++) {
                dQ[qRow + j] += dScore * tr.k[kRow + j];
                dK[kRow + j] += dScore * tr.q[qRow + j];
              }
            }
          }
        }

        const dLn1Out = new Float64Array(T * dModel);
        linearBackward(dQ, tr.ln1.out, layer.wq.data, dLn1Out, layer.wq.grad, layer.bq.grad, T, dModel, dModel);
        linearBackward(dK, tr.ln1.out, layer.wk.data, dLn1Out, layer.wk.grad, layer.bk.grad, T, dModel, dModel);
        linearBackward(dV, tr.ln1.out, layer.wv.data, dLn1Out, layer.wv.grad, layer.bv.grad, T, dModel, dModel);
        layerNormBackward(dLn1Out, tr.ln1.xhat, tr.ln1.invStd, layer.ln1Gamma.data, dXIn, layer.ln1Gamma.grad, layer.ln1Beta.grad, T, dModel);
      }

      dX = dXIn;
    }

    for (let t = 0; t < T; t++) {
      const tid = ids[t];
      const dOff = t * dModel;
      const wteOff = tid * dModel;
      const wpeOff = t * dModel;
      for (let d = 0; d < dModel; d++) {
        const g = dX[dOff + d];
        this.wte.grad[wteOff + d] += g;
        this.wpe.grad[wpeOff + d] += g;
      }
    }

    return { loss, trace };
  }

  evaluateLoss(batch) {
    if (!batch.length) return 0;
    const { vocabSize } = this.config;
    let total = 0;
    for (const sample of batch) {
      const { T, probs } = this.forward(sample.input);
      let sLoss = 0;
      for (let t = 0; t < T; t++) {
        sLoss -= Math.log(Math.max(probs[t * vocabSize + sample.target[t]], 1e-15));
      }
      total += sLoss / T;
    }
    return total / batch.length;
  }

  sampleNext(contextIds, { temperature = 0.7, topK = 8, rng = new PRNG(Date.now()), surgery = null } = {}) {
    const trace = this.forward(contextIds, { surgery: surgery ?? this.surgery });
    const { vocabSize } = this.config;
    const off = (trace.T - 1) * vocabSize;
    const logits = trace.logits.subarray(off, off + vocabSize);
    const probs = softmax(logits, temperature, topK);

    const r = rng.next();
    let cdf = 0;
    let chosen = 0;
    for (let v = 0; v < vocabSize; v++) {
      cdf += probs[v];
      if (r <= cdf) {
        chosen = v;
        break;
      }
    }
    return { tokenId: chosen, probs, logits, trace };
  }

  /**
   * Árbol Beam Search de 3 pasos (top-3 → top-2 → top-2 por rama) para visualizar
   * las continuaciones futuras más probables y su probabilidad acumulada.
   */
  beamSearchTree(contextIds, { widths = [3, 2, 2], temperature = 0.8, topK = 10, eosId = 2 } = {}) {
    const { vocabSize, blockSize } = this.config;
    const expand = (seq, depth, cumProb) => {
      if (depth >= widths.length) return [];
      const clipped = seq.length > blockSize ? seq.slice(seq.length - blockSize) : seq;
      const trace = this.forward(clipped);
      const off = (trace.T - 1) * vocabSize;
      const probs = softmax(trace.logits.subarray(off, off + vocabSize), temperature, topK);

      const ranked = [];
      for (let v = 0; v < vocabSize; v++) {
        if (probs[v] > 0) ranked.push({ id: v, prob: probs[v] });
      }
      ranked.sort((a, b) => b.prob - a.prob);

      const k = widths[depth];
      return ranked.slice(0, k).map((cand) => {
        const nextCum = cumProb * cand.prob;
        const children =
          cand.id === eosId ? [] : expand([...seq, cand.id], depth + 1, nextCum);
        return {
          tokenId: cand.id,
          stepProb: cand.prob,
          cumProb: nextCum,
          logProb: Math.log(Math.max(nextCum, 1e-12)),
          children,
        };
      });
    };

    return {
      rootIds: [...contextIds],
      children: expand(contextIds, 0, 1.0),
    };
  }

  /** Serializa a JSON compacto (Int16+Base64 por defecto o Float64 exacto). */
  toJSON({ quantize = true } = {}) {
    const weights = {};
    for (const p of this.params) {
      weights[p.name] = quantize ? quantizeInt16Base64(p.data) : Array.from(p.data);
    }
    return {
      format: quantize ? 'int16-b64-le' : 'float64',
      config: { ...this.config },
      weights,
    };
  }

  static fromJSON(data) {
    const model = new MicroGPT(data.config);
    for (const p of model.params) {
      const saved = data.weights[p.name];
      if (!saved) throw new Error(`Peso faltante en checkpoint: ${p.name}`);
      if (Array.isArray(saved)) {
        p.data.set(saved);
      } else {
        p.data.set(dequantizeInt16Base64(saved));
      }
    }
    return model;
  }
}

export class AdamW {
  constructor(
    params,
    { lr = 0.006, beta1 = 0.9, beta2 = 0.99, eps = 1e-8, weightDecay = 0.01, maxGradNorm = 1.0 } = {}
  ) {
    this.params = params;
    this.lr = lr;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.eps = eps;
    this.weightDecay = weightDecay;
    this.maxGradNorm = maxGradNorm;
    this.stepCount = 0;
    this.m = params.map((p) => new Float64Array(p.data.length));
    this.v = params.map((p) => new Float64Array(p.data.length));
  }

  step(lrOverride = null) {
    this.stepCount += 1;
    const lr = lrOverride ?? this.lr;

    let normSq = 0;
    for (const p of this.params) {
      const g = p.grad;
      for (let i = 0; i < g.length; i++) normSq += g[i] * g[i];
    }
    const gradNorm = Math.sqrt(normSq);
    const clip =
      this.maxGradNorm > 0 && gradNorm > this.maxGradNorm ? this.maxGradNorm / (gradNorm + 1e-12) : 1;

    const bc1 = 1 - this.beta1 ** this.stepCount;
    const bc2 = 1 - this.beta2 ** this.stepCount;
    const o1 = 1 - this.beta1;
    const o2 = 1 - this.beta2;

    for (let idx = 0; idx < this.params.length; idx++) {
      const p = this.params[idx];
      const data = p.data;
      const grad = p.grad;
      const m = this.m[idx];
      const v = this.v[idx];
      const decay = p.decay ? 1 - lr * this.weightDecay : 1;

      for (let i = 0; i < data.length; i++) {
        const g = grad[i] * clip;
        const mi = this.beta1 * m[i] + o1 * g;
        const vi = this.beta2 * v[i] + o2 * g * g;
        m[i] = mi;
        v[i] = vi;
        const mHat = mi / bc1;
        const vHat = vi / bc2;
        data[i] = data[i] * decay - (lr * mHat) / (Math.sqrt(vHat) + this.eps);
      }
    }
    return { gradNorm, clipped: clip < 1 };
  }
}
