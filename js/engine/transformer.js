/**
 * Micro-Transformer GPT (Decoder-Only) construido desde cero en JavaScript puro.
 *
 * Arquitectura:
 *   Tokens -> W_te + W_pe -> N x [ Pre-LN + Multi-Head Causal Self-Attention + Residual
 *                                + Pre-LN + MLP (GELU) + Residual ]
 *          -> LN_final -> W_lm -> Logits
 *
 * Características de Caja de Cristal:
 * - Trazado completo de todos los tensores intermedios (Q, K, V, scores, attn, MLP, residuales)
 * - Retropropagación analítica exacta verificable por diferencias finitas
 * - Intervención causal / Cirugía de cabezas (headScales[layer][head])
 * - Logit Lens en cada subetapa del flujo residual
 */

import { PRNG } from './rng.js';
import {
  gelu,
  geluGrad,
  softmax,
  layerNormForward,
  layerNormBackward,
  linearForward,
  linearBackward,
  l2Norm,
} from './math.js';

export const ARCHITECTURE_PRESETS = {
  nano: {
    id: 'nano',
    name: 'Nano Didáctico',
    description: '1 capa · 2 cabezas · d=16 — ligero para observar cada peso',
    nLayer: 1,
    nHead: 2,
    nEmbd: 16,
    ffnDim: 32,
    blockSize: 24,
  },
  cristal: {
    id: 'cristal',
    name: 'Cristal Estándar',
    description: '2 capas · 4 cabezas · d=32 — equilibrio ideal entre velocidad e interpretabilidad',
    nLayer: 2,
    nHead: 4,
    nEmbd: 32,
    ffnDim: 64,
    blockSize: 24,
  },
  profundo: {
    id: 'profundo',
    name: 'Cristal Profundo',
    description: '3 capas · 4 cabezas · d=40 — circuitos multicapa más expresivos',
    nLayer: 3,
    nHead: 4,
    nEmbd: 40,
    ffnDim: 80,
    blockSize: 28,
  },
};

function makeParam(name, shape, data, decay = true) {
  return {
    name,
    shape,
    data,
    grad: new Float64Array(data.length),
    decay,
  };
}

export class MicroGPT {
  /**
   * @param {{
   *   vocabSize: number,
   *   blockSize?: number,
   *   nLayer?: number,
   *   nHead?: number,
   *   nEmbd?: number,
   *   ffnDim?: number,
   *   seed?: number,
   * }} config
   */
  constructor(config) {
    const {
      vocabSize,
      blockSize = 24,
      nLayer = 2,
      nHead = 4,
      nEmbd = 32,
      ffnDim = nEmbd * 2,
      seed = 42,
    } = config;

    if (nEmbd % nHead !== 0) {
      throw new Error(`nEmbd (${nEmbd}) debe ser divisible por nHead (${nHead})`);
    }

    this.config = {
      vocabSize,
      blockSize,
      nLayer,
      nHead,
      nEmbd,
      ffnDim,
      headDim: nEmbd / nHead,
      seed,
    };

    this.params = [];
    this.layers = [];
    this.headScales = Array.from({ length: nLayer }, () =>
      Array.from({ length: nHead }, () => 1.0)
    );

    this._initWeights(seed);
  }

  _register(name, shape, initFn, decay = true) {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Float64Array(size);
    if (initFn) initFn(data);
    const param = makeParam(name, shape, data, decay);
    this.params.push(param);
    return param;
  }

  _initWeights(seed) {
    const rng = new PRNG(seed);
    const { vocabSize, blockSize, nLayer, nEmbd, ffnDim } = this.config;
    const residualScale = 1 / Math.sqrt(2 * nLayer);

    const fillNormal = (std) => (arr) => {
      for (let i = 0; i < arr.length; i++) arr[i] = rng.normal(std);
    };
    const fillOnes = (arr) => arr.fill(1);
    const fillZeros = (arr) => arr.fill(0);

    this.wte = this._register('wte', [vocabSize, nEmbd], fillNormal(0.08), true);
    this.wpe = this._register('wpe', [blockSize, nEmbd], fillNormal(0.04), true);

    for (let l = 0; l < nLayer; l++) {
      const p = `L${l}`;
      const stdAttn = 1 / Math.sqrt(nEmbd);
      const stdProj = (1 / Math.sqrt(nEmbd)) * residualScale;
      const stdFfnDown = (1 / Math.sqrt(ffnDim)) * residualScale;

      this.layers.push({
        ln1Gamma: this._register(`${p}.ln1.gamma`, [nEmbd], fillOnes, false),
        ln1Beta: this._register(`${p}.ln1.beta`, [nEmbd], fillZeros, false),
        wq: this._register(`${p}.attn.wq`, [nEmbd, nEmbd], fillNormal(stdAttn), true),
        bq: this._register(`${p}.attn.bq`, [nEmbd], fillZeros, false),
        wk: this._register(`${p}.attn.wk`, [nEmbd, nEmbd], fillNormal(stdAttn), true),
        bk: this._register(`${p}.attn.bk`, [nEmbd], fillZeros, false),
        wv: this._register(`${p}.attn.wv`, [nEmbd, nEmbd], fillNormal(stdAttn), true),
        bv: this._register(`${p}.attn.bv`, [nEmbd], fillZeros, false),
        wo: this._register(`${p}.attn.wo`, [nEmbd, nEmbd], fillNormal(stdProj), true),
        bo: this._register(`${p}.attn.bo`, [nEmbd], fillZeros, false),

        ln2Gamma: this._register(`${p}.ln2.gamma`, [nEmbd], fillOnes, false),
        ln2Beta: this._register(`${p}.ln2.beta`, [nEmbd], fillZeros, false),
        wFc1: this._register(`${p}.mlp.w1`, [nEmbd, ffnDim], fillNormal(stdAttn), true),
        bFc1: this._register(`${p}.mlp.b1`, [ffnDim], fillZeros, false),
        wFc2: this._register(`${p}.mlp.w2`, [ffnDim, nEmbd], fillNormal(stdFfnDown), true),
        bFc2: this._register(`${p}.mlp.b2`, [nEmbd], fillZeros, false),
      });
    }

    this.lnfGamma = this._register('lnf.gamma', [nEmbd], fillOnes, false);
    this.lnfBeta = this._register('lnf.beta', [nEmbd], fillZeros, false);
    this.wlm = this._register('wlm', [nEmbd, vocabSize], fillNormal(0.06), true);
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

  /** Establece la escala de cirugía para una cabeza (0 = silenciada, 1 = normal, >1 = amplificada). */
  setHeadScale(layerIdx, headIdx, scale) {
    if (this.headScales[layerIdx] && headIdx < this.headScales[layerIdx].length) {
      this.headScales[layerIdx][headIdx] = scale;
    }
  }

  resetHeadScales() {
    for (let l = 0; l < this.config.nLayer; l++) {
      for (let h = 0; h < this.config.nHead; h++) {
        this.headScales[l][h] = 1.0;
      }
    }
  }

  hasActiveSurgery() {
    for (let l = 0; l < this.config.nLayer; l++) {
      for (let h = 0; h < this.config.nHead; h++) {
        if (Math.abs(this.headScales[l][h] - 1.0) > 1e-9) return true;
      }
    }
    return false;
  }

  /**
   * Forward pass completo con captura transparente de cada tensor interno.
   * @param {number[]} tokenIds Secuencia de IDs (longitud 1..blockSize)
   * @param {{ headScales?: number[][] }} [options]
   */
  forward(tokenIds, options = {}) {
    const { blockSize, nLayer, nHead, nEmbd, ffnDim, headDim, vocabSize } = this.config;
    const T = Math.min(tokenIds.length, blockSize);
    if (T === 0) throw new Error('tokenIds debe contener al menos 1 token');

    const ids = tokenIds.slice(tokenIds.length - T);
    const scales = options.headScales ?? this.headScales;
    const invSqrtHeadDim = 1 / Math.sqrt(headDim);

    // 1. Embeddings (Token + Posición)
    const tokEmb = new Float64Array(T * nEmbd);
    const posEmb = new Float64Array(T * nEmbd);
    const x0 = new Float64Array(T * nEmbd);

    for (let t = 0; t < T; t++) {
      const tid = ids[t];
      const wteOff = tid * nEmbd;
      const wpeOff = t * nEmbd;
      const outOff = t * nEmbd;
      for (let d = 0; d < nEmbd; d++) {
        const te = this.wte.data[wteOff + d];
        const pe = this.wpe.data[wpeOff + d];
        tokEmb[outOff + d] = te;
        posEmb[outOff + d] = pe;
        x0[outOff + d] = te + pe;
      }
    }

    let x = x0;
    const layerTraces = [];

    // 2. Bloques Transformer
    for (let l = 0; l < nLayer; l++) {
      const layer = this.layers[l];
      const xIn = x;

      // Pre-LN1
      const ln1 = layerNormForward(xIn, layer.ln1Gamma.data, layer.ln1Beta.data, T, nEmbd);

      // Proyecciones Q, K, V
      const q = linearForward(ln1.out, layer.wq.data, layer.bq.data, T, nEmbd, nEmbd);
      const k = linearForward(ln1.out, layer.wk.data, layer.bk.data, T, nEmbd, nEmbd);
      const v = linearForward(ln1.out, layer.wv.data, layer.bv.data, T, nEmbd, nEmbd);

      // Atención causal multicabeza
      const scores = new Float64Array(nHead * T * T);
      const attn = new Float64Array(nHead * T * T);
      const ctx = new Float64Array(T * nEmbd);

      for (let h = 0; h < nHead; h++) {
        const hOff = h * headDim;
        const matOff = h * T * T;
        const hScale = scales[l]?.[h] ?? 1.0;

        for (let t = 0; t < T; t++) {
          const rowOff = matOff + t * T;
          const qRow = t * nEmbd + hOff;

          let maxScore = -Infinity;
          for (let s = 0; s <= t; s++) {
            const kRow = s * nEmbd + hOff;
            let dot = 0;
            for (let j = 0; j < headDim; j++) {
              dot += q[qRow + j] * k[kRow + j];
            }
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
          for (let s = 0; s <= t; s++) {
            attn[rowOff + s] *= invSum;
          }

          // Combinación ponderada de V (con escala de cirugía)
          const cRow = t * nEmbd + hOff;
          for (let s = 0; s <= t; s++) {
            const w = attn[rowOff + s] * hScale;
            if (w === 0) continue;
            const vRow = s * nEmbd + hOff;
            for (let j = 0; j < headDim; j++) {
              ctx[cRow + j] += w * v[vRow + j];
            }
          }
        }
      }

      // Proyección de salida + conexión residual
      const attnOut = linearForward(ctx, layer.wo.data, layer.bo.data, T, nEmbd, nEmbd);
      const postAttn = new Float64Array(T * nEmbd);
      for (let i = 0; i < postAttn.length; i++) {
        postAttn[i] = xIn[i] + attnOut[i];
      }

      // Pre-LN2 + MLP (Up -> GELU -> Down) + conexión residual
      const ln2 = layerNormForward(postAttn, layer.ln2Gamma.data, layer.ln2Beta.data, T, nEmbd);
      const mlpPre = linearForward(ln2.out, layer.wFc1.data, layer.bFc1.data, T, nEmbd, ffnDim);
      const mlpAct = new Float64Array(T * ffnDim);
      for (let i = 0; i < mlpPre.length; i++) {
        mlpAct[i] = gelu(mlpPre[i]);
      }
      const mlpOut = linearForward(mlpAct, layer.wFc2.data, layer.bFc2.data, T, ffnDim, nEmbd);
      const postMlp = new Float64Array(T * nEmbd);
      for (let i = 0; i < postMlp.length; i++) {
        postMlp[i] = postAttn[i] + mlpOut[i];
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
        headScales: scales[l] ? [...scales[l]] : Array(nHead).fill(1),
      });

      x = postMlp;
    }

    // 3. LayerNorm final y proyección al vocabulario
    const lnFinal = layerNormForward(x, this.lnfGamma.data, this.lnfBeta.data, T, nEmbd);
    const logits = linearForward(lnFinal.out, this.wlm.data, this.blm.data, T, nEmbd, vocabSize);

    // Probabilidades softmax por posición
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
   * Calcula la entropía cruzada media y acumula los gradientes analíticos exactos
   * para un ejemplo (inputIds -> targetIds).
   * @param {number[]} inputIds
   * @param {number[]} targetIds
   * @param {number} [lossScale=1] Factor de ponderación (e.g., 1 / batchSize)
   * @returns {{ loss: number, trace: ReturnType<MicroGPT['forward']> }}
   */
  forwardBackward(inputIds, targetIds, lossScale = 1) {
    const trace = this.forward(inputIds);
    const { T, probs, lnFinal, layers, ids } = trace;
    const { nLayer, nHead, nEmbd, ffnDim, headDim, vocabSize } = this.config;
    const invSqrtHeadDim = 1 / Math.sqrt(headDim);

    // 1. Pérdida de entropía cruzada y gradiente de logits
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

    // 2. Backward LM Head + LN final
    const dLnFinalOut = new Float64Array(T * nEmbd);
    linearBackward(
      dLogits,
      lnFinal.out,
      this.wlm.data,
      dLnFinalOut,
      this.wlm.grad,
      this.blm.grad,
      T,
      nEmbd,
      vocabSize
    );

    let dX = new Float64Array(T * nEmbd);
    layerNormBackward(
      dLnFinalOut,
      lnFinal.xhat,
      lnFinal.invStd,
      this.lnfGamma.data,
      dX,
      this.lnfGamma.grad,
      this.lnfBeta.grad,
      T,
      nEmbd
    );

    // 3. Backward de cada bloque Transformer en orden inverso
    for (let l = nLayer - 1; l >= 0; l--) {
      const layer = this.layers[l];
      const tr = layers[l];

      // Residual MLP: postMlp = postAttn + mlpOut
      const dPostAttn = new Float64Array(dX);
      const dMlpOut = dX;

      // MLP Down: mlpOut = mlpAct @ wFc2 + bFc2
      const dMlpAct = new Float64Array(T * ffnDim);
      linearBackward(
        dMlpOut,
        tr.mlpAct,
        layer.wFc2.data,
        dMlpAct,
        layer.wFc2.grad,
        layer.bFc2.grad,
        T,
        ffnDim,
        nEmbd
      );

      // GELU backward
      const dMlpPre = new Float64Array(T * ffnDim);
      for (let i = 0; i < dMlpPre.length; i++) {
        dMlpPre[i] = dMlpAct[i] * geluGrad(tr.mlpPre[i]);
      }

      // MLP Up: mlpPre = ln2.out @ wFc1 + bFc1
      const dLn2Out = new Float64Array(T * nEmbd);
      linearBackward(
        dMlpPre,
        tr.ln2.out,
        layer.wFc1.data,
        dLn2Out,
        layer.wFc1.grad,
        layer.bFc1.grad,
        T,
        nEmbd,
        ffnDim
      );

      // LN2 backward acumula en dPostAttn
      layerNormBackward(
        dLn2Out,
        tr.ln2.xhat,
        tr.ln2.invStd,
        layer.ln2Gamma.data,
        dPostAttn,
        layer.ln2Gamma.grad,
        layer.ln2Beta.grad,
        T,
        nEmbd
      );

      // Residual Atención: postAttn = xIn + attnOut
      const dXIn = new Float64Array(dPostAttn);
      const dAttnOut = dPostAttn;

      // Output projection: attnOut = ctx @ wo + bo
      const dCtx = new Float64Array(T * nEmbd);
      linearBackward(
        dAttnOut,
        tr.ctx,
        layer.wo.data,
        dCtx,
        layer.wo.grad,
        layer.bo.grad,
        T,
        nEmbd,
        nEmbd
      );

      // Multi-Head Causal Self-Attention backward
      const dQ = new Float64Array(T * nEmbd);
      const dK = new Float64Array(T * nEmbd);
      const dV = new Float64Array(T * nEmbd);

      for (let h = 0; h < nHead; h++) {
        const hOff = h * headDim;
        const matOff = h * T * T;
        const hScale = tr.headScales[h];
        if (hScale === 0) continue;

        for (let t = 0; t < T; t++) {
          const rowOff = matOff + t * T;
          const cRow = t * nEmbd + hOff;

          // dAttn[t, s] y dV[s]
          const dP = new Float64Array(t + 1);
          let dotP = 0;
          for (let s = 0; s <= t; s++) {
            const vRow = s * nEmbd + hOff;
            const p = tr.attn[rowOff + s];
            let accDp = 0;
            for (let j = 0; j < headDim; j++) {
              const dc = dCtx[cRow + j] * hScale;
              accDp += dc * tr.v[vRow + j];
              dV[vRow + j] += p * dc;
            }
            dP[s] = accDp;
            dotP += p * accDp;
          }

          // Softmax backward + Scaled dot-product backward
          const qRow = t * nEmbd + hOff;
          for (let s = 0; s <= t; s++) {
            const p = tr.attn[rowOff + s];
            const dScore = p * (dP[s] - dotP) * invSqrtHeadDim;
            const kRow = s * nEmbd + hOff;
            for (let j = 0; j < headDim; j++) {
              dQ[qRow + j] += dScore * tr.k[kRow + j];
              dK[kRow + j] += dScore * tr.q[qRow + j];
            }
          }
        }
      }

      // Q, K, V projections backward
      const dLn1Out = new Float64Array(T * nEmbd);
      linearBackward(dQ, tr.ln1.out, layer.wq.data, dLn1Out, layer.wq.grad, layer.bq.grad, T, nEmbd, nEmbd);
      linearBackward(dK, tr.ln1.out, layer.wk.data, dLn1Out, layer.wk.grad, layer.bk.grad, T, nEmbd, nEmbd);
      linearBackward(dV, tr.ln1.out, layer.wv.data, dLn1Out, layer.wv.grad, layer.bv.grad, T, nEmbd, nEmbd);

      // LN1 backward acumula en dXIn
      layerNormBackward(
        dLn1Out,
        tr.ln1.xhat,
        tr.ln1.invStd,
        layer.ln1Gamma.data,
        dXIn,
        layer.ln1Gamma.grad,
        layer.ln1Beta.grad,
        T,
        nEmbd
      );

      dX = dXIn;
    }

    // 4. Embeddings backward (W_te y W_pe)
    for (let t = 0; t < T; t++) {
      const tid = ids[t];
      const dOff = t * nEmbd;
      const wteOff = tid * nEmbd;
      const wpeOff = t * nEmbd;
      for (let d = 0; d < nEmbd; d++) {
        const g = dX[dOff + d];
        this.wte.grad[wteOff + d] += g;
        this.wpe.grad[wpeOff + d] += g;
      }
    }

    return { loss, trace };
  }

  /**
   * Evalúa la pérdida media sobre un lote de ejemplos sin modificar gradientes.
   * @param {{ input: number[], target: number[] }[]} batch
   */
  evaluateLoss(batch) {
    if (batch.length === 0) return 0;
    let total = 0;
    const { vocabSize } = this.config;
    for (const sample of batch) {
      const { T, probs } = this.forward(sample.input);
      let sampleLoss = 0;
      for (let t = 0; t < T; t++) {
        const p = Math.max(probs[t * vocabSize + sample.target[t]], 1e-15);
        sampleLoss -= Math.log(p);
      }
      total += sampleLoss / T;
    }
    return total / batch.length;
  }

  /**
   * Logit Lens: proyecta el vector del flujo residual en CADA etapa intermedia
   * a través de LN_final y W_lm para mostrar cómo cristaliza la predicción capa por capa.
   * @param {ReturnType<MicroGPT['forward']>} trace
   * @param {number} pos Índice de token a inspeccionar (0..T-1)
   * @param {{ temperature?: number, topK?: number, topN?: number }} [options]
   */
  computeLogitLens(trace, pos, { temperature = 1, topK = 0, topN = 5 } = {}) {
    const { nEmbd, vocabSize } = this.config;
    const t = Math.max(0, Math.min(pos, trace.T - 1));
    const stages = [
      { id: 'emb', label: 'Embedding', detail: 'W_te + W_pe', vec: trace.x0.subarray(t * nEmbd, (t + 1) * nEmbd) },
    ];

    trace.layers.forEach((tr, l) => {
      stages.push({
        id: `l${l}_attn`,
        label: `Capa ${l + 1} · Atención`,
        detail: 'Residual + Self-Attn',
        vec: tr.postAttn.subarray(t * nEmbd, (t + 1) * nEmbd),
      });
      stages.push({
        id: `l${l}_mlp`,
        label: `Capa ${l + 1} · MLP`,
        detail: 'Residual + GELU MLP',
        vec: tr.postMlp.subarray(t * nEmbd, (t + 1) * nEmbd),
      });
    });

    return stages.map((stage) => {
      const ln = layerNormForward(stage.vec, this.lnfGamma.data, this.lnfBeta.data, 1, nEmbd);
      const logits = linearForward(ln.out, this.wlm.data, this.blm.data, 1, nEmbd, vocabSize);
      const probs = softmax(logits, temperature, topK);

      const ranked = [];
      for (let v = 0; v < vocabSize; v++) {
        ranked.push({ id: v, prob: probs[v], logit: logits[v] });
      }
      ranked.sort((a, b) => b.prob - a.prob || b.logit - a.logit);

      return {
        id: stage.id,
        label: stage.label,
        detail: stage.detail,
        residualNorm: l2Norm(stage.vec),
        logits,
        probs,
        top: ranked.slice(0, topN),
      };
    });
  }

  /**
   * Muestrea el siguiente token a partir de una secuencia de contexto.
   * @param {number[]} contextIds
   * @param {{ temperature?: number, topK?: number, rng?: PRNG }} [options]
   */
  sampleNext(contextIds, { temperature = 0.8, topK = 8, rng = new PRNG(Date.now()) } = {}) {
    const trace = this.forward(contextIds);
    const { vocabSize } = this.config;
    const lastOff = (trace.T - 1) * vocabSize;
    const lastLogits = trace.logits.subarray(lastOff, lastOff + vocabSize);
    const probs = softmax(lastLogits, temperature, topK);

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
    return { tokenId: chosen, probs, logits: lastLogits, trace };
  }

  /** Serializa arquitectura y pesos (redondeo opcional para checkpoints compactos). */
  toJSON({ precision = 5 } = {}) {
    const factor = precision !== null ? 10 ** precision : null;
    const weights = {};
    for (const p of this.params) {
      const arr = new Array(p.data.length);
      for (let i = 0; i < p.data.length; i++) {
        arr[i] = factor ? Math.round(p.data[i] * factor) / factor : p.data[i];
      }
      weights[p.name] = arr;
    }
    return {
      config: { ...this.config },
      weights,
    };
  }

  /** Reconstruye un modelo a partir de un checkpoint JSON. */
  static fromJSON(data) {
    const model = new MicroGPT(data.config);
    for (const p of model.params) {
      const saved = data.weights[p.name];
      if (!saved || saved.length !== p.data.length) {
        throw new Error(`Peso faltante o incompatible en checkpoint: ${p.name}`);
      }
      p.data.set(saved);
    }
    return model;
  }
}
