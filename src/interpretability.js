/**
 * Motor de Interpretabilidad Mecanicista para Micro-GPT · Caja de Cristal:
 * - Logit Lens + curva de entropía de Shannon por capa
 * - Escáner ΔKL de cirugía sobre cabezas, capas Attn y capas MLP
 * - Rastreo Causal / Activation Patching (matriz Etapa × Posición + barras por cabeza)
 * - Generación paralela Original vs. Cirugía con misma semilla
 * - PCA 2D exacta mediante diagonalización de Jacobi sobre la covarianza de W_te
 */

import {
  createDefaultSurgery,
  layerNormForward,
  linearForward,
  softmax,
  l2Norm,
  entropyBits,
  klDivergenceBits,
} from './transformer.js';
import { PRNG } from './corpora.js';

/**
 * Logit Lens: proyecta cada etapa residual (Emb, L1·Attn, L1·MLP, ...) mediante LN_f · W_lm
 * y calcula además la entropía de Shannon H(p) en bits a lo largo de la profundidad.
 */
export function computeLogitLens(model, trace, pos, { temperature = 1, topK = 0, topN = 5 } = {}) {
  const { dModel, vocabSize } = model.config;
  const t = Math.max(0, Math.min(pos, trace.T - 1));

  const stages = [
    { id: 'emb', label: 'Embedding', short: 'Emb', vec: trace.x0.subarray(t * dModel, (t + 1) * dModel) },
  ];
  trace.layers.forEach((tr, l) => {
    stages.push({
      id: `l${l}_attn`,
      label: `Capa ${l + 1} · Atención`,
      short: `L${l + 1}·Attn`,
      vec: tr.postAttn.subarray(t * dModel, (t + 1) * dModel),
    });
    stages.push({
      id: `l${l}_mlp`,
      label: `Capa ${l + 1} · MLP`,
      short: `L${l + 1}·MLP`,
      vec: tr.postMlp.subarray(t * dModel, (t + 1) * dModel),
    });
  });

  return stages.map((st) => {
    const ln = layerNormForward(st.vec, model.lnfGamma.data, model.lnfBeta.data, 1, dModel);
    const logits = linearForward(ln.out, model.wlm.data, model.blm.data, 1, dModel, vocabSize);
    const probs = softmax(logits, temperature, topK);
    const entropy = entropyBits(probs);

    const ranked = [];
    for (let v = 0; v < vocabSize; v++) {
      ranked.push({ id: v, prob: probs[v], logit: logits[v] });
    }
    ranked.sort((a, b) => b.prob - a.prob || b.logit - a.logit);

    return {
      id: st.id,
      label: st.label,
      short: st.short,
      residualNorm: l2Norm(st.vec),
      entropy,
      logits,
      probs,
      top: ranked.slice(0, topN),
    };
  });
}

/**
 * Escáner sistemático ΔKL: mide cuánto cambia la distribución en `pos` al silenciar (0×)
 * cada cabeza (l, h), cada bloque de atención y cada bloque MLP por separado.
 */
export function scanSurgeryImpact(model, ids, pos, { temperature = 0.8, topK = 0 } = {}) {
  const { nLayers, nHeads, dFF, vocabSize } = model.config;
  const unit = createDefaultSurgery(nLayers, nHeads, dFF);
  const baseTrace = model.forward(ids, { surgery: unit });
  const t = Math.max(0, Math.min(pos, baseTrace.T - 1));
  const off = t * vocabSize;
  const baseProbs = softmax(baseTrace.logits.subarray(off, off + vocabSize), temperature, topK);

  let baseTopId = 0;
  for (let v = 1; v < vocabSize; v++) {
    if (baseProbs[v] > baseProbs[baseTopId]) baseTopId = v;
  }

  const measure = (label, kind, layer, head, mutator) => {
    const s = createDefaultSurgery(nLayers, nHeads, dFF);
    mutator(s);
    const abTrace = model.forward(ids, { surgery: s });
    const abProbs = softmax(abTrace.logits.subarray(off, off + vocabSize), temperature, topK);
    const kl = klDivergenceBits(abProbs, baseProbs);
    let topId = 0;
    for (let v = 1; v < vocabSize; v++) {
      if (abProbs[v] > abProbs[topId]) topId = v;
    }
    return {
      label,
      kind,
      layer,
      head,
      kl,
      baseTopId,
      topId,
      topChanged: topId !== baseTopId,
      probDrop: baseProbs[baseTopId] - abProbs[baseTopId],
    };
  };

  const heads = [];
  const blocks = [];
  for (let l = 0; l < nLayers; l++) {
    for (let h = 0; h < nHeads; h++) {
      heads.push(
        measure(`L${l + 1}·H${h + 1}`, 'head', l, h, (s) => {
          s.headScales[l][h] = 0;
        })
      );
    }
    blocks.push(
      measure(`L${l + 1}·Attn`, 'attn', l, -1, (s) => {
        s.layerAttnScale[l] = 0;
      })
    );
    blocks.push(
      measure(`L${l + 1}·MLP`, 'mlp', l, -1, (s) => {
        s.layerMlpScale[l] = 0;
      })
    );
  }

  heads.sort((a, b) => b.kl - a.kl);
  return { baseTopId, baseProbs, heads, blocks };
}

/**
 * Rastreo Causal (Activation Patching):
 * 1) Ejecuta un prompt limpio (cleanIds) y un prompt corrupto (corruptIds).
 * 2) Mide la brecha de logit Δ = logit(target) - logit(foil) en el último token.
 * 3) Restaura cada vector limpio en (etapa, posición) dentro del paso corrupto para
 *    localizar exactamente dónde viaja la información causal.
 * 4) Restaura también cada cabeza individual (l, h) para cuantificar su rol en el circuito.
 */
export function runCausalTracing(model, cleanIds, corruptIds, targetId, foilId) {
  const { nLayers, nHeads, dModel, headDim, dFF, vocabSize } = model.config;
  const unit = createDefaultSurgery(nLayers, nHeads, dFF);

  const cleanTrace = model.forward(cleanIds, { surgery: unit });
  const corruptTrace = model.forward(corruptIds, { surgery: unit });

  const lastCleanOff = (cleanTrace.T - 1) * vocabSize;
  const lastCorruptOff = (corruptTrace.T - 1) * vocabSize;

  const cleanDiff =
    cleanTrace.logits[lastCleanOff + targetId] - cleanTrace.logits[lastCleanOff + foilId];
  const corruptDiff =
    corruptTrace.logits[lastCorruptOff + targetId] - corruptTrace.logits[lastCorruptOff + foilId];

  const denom = cleanDiff - corruptDiff;
  const recoveryOf = (patchedTrace) => {
    const off = (patchedTrace.T - 1) * vocabSize;
    const diff = patchedTrace.logits[off + targetId] - patchedTrace.logits[off + foilId];
    const rawDelta = diff - corruptDiff;
    const ratio = Math.abs(denom) > 1e-6 ? rawDelta / denom : 0;
    return { diff, rawDelta, recovery: Math.max(-0.5, Math.min(1.5, ratio)) };
  };

  // Alinear posiciones si las secuencias tienen longitudes ligeramente distintas
  const T = Math.min(cleanTrace.T, corruptTrace.T);
  const cleanShift = cleanTrace.T - T;
  const corruptShift = corruptTrace.T - T;

  const stages = [{ id: 'emb', label: 'Emb', getArr: (tr) => tr.x0 }];
  for (let l = 0; l < nLayers; l++) {
    stages.push({ id: `l${l}_attn`, label: `L${l + 1}·Attn`, getArr: (tr) => tr.layers[l].postAttn });
    stages.push({ id: `l${l}_mlp`, label: `L${l + 1}·MLP`, getArr: (tr) => tr.layers[l].postMlp });
  }

  // Matriz Etapa × Posición
  const matrix = stages.map((st) => {
    const cleanArr = st.getArr(cleanTrace);
    const row = [];
    for (let p = 0; p < T; p++) {
      const cPos = p + cleanShift;
      const xPos = p + corruptShift;
      const vec = cleanArr.subarray(cPos * dModel, (cPos + 1) * dModel);
      const patched = model.forward(corruptIds, {
        surgery: unit,
        patch: { kind: 'resid', stageId: st.id, pos: xPos, vector: vec },
      });
      const res = recoveryOf(patched);
      row.push({ pos: xPos, cleanPos: cPos, ...res });
    }
    return { stageId: st.id, label: st.label, cells: row };
  });

  // Restauración por cabeza individual (todas las posiciones alineadas de esa cabeza)
  const headEffects = [];
  for (let l = 0; l < nLayers; l++) {
    const cleanCtx = cleanTrace.layers[l].ctx;
    for (let h = 0; h < nHeads; h++) {
      const hOff = h * headDim;
      const headSeq = new Float64Array(corruptTrace.T * headDim);
      // Copiar salida corrupta como base y sustituir el rango alineado con la cabeza limpia
      const corruptCtx = corruptTrace.layers[l].ctx;
      for (let t = 0; t < corruptTrace.T; t++) {
        for (let j = 0; j < headDim; j++) {
          headSeq[t * headDim + j] = corruptCtx[t * dModel + hOff + j];
        }
      }
      for (let p = 0; p < T; p++) {
        const cPos = p + cleanShift;
        const xPos = p + corruptShift;
        for (let j = 0; j < headDim; j++) {
          headSeq[xPos * headDim + j] = cleanCtx[cPos * dModel + hOff + j];
        }
      }
      const patched = model.forward(corruptIds, {
        surgery: unit,
        patch: { kind: 'head', layer: l, head: h, vector: headSeq },
      });
      const res = recoveryOf(patched);
      headEffects.push({
        layer: l,
        head: h,
        label: `L${l + 1}·H${h + 1}`,
        ...res,
      });
    }
  }

  return {
    T,
    cleanIds: cleanTrace.ids,
    corruptIds: corruptTrace.ids,
    cleanShift,
    corruptShift,
    targetId,
    foilId,
    cleanDiff,
    corruptDiff,
    cleanProbs: {
      target: cleanTrace.probs[lastCleanOff + targetId],
      foil: cleanTrace.probs[lastCleanOff + foilId],
    },
    corruptProbs: {
      target: corruptTrace.probs[lastCorruptOff + targetId],
      foil: corruptTrace.probs[lastCorruptOff + foilId],
    },
    matrix,
    headEffects,
  };
}

/**
 * Generación paralela Original vs. Cirugía con la misma semilla PRNG para contrastar
 * exactamente dónde divergen las salidas tras silenciar/amplificar componentes.
 */
export function compareParallelGeneration(
  model,
  contextIds,
  { maxTokens = 14, temperature = 0.65, topK = 8, seed = 2026, eosId = 2 } = {}
) {
  const { nLayers, nHeads, dFF } = model.config;
  const unit = createDefaultSurgery(nLayers, nHeads, dFF);

  const runWith = (surgery) => {
    const rng = new PRNG(seed);
    const seq = [...contextIds];
    const generated = [];
    for (let i = 0; i < maxTokens; i++) {
      const { tokenId, probs } = model.sampleNext(seq, { temperature, topK, rng, surgery });
      generated.push({ tokenId, prob: probs[tokenId] });
      seq.push(tokenId);
      if (tokenId === eosId) break;
    }
    return generated;
  };

  const original = runWith(unit);
  const edited = runWith(model.surgery);
  let firstDiff = -1;
  const maxLen = Math.max(original.length, edited.length);
  for (let i = 0; i < maxLen; i++) {
    if (original[i]?.tokenId !== edited[i]?.tokenId) {
      firstDiff = i;
      break;
    }
  }
  return { original, edited, firstDiff };
}

/**
 * PCA 2D exacta sobre una matriz [N, D] usando rotaciones cíclicas de Jacobi
 * sobre la matriz de covarianza simétrica C = (1/N) X^T X.
 * Garantiza autovalores y autovectores exactos sin dependencias externas.
 */
export function computeExactPCA2D(matrix, N, D) {
  if (N === 0 || D === 0) return { points: [], explained: [0, 0] };

  // 1. Centrar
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

  // 2. Covarianza simétrica D x D
  const A = new Float64Array(D * D);
  const invN = 1 / Math.max(N, 1);
  for (let i = 0; i < N; i++) {
    const off = i * D;
    for (let a = 0; a < D; a++) {
      const va = centered[off + a];
      for (let b = a; b < D; b++) A[a * D + b] += va * centered[off + b];
    }
  }
  let totalVar = 0;
  for (let a = 0; a < D; a++) {
    for (let b = a; b < D; b++) {
      const v = A[a * D + b] * invN;
      A[a * D + b] = v;
      A[b * D + a] = v;
    }
    totalVar += A[a * D + a];
  }

  // 3. Diagonalización exacta de Jacobi (A = V diag(lambda) V^T)
  const V = new Float64Array(D * D);
  for (let i = 0; i < D; i++) V[i * D + i] = 1;

  const maxSweeps = 18;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < D - 1; p++) {
      for (let q = p + 1; q < D; q++) {
        const apq = A[p * D + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-12) continue;

        const app = A[p * D + p];
        const aqq = A[q * D + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        A[p * D + p] = app - t * apq;
        A[q * D + q] = aqq + t * apq;
        A[p * D + q] = 0;
        A[q * D + p] = 0;

        for (let r = 0; r < D; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * D + p];
          const arq = A[r * D + q];
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          A[r * D + p] = nrp;
          A[p * D + r] = nrp;
          A[r * D + q] = nrq;
          A[q * D + r] = nrq;
        }

        for (let r = 0; r < D; r++) {
          const vrp = V[r * D + p];
          const vrq = V[r * D + q];
          V[r * D + p] = c * vrp - s * vrq;
          V[r * D + q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOff < 1e-11) break;
  }

  // 4. Ordenar autovalores de mayor a menor y fijar orientación determinista de signo
  const eigs = Array.from({ length: D }, (_, idx) => ({
    idx,
    val: Math.max(0, A[idx * D + idx]),
  })).sort((a, b) => b.val - a.val);

  const extractVec = (col) => {
    const vec = new Float64Array(D);
    let maxIdx = 0;
    let maxAbs = -1;
    for (let r = 0; r < D; r++) {
      const val = V[r * D + col];
      vec[r] = val;
      if (Math.abs(val) > maxAbs) {
        maxAbs = Math.abs(val);
        maxIdx = r;
      }
    }
    if (vec[maxIdx] < 0) {
      for (let r = 0; r < D; r++) vec[r] = -vec[r];
    }
    return vec;
  };

  const pc1 = extractVec(eigs[0].idx);
  const pc2 = D > 1 ? extractVec(eigs[1].idx) : new Float64Array(D);

  const rawX = new Float64Array(N);
  const rawY = new Float64Array(N);
  let maxExtent = 1e-6;
  for (let i = 0; i < N; i++) {
    const off = i * D;
    let px = 0;
    let py = 0;
    for (let j = 0; j < D; j++) {
      const v = centered[off + j];
      px += v * pc1[j];
      py += v * pc2[j];
    }
    rawX[i] = px;
    rawY[i] = py;
    maxExtent = Math.max(maxExtent, Math.abs(px), Math.abs(py));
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
      Math.min(1, eigs[0].val / denom),
      D > 1 ? Math.min(1, eigs[1].val / denom) : 0,
    ],
  };
}

export function cosineNearestNeighbors(model, tokenId, k = 5) {
  const { vocabSize, dModel } = model.config;
  const wte = model.wte.data;
  const tOff = tokenId * dModel;
  let tNorm = 0;
  for (let d = 0; d < dModel; d++) tNorm += wte[tOff + d] ** 2;
  tNorm = Math.sqrt(tNorm) || 1;

  const sims = [];
  for (let v = 0; v < vocabSize; v++) {
    if (v === tokenId) continue;
    const vOff = v * dModel;
    let dot = 0;
    let vNorm = 0;
    for (let d = 0; d < dModel; d++) {
      dot += wte[tOff + d] * wte[vOff + d];
      vNorm += wte[vOff + d] ** 2;
    }
    vNorm = Math.sqrt(vNorm) || 1;
    sims.push({ id: v, sim: dot / (tNorm * vNorm) });
  }
  sims.sort((a, b) => b.sim - a.sim);
  return sims.slice(0, k);
}
