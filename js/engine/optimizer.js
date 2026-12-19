/**
 * Optimizador AdamW con recorte de norma global de gradientes (gradient clipping)
 * y seguimiento de pasos para aprendizaje estable en el navegador.
 */

export class AdamW {
  /**
   * @param {Array<{ data: Float64Array, grad: Float64Array, decay: boolean }>} params
   * @param {{ lr?: number, beta1?: number, beta2?: number, eps?: number, weightDecay?: number, maxGradNorm?: number }} [options]
   */
  constructor(
    params,
    {
      lr = 0.008,
      beta1 = 0.9,
      beta2 = 0.99,
      eps = 1e-8,
      weightDecay = 0.01,
      maxGradNorm = 1.0,
    } = {}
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

  /** Ejecuta un paso AdamW y devuelve la norma L2 global del gradiente previa al recorte. */
  step(lrOverride = null) {
    this.stepCount += 1;
    const lr = lrOverride ?? this.lr;

    // 1. Norma global del gradiente y clipping
    let normSq = 0;
    for (const p of this.params) {
      const g = p.grad;
      for (let i = 0; i < g.length; i++) normSq += g[i] * g[i];
    }
    const gradNorm = Math.sqrt(normSq);
    const clipScale =
      this.maxGradNorm > 0 && gradNorm > this.maxGradNorm
        ? this.maxGradNorm / (gradNorm + 1e-12)
        : 1.0;

    // 2. Actualización AdamW desacoplada
    const bc1 = 1 - this.beta1 ** this.stepCount;
    const bc2 = 1 - this.beta2 ** this.stepCount;
    const oneMinusB1 = 1 - this.beta1;
    const oneMinusB2 = 1 - this.beta2;

    for (let idx = 0; idx < this.params.length; idx++) {
      const p = this.params[idx];
      const data = p.data;
      const grad = p.grad;
      const m = this.m[idx];
      const v = this.v[idx];
      const decayFactor = p.decay ? 1 - lr * this.weightDecay : 1;

      for (let i = 0; i < data.length; i++) {
        const g = grad[i] * clipScale;
        const mi = this.beta1 * m[i] + oneMinusB1 * g;
        const vi = this.beta2 * v[i] + oneMinusB2 * g * g;
        m[i] = mi;
        v[i] = vi;

        const mHat = mi / bc1;
        const vHat = vi / bc2;
        data[i] = data[i] * decayFactor - (lr * mHat) / (Math.sqrt(vHat) + this.eps);
      }
    }

    return { gradNorm, clipped: clipScale < 1 };
  }
}
