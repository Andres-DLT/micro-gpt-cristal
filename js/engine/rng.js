/**
 * Generador pseudoaleatorio determinista (Mulberry32) y utilidades de muestreo.
 * Garantiza inicialización, entrenamiento y generación 100 % reproducibles.
 */

export class PRNG {
  /**
   * @param {number} seed Entero de 32 bits sin signo
   */
  constructor(seed = 1337) {
    this.state = (seed >>> 0) || 1;
    this._spare = null;
  }

  /** Devuelve un número uniforme en [0, 1). */
  next() {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Devuelve un entero en [0, max). */
  nextInt(max) {
    return Math.floor(this.next() * max);
  }

  /** Devuelve una muestra Normal(0, std) vía Box-Muller. */
  normal(std = 1) {
    if (this._spare !== null) {
      const val = this._spare;
      this._spare = null;
      return val * std;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = this.next();
    v = this.next();
    const r = Math.sqrt(-2.0 * Math.log(u));
    const theta = 2.0 * Math.PI * v;
    this._spare = r * Math.sin(theta);
    return r * Math.cos(theta) * std;
  }

  /** Clona el estado actual del generador. */
  clone() {
    const copy = new PRNG(1);
    copy.state = this.state;
    copy._spare = this._spare;
    return copy;
  }
}
