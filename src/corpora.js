/**
 * Corpora estructurados para los 3 presets principales de Micro-GPT · Caja de Cristal:
 *   1. codigo-js  — Micro-Coder JS (copia de variables y Rastreo Causal `total vs valor`)
 *   2. prosa-es   — Prosa y tercetos en español (Rastreo Causal `biblioteca del norte vs sur`)
 *   3. codigo-py  — Micro-Python (copia de variables y cirugía ΔKL)
 */

import { BPETokenizer } from './bpe.js';

function buildJsCorpus() {
  const vars = [
    ['total', 'valor'],
    ['precio', 'monto'],
    ['suma', 'saldo'],
    ['indice', 'paso'],
    ['limite', 'rango'],
    ['radio', 'area'],
  ];
  const ops = ['+ 1', '+ 2', '+ 5', '* 2', '* 3', '- 1'];
  const nums = [2, 3, 4, 5, 8, 10, 12, 15, 20];
  const lines = [];

  for (const [v1, v2] of vars) {
    for (let i = 0; i < nums.length; i++) {
      const n = nums[i];
      const op = ops[i % ops.length];
      lines.push(`const ${v1} = ${n};\nreturn ${v1};`);
      lines.push(`const ${v2} = ${n};\nreturn ${v2};`);
      lines.push(`let ${v1} = ${n};\nreturn ${v1} ${op};`);
      lines.push(`let ${v2} = ${n};\nreturn ${v2} ${op};`);
      lines.push(`function calc(${v1}) {\n  return ${v1} ${op};\n}`);
      lines.push(`function calc(${v2}) {\n  return ${v2} ${op};\n}`);
    }
    lines.push(`function sumar(${v1}, ${v2}) {\n  const res = ${v1} + ${v2};\n  return res;\n}`);
    lines.push(`function mayor(${v1}, ${v2}) {\n  return ${v1} > ${v2} ? ${v1} : ${v2};\n}`);
  }

  for (const n of [4, 6, 8, 10, 12, 14, 16, 18, 20]) {
    lines.push(`const total = ${n};\nreturn total;`);
    lines.push(`const valor = ${n};\nreturn valor;`);
    lines.push(`const total = ${n};\nreturn total + 1;`);
    lines.push(`const valor = ${n};\nreturn valor + 1;`);
  }
  return lines;
}

function buildProsaEsCorpus() {
  const lines = [];
  const norteScenes = [
    'en la biblioteca del norte duerme el mapa de nieve y pino.',
    'en la biblioteca del norte brilla el mapa de nieve y cristal.',
    'en la biblioteca del norte guardan libros de nieve y hielo.',
    'en la biblioteca del norte suena el viento frio del alba.',
    'hacia la biblioteca del norte camina el reloj de nieve.',
    'desde la biblioteca del norte llega un viento de nieve y sal.',
    'en el torreón del norte reposa la nieve sobre el cristal.',
    'en la plaza del norte cae la nieve con luz serena.',
  ];
  const surScenes = [
    'en la biblioteca del sur arde el mapa de arena y sol.',
    'en la biblioteca del sur brilla el mapa de arena y coral.',
    'en la biblioteca del sur guardan libros de arena y sal.',
    'en la biblioteca del sur suena el viento calido del mar.',
    'hacia la biblioteca del sur camina el reloj de arena.',
    'desde la biblioteca del sur llega un viento de arena y sol.',
    'en el torreón del sur reposa la arena bajo el sol.',
    'en la plaza del sur brilla la arena con luz dorada.',
  ];

  const tercetos = [
    'bajo la luna clara,\nel agua busca el puerto,\nla brisa trae calma.',
    'sobre la piedra antigua,\nel sol despierta el eco,\nla sombra se retira.',
    'junto al reloj de arena,\nla tarde pinta el cielo,\nel mar guarda silencio.',
    'desde el jardin de invierno,\nla nieve cubre el muro,\nel alba enciende vidrio.',
    'en el umbral del bosque,\nel rio canta lento,\nla hoja cae al suelo.',
    'entre la niebla suave,\nel faro mira el norte,\nel barco sigue firme.',
    'cerca del patio abierto,\nla lluvia toca el vidrio,\nel viento mueve ramas.',
    'sobre el canal tranquilo,\nla luz dibuja puentes,\nla noche llega pronto.',
  ];

  // Repetir con variaciones controladas para que la asociación norte->nieve / sur->arena cristalice limpia
  for (let r = 0; r < 4; r++) {
    lines.push(...norteScenes, ...surScenes, ...tercetos);
  }

  const subjects = ['el viento', 'la brisa', 'el rio', 'la luz', 'el alba', 'la luna'];
  const placesNorte = ['en la biblioteca del norte', 'en el mirador del norte', 'en el archivo del norte'];
  const placesSur = ['en la biblioteca del sur', 'en el mirador del sur', 'en el archivo del sur'];
  for (const s of subjects) {
    for (const p of placesNorte) {
      lines.push(`${p} ${s} trae olor a nieve y cristal.`);
    }
    for (const p of placesSur) {
      lines.push(`${p} ${s} trae olor a arena y sol.`);
    }
  }
  return lines;
}

function buildPythonCorpus() {
  const vars = [
    ['datos', 'items'],
    ['total', 'valor'],
    ['texto', 'linea'],
    ['clave', 'indice'],
    ['lista', 'serie'],
    ['precio', 'costo'],
    ['ancho', 'alto'],
  ];
  const ops = ['+ 1', '+ 2', '* 2', '* 3', '- 1'];
  const lines = [];

  for (const [v1, v2] of vars) {
    for (const op of ops) {
      lines.push(`def procesar(${v1}):\n    return ${v1} ${op}`);
      lines.push(`def procesar(${v2}):\n    return ${v2} ${op}`);
      lines.push(`def obtener(${v1}):\n    res = ${v1}\n    return res`);
      lines.push(`def obtener(${v2}):\n    res = ${v2}\n    return res`);
    }
    lines.push(`def combinar(${v1}, ${v2}):\n    return ${v1} + ${v2}`);
    lines.push(`def primero(${v1}, ${v2}):\n    return ${v1}`);
    lines.push(`def segundo(${v1}, ${v2}):\n    return ${v2}`);
    lines.push(`def copiar(${v1}):\n    copia = ${v1}\n    return copia`);
    lines.push(`def copiar(${v2}):\n    copia = ${v2}\n    return copia`);
  }

  for (const n of [1, 2, 3, 4, 5, 8, 10]) {
    lines.push(`def sumar(total):\n    return total + ${n}`);
    lines.push(`def sumar(valor):\n    return valor + ${n}`);
    lines.push(`def escalar(datos):\n    return datos * ${n}`);
    lines.push(`def escalar(items):\n    return items * ${n}`);
  }
  return lines;
}

export const PRESET_CORPORA = {
  'codigo-js': {
    id: 'codigo-js',
    nameEs: 'Micro-Coder JS',
    nameEn: 'Micro-Coder JS',
    descEs: 'Funciones y declaraciones JavaScript que entrenan cabezas de copia de variables (`total` vs `valor`).',
    descEn: 'JavaScript functions and declarations training variable-copying induction heads (`total` vs `valor`).',
    defaultPrompt: 'const total = 10;\nreturn',
    causalPair: {
      labelEs: 'Copia de variable: total vs valor',
      labelEn: 'Variable copy: total vs valor',
      cleanPrompt: 'const total = 10;\nreturn',
      corruptPrompt: 'const valor = 10;\nreturn',
      targetToken: ' total',
      foilToken: ' valor',
    },
    targetVocabSize: 96,
    lines: buildJsCorpus(),
  },
  'prosa-es': {
    id: 'prosa-es',
    nameEs: 'Prosa y Tercetos ES',
    nameEn: 'Spanish Prose & Tercets',
    descEs: 'Prosa breve y tercetos en español con asociaciones espaciales nítidas (`biblioteca del norte` → nieve vs `sur` → arena).',
    descEn: 'Short Spanish prose and tercets with crisp spatial associations (`biblioteca del norte` → nieve vs `sur` → arena).',
    defaultPrompt: 'en la biblioteca del norte duerme el mapa de',
    causalPair: {
      labelEs: 'Asociación semántica: norte (nieve) vs sur (arena)',
      labelEn: 'Semantic association: norte (nieve) vs sur (arena)',
      cleanPrompt: 'en la biblioteca del norte duerme el mapa de',
      corruptPrompt: 'en la biblioteca del sur duerme el mapa de',
      targetToken: ' nieve',
      foilToken: ' arena',
    },
    targetVocabSize: 112,
    lines: buildProsaEsCorpus(),
  },
  'codigo-py': {
    id: 'codigo-py',
    nameEs: 'Micro-Python',
    nameEn: 'Micro-Python',
    descEs: 'Funciones limpias de Python con indentación de 4 espacios, copia de parámetros y cirugía ΔKL.',
    descEn: 'Clean Python functions with 4-space indentation, parameter copying, and ΔKL surgery.',
    defaultPrompt: 'def procesar(datos):\n    return ',
    causalPair: {
      labelEs: 'Parámetro Python: datos vs items',
      labelEn: 'Python parameter: datos vs items',
      cleanPrompt: 'def procesar(datos):\n    return ',
      corruptPrompt: 'def procesar(items):\n    return ',
      targetToken: 'datos',
      foilToken: 'items',
    },
    targetVocabSize: 96,
    lines: buildPythonCorpus(),
  },
};

export class PRNG {
  constructor(seed = 1337) {
    this.state = (seed >>> 0) || 1;
    this._spare = null;
  }

  next() {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  nextInt(max) {
    return Math.floor(this.next() * max);
  }

  normal(std = 1) {
    if (this._spare !== null) {
      const val = this._spare;
      this._spare = null;
      return val * std;
    }
    let u = 0;
    while (u <= 1e-12) u = this.next();
    const v = this.next();
    const r = Math.sqrt(-2 * Math.log(u));
    const theta = 2 * Math.PI * v;
    this._spare = r * Math.sin(theta);
    return r * Math.cos(theta) * std;
  }
}

export class TextDataset {
  /**
   * @param {string[] | string} source
   * @param {{ blockSize?: number, targetVocabSize?: number, tokenizer?: BPETokenizer, seed?: number }} [options]
   */
  constructor(source, { blockSize = 48, targetVocabSize = 96, tokenizer = null, seed = 2026 } = {}) {
    const rawLines = Array.isArray(source)
      ? source
      : source
          .split(/\n{2,}/)
          .map((s) => s.trim())
          .filter(Boolean);

    this.lines = rawLines.length ? rawLines : ['const total = 10;\nreturn total;'];
    this.blockSize = blockSize;
    this.tokenizer = tokenizer ?? BPETokenizer.train(this.lines, { targetVocabSize });

    const examples = [];
    for (const line of this.lines) {
      const ids = this.tokenizer.encode(line, { addBos: true, addEos: true });
      if (ids.length < 2) continue;
      if (ids.length - 1 <= blockSize) {
        examples.push({ input: ids.slice(0, ids.length - 1), target: ids.slice(1) });
      } else {
        const stride = Math.max(1, Math.floor(blockSize / 2));
        for (let start = 0; start < ids.length - 1; start += stride) {
          const end = Math.min(start + blockSize, ids.length - 1);
          examples.push({
            input: ids.slice(start, end),
            target: ids.slice(start + 1, end + 1),
          });
          if (end === ids.length - 1) break;
        }
      }
    }

    const rng = new PRNG(seed);
    const shuffled = [...examples];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = rng.nextInt(i + 1);
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }

    const valCount = shuffled.length >= 8 ? Math.max(4, Math.floor(shuffled.length * 0.14)) : 0;
    this.val = shuffled.slice(0, valCount);
    this.train = shuffled.slice(valCount);
    if (!this.train.length) this.train = shuffled;
    if (!this.val.length) this.val = this.train.slice(0, Math.min(6, this.train.length));
  }

  sampleBatch(batchSize, rng, split = 'train') {
    const pool = split === 'val' ? this.val : this.train;
    const out = [];
    for (let i = 0; i < batchSize; i++) {
      out.push(pool[rng.nextInt(pool.length)]);
    }
    return out;
  }
}
