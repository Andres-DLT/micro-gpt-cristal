/**
 * Utilidades de normalización y análisis de vocabulario para "Prueba tu propio texto".
 * Respeta el vocabulario BPE exacto del modelo activo sin modificar src/bpe.js ni los pesos:
 *   - Mantiene sin cambios todos los caracteres soportados nativamente.
 *   - Normaliza con suavidad mayúsculas, tildes/diacríticos y puntuación tipográfica si el
 *     carácter equivalente sí existe en el vocabulario.
 *   - Identifica y resalta caracteres no soportados en lugar de descartarlos en silencio o fallar.
 */

export const PRESET_QUICK_PROMPTS = {
  'codigo-js': [
    { labelEs: 'Variable valor', labelEn: 'Variable valor', text: 'const valor = 12;\nreturn' },
    { labelEs: 'Suma con let', labelEn: 'Sum with let', text: 'let suma = 8;\nreturn' },
    { labelEs: 'Función calc', labelEn: 'Function calc', text: 'function calc(radio) {\n  return' },
  ],
  'prosa-es': [
    {
      labelEs: 'Biblioteca del sur',
      labelEn: 'South library',
      text: 'en la biblioteca del sur arde el mapa de',
    },
    {
      labelEs: 'Terceto lunar',
      labelEn: 'Lunar tercet',
      text: 'bajo la luna clara,\nel agua busca',
    },
    {
      labelEs: 'Mirador del norte',
      labelEn: 'North lookout',
      text: 'en el mirador del norte el viento trae olor a',
    },
  ],
  'codigo-py': [
    { labelEs: 'Parámetro items', labelEn: 'Param items', text: 'def procesar(items):\n    return ' },
    { labelEs: 'Sumar valor', labelEn: 'Add valor', text: 'def sumar(valor):\n    return ' },
    { labelEs: 'Combinar ancho', labelEn: 'Combine ancho', text: 'def combinar(ancho, alto):\n    return ' },
  ],
};

const PUNCT_FOLD = {
  '\u2018': "'",
  '\u2019': "'",
  '\u201C': '"',
  '\u201D': '"',
  '\u2013': '-',
  '\u2014': '-',
  '\u00A0': ' ',
};

/**
 * Extrae los caracteres base de longitud 1 que existen en el vocabulario del tokenizador.
 * @param {{ vocab: string[] }} tokenizer
 * @returns {string[]}
 */
export function getSupportedChars(tokenizer) {
  if (!tokenizer || !Array.isArray(tokenizer.vocab)) return [];
  const chars = [];
  for (let i = 3; i < tokenizer.vocab.length; i++) {
    const tok = tokenizer.vocab[i];
    if (Array.from(tok).length === 1) chars.push(tok);
  }
  return chars;
}

/**
 * Formatea un resumen legible del alfabeto permitido por el tokenizador activo.
 * @param {{ vocab: string[] }} tokenizer
 * @returns {string}
 */
export function formatAllowedChars(tokenizer) {
  const chars = getSupportedChars(tokenizer);
  const letters = [];
  const digits = [];
  const symbols = [];
  let hasSpace = false;
  let hasNewline = false;

  for (const ch of chars) {
    if (ch === ' ') hasSpace = true;
    else if (ch === '\n') hasNewline = true;
    else if (/^[0-9]$/.test(ch)) digits.push(ch);
    else if (/^[a-zA-ZÀ-ÿ]$/.test(ch)) letters.push(ch);
    else symbols.push(ch);
  }

  const parts = [];
  if (letters.length) parts.push(letters.join(''));
  if (digits.length) parts.push(digits.join(''));
  if (symbols.length) parts.push(symbols.join(' '));
  if (hasSpace) parts.push('␣');
  if (hasNewline) parts.push('↵');
  return parts.join('  ·  ');
}

function tryMapChar(ch, stoi) {
  if (stoi.has(ch)) return { mapped: ch, kind: 'ok' };

  if (ch === '\t') {
    if (stoi.has(' ')) return { mapped: '  ', kind: 'normalized' };
  }

  const folded = PUNCT_FOLD[ch];
  if (folded && stoi.has(folded)) return { mapped: folded, kind: 'normalized' };

  const lower = ch.toLowerCase();
  if (lower !== ch && stoi.has(lower)) return { mapped: lower, kind: 'normalized' };

  const stripped = ch.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  if (stripped && stripped !== ch) {
    if (stoi.has(stripped)) return { mapped: stripped, kind: 'normalized' };
    const strippedLower = stripped.toLowerCase();
    if (stoi.has(strippedLower)) return { mapped: strippedLower, kind: 'normalized' };
  }

  return { mapped: '', kind: 'unsupported' };
}

/**
 * Normaliza un texto arbitrario respetando el vocabulario exacto del tokenizador.
 * Devuelve el texto normalizado, la lista de cambios aplicados, los caracteres no soportados
 * y segmentos detallados para resaltar en la interfaz.
 *
 * @param {string} rawText
 * @param {{ stoi: Map<string, number> }} tokenizer
 */
export function normalizePromptForTokenizer(rawText, tokenizer) {
  const raw = String(rawText ?? '').replace(/\r\n?/g, '\n');
  if (!tokenizer || !tokenizer.stoi) {
    return {
      raw,
      normalized: raw,
      normalizations: [],
      unsupportedChars: [],
      segments: raw ? [{ text: raw, kind: 'ok' }] : [],
      hasNormalizations: false,
      hasUnsupported: false,
    };
  }

  const stoi = tokenizer.stoi;
  const outChars = [];
  const normMap = new Map();
  const unsupportedSet = new Set();
  const segments = [];

  const pushSeg = (text, kind, mappedTo) => {
    const prev = segments[segments.length - 1];
    if (prev && prev.kind === kind && prev.mappedTo === mappedTo) {
      prev.text += text;
    } else {
      segments.push(mappedTo !== undefined ? { text, kind, mappedTo } : { text, kind });
    }
  };

  for (const ch of Array.from(raw)) {
    const res = tryMapChar(ch, stoi);
    if (res.kind === 'ok') {
      outChars.push(res.mapped);
      pushSeg(ch, 'ok');
    } else if (res.kind === 'normalized') {
      outChars.push(res.mapped);
      const key = `${ch}\u0000${res.mapped}`;
      if (!normMap.has(key)) normMap.set(key, { from: ch, to: res.mapped });
      pushSeg(ch, 'normalized', res.mapped);
    } else {
      unsupportedSet.add(ch);
      pushSeg(ch, 'unsupported');
    }
  }

  const normalizations = Array.from(normMap.values());
  const unsupportedChars = Array.from(unsupportedSet);

  return {
    raw,
    normalized: outChars.join(''),
    normalizations,
    unsupportedChars,
    segments,
    hasNormalizations: normalizations.length > 0,
    hasUnsupported: unsupportedChars.length > 0,
  };
}
