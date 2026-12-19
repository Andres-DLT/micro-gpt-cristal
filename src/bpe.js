/**
 * Tokenizador BPE (Byte-Pair Encoding) construido desde cero en JavaScript puro.
 * Compatible bit a bit con python/micro_gpt.py para paridad numérica 1:1.
 *
 * Tokens especiales reservados:
 *   0: <PAD>
 *   1: <BOS>
 *   2: <EOS>
 */

export const PAD_TOKEN = '<PAD>';
export const BOS_TOKEN = '<BOS>';
export const EOS_TOKEN = '<EOS>';

export class BPETokenizer {
  /**
   * @param {{ vocab: string[], merges: [string, string][] }} config
   */
  constructor({ vocab, merges = [] }) {
    this.vocab = [...vocab];
    this.merges = merges.map(([a, b]) => [a, b]);
    this.stoi = new Map();
    this.vocab.forEach((tok, idx) => this.stoi.set(tok, idx));

    this.padId = this.stoi.get(PAD_TOKEN) ?? 0;
    this.bosId = this.stoi.get(BOS_TOKEN) ?? 1;
    this.eosId = this.stoi.get(EOS_TOKEN) ?? 2;

    this.mergeRanks = new Map();
    this.merges.forEach(([a, b], rank) => {
      this.mergeRanks.set(`${a}\u0000${b}`, rank);
    });
  }

  get vocabSize() {
    return this.vocab.length;
  }

  /**
   * Divide texto en fragmentos respetando palabras, espacios iniciales, saltos de línea
   * y símbolos de puntuación (pre-tokenización estilo GPT minimalista).
   * @param {string} text
   * @returns {string[]}
   */
  static preTokenize(text) {
    if (!text) return [];
    const chunks = [];
    let i = 0;
    const n = text.length;
    const isWord = (c) => /[A-Za-zÀ-ÿ0-9_]/.test(c);

    while (i < n) {
      const ch = text[i];
      if (ch === '\n' || ch === '\r') {
        if (ch === '\r' && text[i + 1] === '\n') i++;
        chunks.push('\n');
        i++;
        continue;
      }
      if (ch === ' ') {
        // Agrupar indentación (múltiples espacios seguidos) o espacio + palabra
        let j = i;
        while (j < n && text[j] === ' ') j++;
        if (j - i >= 2) {
          chunks.push(text.slice(i, j));
          i = j;
          continue;
        }
        if (j < n && isWord(text[j])) {
          let k = j;
          while (k < n && isWord(text[k])) k++;
          chunks.push(text.slice(i, k));
          i = k;
          continue;
        }
        chunks.push(' ');
        i++;
        continue;
      }
      if (isWord(ch)) {
        let j = i;
        while (j < n && isWord(text[j])) j++;
        chunks.push(text.slice(i, j));
        i = j;
        continue;
      }
      // Operadores dobles comunes (==, !=, <=, >=, +=, -=, =>)
      const two = text.slice(i, i + 2);
      if (two === '==' || two === '!=' || two === '<=' || two === '>=' || two === '+=' || two === '-=' || two === '=>') {
        chunks.push(two);
        i += 2;
        continue;
      }
      chunks.push(ch);
      i++;
    }
    return chunks;
  }

  /**
   * Entrena un vocabulario BPE determinista sobre un texto o lista de secuencias.
   * @param {string | string[]} source
   * @param {{ targetVocabSize?: number, minPairFreq?: number }} [options]
   */
  static train(source, { targetVocabSize = 110, minPairFreq = 2 } = {}) {
    const texts = Array.isArray(source) ? source : [source];
    const baseCharsSet = new Set();
    const wordFreq = new Map();

    for (const line of texts) {
      for (const ch of Array.from(line)) baseCharsSet.add(ch);
      for (const piece of BPETokenizer.preTokenize(line)) {
        wordFreq.set(piece, (wordFreq.get(piece) || 0) + 1);
      }
    }

    const baseChars = Array.from(baseCharsSet).sort((a, b) => a.codePointAt(0) - b.codePointAt(0));
    const vocab = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, ...baseChars];
    const vocabSet = new Set(vocab);
    const merges = [];

    // Representación inicial: cada palabra como lista de caracteres Unicode
    let splits = Array.from(wordFreq.entries()).map(([word, freq]) => ({
      symbols: Array.from(word),
      freq,
    }));

    while (vocab.length < targetVocabSize) {
      const pairCounts = new Map();
      for (const item of splits) {
        const syms = item.symbols;
        for (let i = 0; i < syms.length - 1; i++) {
          const key = `${syms[i]}\u0000${syms[i + 1]}`;
          pairCounts.set(key, (pairCounts.get(key) || 0) + item.freq);
        }
      }

      let bestKey = null;
      let bestCount = 0;
      for (const [key, count] of pairCounts.entries()) {
        if (count > bestCount || (count === bestCount && bestKey !== null && key < bestKey)) {
          bestCount = count;
          bestKey = key;
        }
      }

      if (!bestKey || bestCount < minPairFreq) break;
      const [left, right] = bestKey.split('\u0000');
      const merged = left + right;
      merges.push([left, right]);
      if (!vocabSet.has(merged)) {
        vocabSet.add(merged);
        vocab.push(merged);
      }

      // Aplicar fusión a todas las palabras
      for (const item of splits) {
        const syms = item.symbols;
        if (syms.length < 2) continue;
        const next = [];
        let i = 0;
        while (i < syms.length) {
          if (i < syms.length - 1 && syms[i] === left && syms[i + 1] === right) {
            next.push(merged);
            i += 2;
          } else {
            next.push(syms[i]);
            i += 1;
          }
        }
        item.symbols = next;
      }
    }

    return new BPETokenizer({ vocab, merges });
  }

  /** Aplica las reglas BPE aprendidas a un único fragmento pre-tokenizado. */
  _encodePiece(piece) {
    let symbols = Array.from(piece);
    if (symbols.length <= 1) return symbols;

    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = this.mergeRanks.get(`${symbols[i]}\u0000${symbols[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      const left = symbols[bestIdx];
      const right = symbols[bestIdx + 1];
      const merged = left + right;
      const next = [];
      let i = 0;
      while (i < symbols.length) {
        if (i < symbols.length - 1 && symbols[i] === left && symbols[i + 1] === right) {
          next.push(merged);
          i += 2;
        } else {
          next.push(symbols[i]);
          i += 1;
        }
      }
      symbols = next;
    }
    return symbols;
  }

  /**
   * Codifica texto a IDs BPE.
   * @param {string} text
   * @param {{ addBos?: boolean, addEos?: boolean }} [options]
   * @returns {number[]}
   */
  encode(text, { addBos = false, addEos = false } = {}) {
    const ids = [];
    if (addBos) ids.push(this.bosId);
    for (const piece of BPETokenizer.preTokenize(text)) {
      const tokens = this._encodePiece(piece);
      for (const tok of tokens) {
        const id = this.stoi.get(tok);
        if (id !== undefined) {
          ids.push(id);
        } else {
          // Respaldo por carácter si el fragmento completo no existe
          for (const ch of Array.from(tok)) {
            const cid = this.stoi.get(ch);
            if (cid !== undefined) ids.push(cid);
          }
        }
      }
    }
    if (addEos) ids.push(this.eosId);
    return ids;
  }

  /**
   * Decodifica una lista de IDs a texto original.
   * @param {number[]} ids
   * @param {{ includeSpecial?: boolean }} [options]
   */
  decode(ids, { includeSpecial = false } = {}) {
    let out = '';
    for (const id of ids) {
      const tok = this.vocab[id];
      if (tok === undefined) continue;
      if (!includeSpecial && (id === this.padId || id === this.bosId || id === this.eosId)) {
        continue;
      }
      out += tok;
    }
    return out;
  }

  /** Etiqueta visible para mostrar espacios/saltos de línea en fichas de interfaz. */
  formatToken(id) {
    const tok = this.vocab[id];
    if (tok === undefined) return '?';
    if (id === this.padId) return '⟨PAD⟩';
    if (id === this.bosId) return '⟨BOS⟩';
    if (id === this.eosId) return '⟨EOS⟩';
    return tok.replaceAll(' ', '·').replaceAll('\n', '↵').replaceAll('\t', '⇥');
  }

  toJSON() {
    return {
      vocab: this.vocab,
      merges: this.merges,
    };
  }

  static fromJSON(data) {
    return new BPETokenizer(data);
  }
}
