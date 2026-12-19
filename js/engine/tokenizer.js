/**
 * Tokenizador a nivel de carácter con delimitadores explícitos <BOS> y <EOS>.
 * Cada carácter del corpus tiene un ID determinista y una representación legible
 * para inspección visual en el laboratorio Caja de Cristal.
 */

export const BOS_TOKEN = '<BOS>';
export const EOS_TOKEN = '<EOS>';

export class CharTokenizer {
  /**
   * @param {string[]} vocab Lista ordenada de tokens; índice 0 = <BOS>, índice 1 = <EOS>
   */
  constructor(vocab) {
    this.vocab = [...vocab];
    this.stoi = new Map();
    this.vocab.forEach((tok, idx) => this.stoi.set(tok, idx));
    this.bosId = this.stoi.get(BOS_TOKEN) ?? 0;
    this.eosId = this.stoi.get(EOS_TOKEN) ?? 1;
  }

  get vocabSize() {
    return this.vocab.length;
  }

  /**
   * Construye un tokenizador determinista a partir de una lista de secuencias o texto.
   * @param {string | string[]} source
   */
  static fromText(source) {
    const text = Array.isArray(source) ? source.join('') : source;
    const unique = Array.from(new Set(Array.from(text))).sort((a, b) =>
      a.codePointAt(0) - b.codePointAt(0)
    );
    return new CharTokenizer([BOS_TOKEN, EOS_TOKEN, ...unique]);
  }

  /**
   * Codifica una cadena en IDs de tokens.
   * Los caracteres fuera del vocabulario se omiten de forma segura.
   * @param {string} text
   * @param {{ addBos?: boolean, addEos?: boolean }} [options]
   * @returns {number[]}
   */
  encode(text, { addBos = false, addEos = false } = {}) {
    const ids = [];
    if (addBos) ids.push(this.bosId);
    for (const ch of Array.from(text)) {
      const id = this.stoi.get(ch);
      if (id !== undefined) ids.push(id);
    }
    if (addEos) ids.push(this.eosId);
    return ids;
  }

  /**
   * Decodifica una lista de IDs a texto legible (omitiendo tokens especiales).
   * @param {number[]} ids
   * @returns {string}
   */
  decode(ids, { includeSpecial = false } = {}) {
    let out = '';
    for (const id of ids) {
      const tok = this.vocab[id];
      if (tok === undefined) continue;
      if (!includeSpecial && (id === this.bosId || id === this.eosId)) continue;
      out += tok;
    }
    return out;
  }

  /**
   * Etiqueta compacta para mostrar tokens invisibles (espacio, salto de línea, BOS/EOS)
   * dentro de la interfaz gráfica.
   * @param {number} id
   * @returns {string}
   */
  formatToken(id) {
    const tok = this.vocab[id];
    if (tok === undefined) return '?';
    if (id === this.bosId) return '⟨BOS⟩';
    if (id === this.eosId) return '⟨EOS⟩';
    if (tok === ' ') return '␣';
    if (tok === '\n') return '↵';
    if (tok === '\t') return '⇥';
    return tok;
  }

  toJSON() {
    return { vocab: this.vocab };
  }

  static fromJSON(data) {
    return new CharTokenizer(data.vocab);
  }
}
