/**
 * Corpora de entrenamiento en español y estructurados, más muestreador de lotes
 * con separación determinista entrenamiento / validación.
 */

import { CharTokenizer } from './tokenizer.js';
import { PRNG } from './rng.js';

export const CORPORA = {
  nombres: {
    id: 'nombres',
    name: 'Nombres y Ciudades',
    badge: 'Fonética · rápido',
    defaultPrompt: 'Val',
    description:
      'Topónimos y nombres hispanoamericanos y míticos. Aprende sílabas, vocales y terminaciones en menos de 200 pasos.',
    lines: [
      'valencia', 'valdivia', 'valparaiso', 'valladolid', 'veracruz', 'villahermosa', 'vitoria',
      'alarcon', 'almeria', 'alcala', 'albacete', 'alhambra', 'alicante', 'altamira', 'alvarado',
      'andorra', 'antigua', 'antofagasta', 'arequipa', 'aragon', 'asturias', 'atacama', 'avila',
      'barcelona', 'bariloche', 'belgrano', 'benidorm', 'bilbao', 'bogota', 'bolivar', 'burgos',
      'cadiz', 'calabria', 'calama', 'campeche', 'canarias', 'cantabria', 'caracas', 'cartagena',
      'castilla', 'cataluna', 'celaya', 'chihuahua', 'coahuila', 'coimbra', 'colima', 'cordoba',
      'coruna', 'cuenca', 'cuzco', 'durango', 'encarnacion', 'ensenada', 'esmeralda', 'estella',
      'florencia', 'formosa', 'galicia', 'granada', 'guadalajara', 'guanajuato', 'guatemala',
      'guayaquil', 'hermosillo', 'hidalgo', 'huelva', 'huesca', 'ibiza', 'iquique', 'irapuato',
      'jalisco', 'jerez', 'juarez', 'leon', 'lima', 'lisboa', 'logrono', 'loreto', 'lugo',
      'madrid', 'malaga', 'managua', 'manizales', 'maracaibo', 'mazatlan', 'medellin', 'mendoza',
      'merida', 'mexicali', 'michoacan', 'miranda', 'monterrey', 'montevideo', 'morelia', 'murcia',
      'navarra', 'oaxaca', 'orizaba', 'oviedo', 'pachuca', 'palencia', 'palermo', 'pamplona',
      'panama', 'parana', 'patagonia', 'pereira', 'puebla', 'queretaro', 'quito', 'reynosa',
      'rioja', 'rosario', 'salamanca', 'salta', 'saltillo', 'salvador', 'santander', 'santiago',
      'segovia', 'sevilla', 'sinaloa', 'sonora', 'soria', 'tabasco', 'tampico', 'tarragona',
      'taxco', 'tepic', 'teruel', 'tijuana', 'tlaxcala', 'toledo', 'toluca', 'torreon', 'trujillo',
      'tucuman', 'tuxtla', 'uruapan', 'ushuaia', 'valledupar', 'xalapa', 'yucatan', 'zacatecas',
      'zamora', 'zaragoza', 'aurelia', 'aurora', 'beatriz', 'camila', 'catalina', 'celeste',
      'clara', 'coralia', 'diana', 'elena', 'emilia', 'estela', 'estrella', 'fernanda', 'florencia',
      'gabriela', 'isabela', 'jimena', 'juliana', 'laura', 'leonor', 'lucia', 'mariana', 'marina',
      'martina', 'mateo', 'mauricio', 'miguel', 'natalia', 'nicolas', 'octavio', 'olivia', 'paloma',
      'patricia', 'paulina', 'rafael', 'ramiro', 'renata', 'ricardo', 'rodrigo', 'salome', 'samuel',
      'santiago', 'sebastian', 'serena', 'silvana', 'sofia', 'solana', 'tomas', 'valentina', 'valeria',
      'veronica', 'vicente', 'victoria', 'ximena', 'yolanda',
      'Valeria', 'Valentina', 'Valencia', 'Valdivia', 'Valparaiso', 'Veracruz', 'Victoria',
      'Almeria', 'Altamira', 'Alhambra', 'Arequipa', 'Asturias', 'Atacama', 'Aurora', 'Aurelia',
      'Barcelona', 'Bariloche', 'Bogota', 'Burgos', 'Cartagena', 'Castilla', 'Catalina', 'Celeste',
      'Cordoba', 'Cuenca', 'Durango', 'Esmeralda', 'Estrella', 'Florencia', 'Granada', 'Guadalajara',
      'Guanajuato', 'Hermosillo', 'Isabela', 'Jalisco', 'Jimena', 'Leonor', 'Lisboa', 'Lucia',
      'Madrid', 'Malaga', 'Mariana', 'Medellin', 'Mendoza', 'Merida', 'Monterrey', 'Montevideo',
      'Morelia', 'Murcia', 'Navarra', 'Oaxaca', 'Oviedo', 'Paloma', 'Pamplona', 'Patagonia',
      'Puebla', 'Queretaro', 'Quito', 'Renata', 'Rosario', 'Salamanca', 'Santander', 'Santiago',
      'Segovia', 'Sevilla', 'Sinaloa', 'Sofia', 'Sonora', 'Tabasco', 'Toledo', 'Toluca', 'Trujillo',
      'Ushuaia', 'Xalapa', 'Yucatan', 'Zacatecas', 'Zamora', 'Zaragoza',
    ],
  },

  versos: {
    id: 'versos',
    name: 'Versos Clásicos',
    badge: 'Poesía · ritmo',
    defaultPrompt: 'la luz del ',
    description:
      'Versos rítmicos en español con léxico compartido de alba, mar, luna y viento. Ideal para observar atención sobre espacios, rimas y palabras frecuentes.',
    lines: [
      'la luz del alba toca el mar,',
      'la luz del alba cruza el mar,',
      'la luz del sol toca el cristal,',
      'la luz del sol guarda el portal,',
      'la luz del dia busca el mar,',
      'la luz del cielo mira el mar,',
      'el mar devuelve su cristal,',
      'el mar reposa en el portal,',
      'el mar respira bajo el sol,',
      'el mar refleja su farol,',
      'la brisa lenta va a cantar,',
      'la brisa clara va hacia el mar,',
      'la brisa mueve el gran pinar,',
      'la brisa toca tu cristal,',
      'sobre la arena del portal.',
      'sobre la orilla del canal.',
      'sobre el silencio del pinar.',
      'sobre el espejo del cristal.',
      'en la ventana cae el sol,',
      'en la ventana cae la luz,',
      'en la ventana brilla el mar,',
      'en la ventana duerme el sur,',
      'el viento mueve la ciudad,',
      'el viento cruza la ciudad,',
      'el viento canta en el pinar,',
      'el viento corre sin final,',
      'la luna guarda su farol,',
      'la luna enciende su cristal,',
      'la luna mira sobre el mar,',
      'la luna duerme en el jardin,',
      'entre la sombra y la verdad.',
      'entre la brisa y el cristal.',
      'entre la espuma y el canal.',
      'entre la noche y el portal.',
      'camina el agua hacia el sur,',
      'camina el agua hacia el mar,',
      'camina el eco en el jardin,',
      'camina el viento en la ciudad,',
      'como un espejo sin final,',
      'como una nota de cristal,',
      'como la sombra en el umbral,',
      'como la brisa del pinar,',
      'la noche pinta un cielo azul,',
      'la noche guarda su cristal,',
      'la noche calma el viejo mar,',
      'la noche enciende su farol,',
      'cuando la tarde dice adios,',
      'cuando la tarde toca el mar,',
      'cuando la lluvia va a cantar,',
      'cuando la brisa va veloz,',
      'despierta el eco en el jardin,',
      'despierta el agua en el canal,',
      'despierta el alba en el portal,',
      'despierta el viento en el pinar,',
      'bajo la lluvia de cristal,',
      'bajo la luna del pinar,',
      'bajo la sombra del portal,',
      'bajo la luz de la ciudad,',
      'vuelven las hojas a girar,',
      'vuelven las olas hacia el sur,',
      'vuelve el silencio al viejo mar,',
      'vuelve la luna a resonar.',
      'el agua clara del pinar,',
      'el agua clara del canal,',
      'el agua limpia del jardin,',
      'el agua lenta busca el mar,',
      'refleja el cielo y el farol,',
      'refleja el alba y el cristal,',
      'refleja el viento y la ciudad,',
      'guarda el secreto de su sol.',
    ],
  },

  aritmetica: {
    id: 'aritmetica',
    name: 'Paréntesis y Sumas',
    badge: 'Lógica · cabezas de inducción',
    defaultPrompt: '[3+4]=7 (2+5)=',
    description:
      'Aritmética de un dígito y delimitadores emparejados. Produce cabezas de atención nítidas que enlazan corchetes, paréntesis y operandos.',
    lines: buildArithmeticLines(),
  },

  codigo: {
    id: 'codigo',
    name: 'Micro-Python',
    badge: 'Sintaxis · estructura',
    defaultPrompt: 'def suma(a, b):\n  ',
    description:
      'Pequeñas funciones limpias de Python. Permite ver cómo las cabezas rastrean variables de la firma, dos puntos e indentación.',
    lines: [
      'def suma(a, b):\n  return a + b',
      'def suma(x, y):\n  return x + y',
      'def suma(n, m):\n  return n + m',
      'def suma(a, c):\n  return a + c',
      'def resta(a, b):\n  return a - b',
      'def resta(x, y):\n  return x - y',
      'def resta(n, m):\n  return n - m',
      'def prod(a, b):\n  return a * b',
      'def prod(x, y):\n  return x * y',
      'def prod(w, h):\n  return w * h',
      'def div(a, b):\n  return a / b',
      'def div(x, y):\n  return x / y',
      'def doble(x):\n  return x * 2',
      'def doble(a):\n  return a * 2',
      'def doble(n):\n  return n * 2',
      'def triple(x):\n  return x * 3',
      'def triple(n):\n  return n * 3',
      'def mitad(x):\n  return x / 2',
      'def mitad(a):\n  return a / 2',
      'def cuad(x):\n  return x * x',
      'def cuad(a):\n  return a * a',
      'def cuad(n):\n  return n * n',
      'def inc(n):\n  return n + 1',
      'def inc(x):\n  return x + 1',
      'def dec(n):\n  return n - 1',
      'def dec(x):\n  return x - 1',
      'def par(n):\n  return n % 2 == 0',
      'def par(x):\n  return x % 2 == 0',
      'def cero(n):\n  return n == 0',
      'def cero(x):\n  return x == 0',
      'def area(w, h):\n  return w * h',
      'def area(a, b):\n  return a * b',
      'def media(a, b):\n  return (a + b) / 2',
      'def media(x, y):\n  return (x + y) / 2',
      'def mayor(a, b):\n  return a if a > b else b',
      'def mayor(x, y):\n  return x if x > y else y',
      'def menor(a, b):\n  return a if a < b else b',
      'def menor(x, y):\n  return x if x < y else y',
      'def par_ab(a, b):\n  return (a, b)',
      'def par_xy(x, y):\n  return (x, y)',
      'def lista(n):\n  return [i for i in range(n)]',
      'def lista(k):\n  return [i for i in range(k)]',
      'def escala(x, k):\n  return x * k',
      'def escala(a, k):\n  return a * k',
      'def delta(a, b):\n  return b - a',
      'def delta(x, y):\n  return y - x',
    ],
  },
};

function buildArithmeticLines() {
  const lines = [];
  const pairs = [
    ['(', ')'],
    ['[', ']'],
    ['{', '}'],
  ];
  for (let a = 1; a <= 8; a++) {
    for (let b = 1; b <= 8; b++) {
      if (a + b <= 9) {
        const [op, cl] = pairs[(a + b) % pairs.length];
        lines.push(`${op}${a}+${b}${cl}=${a + b}`);
      }
      if (a > b) {
        const [op, cl] = pairs[(a - b) % pairs.length];
        lines.push(`${op}${a}-${b}${cl}=${a - b}`);
      }
    }
  }
  // Expresiones compuestas de dos operaciones para enseñar atención local a la segunda suma
  for (let a = 1; a <= 5; a++) {
    for (let b = 1; b <= 4; b++) {
      if (a + b > 9) continue;
      for (let c = 1; c <= 4; c++) {
        const d = ((a + b + c) % 5) + 1;
        if (c + d <= 9) {
          lines.push(`[${a}+${b}]=${a + b} (${c}+${d})=${c + d}`);
        }
      }
      const c2 = (a % 3) + 1;
      const d2 = (b % 4) + 2;
      if (c2 + d2 <= 9) {
        lines.push(`(${a}+${b})=${a + b} {${c2}+${d2}}=${c2 + d2}`);
      }
    }
  }
  return lines;
}

/**
 * Empaqueta un corpus (lista de líneas o texto libre) en ejemplos (input, target)
 * con división determinista entrenamiento (85%) / validación (15%).
 */
export class CorpusDataset {
  /**
   * @param {string[] | string} source
   * @param {{ blockSize?: number, seed?: number, tokenizer?: CharTokenizer }} [options]
   */
  constructor(source, { blockSize = 24, seed = 2026, tokenizer = null } = {}) {
    const rawLines = Array.isArray(source)
      ? source
      : source
          .split(/\r?\n/)
          .map((l) => l.trimEnd())
          .filter((l) => l.length > 0);

    this.lines = rawLines.length > 0 ? rawLines : ['hola mundo'];
    this.rawText = this.lines.join('\n');
    this.blockSize = blockSize;
    this.tokenizer = tokenizer ?? CharTokenizer.fromText(this.lines);

    // Codificar cada secuencia como <BOS> ...texto... <EOS> y generar pares (input, target)
    const examples = [];
    for (const line of this.lines) {
      const ids = this.tokenizer.encode(line, { addBos: true, addEos: true });
      if (ids.length < 2) continue;

      if (ids.length - 1 <= blockSize) {
        examples.push({
          input: ids.slice(0, ids.length - 1),
          target: ids.slice(1),
        });
      } else {
        // Ventanas deslizantes para líneas más largas que blockSize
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

    // Mezcla determinista para train/val
    const rng = new PRNG(seed);
    const shuffled = [...examples];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = rng.nextInt(i + 1);
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }

    const valCount = shuffled.length >= 6 ? Math.max(2, Math.floor(shuffled.length * 0.15)) : 0;
    this.val = shuffled.slice(0, valCount);
    this.train = shuffled.slice(valCount);
    if (this.train.length === 0) this.train = shuffled;
    if (this.val.length === 0) this.val = this.train.slice(0, Math.min(4, this.train.length));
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
