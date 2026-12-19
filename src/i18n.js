/**
 * Diccionario bilingüe ES / EN para Micro-GPT · Caja de Cristal.
 * Español por defecto con conmutación instantánea en toda la interfaz.
 */

export const I18N = {
  es: {
    appTitle: 'Micro-GPT · Caja de Cristal',
    appSubtitle:
      'Transformer GPT Pre-Norm con BPE desde cero (JS + paridad 1:1 en Python): atención, Beam Search, cirugía ΔKL, Rastreo Causal, Logit Lens y entrenamiento en vivo.',
    presetLabel: 'Checkpoint',
    themeLight: 'Claro',
    themeDark: 'Oscuro',
    shareBtn: 'Compartir enlace',
    shareCopied: 'Enlace copiado',
    exportBtn: 'Exportar .json',
    importBtn: 'Importar .json',

    mStep: 'Paso',
    mLoss: 'Loss (train / val)',
    mPpl: 'Perplejidad',
    mParams: 'Parámetros · BPE',
    mStatus: 'Estado',
    mBaselinePrefix: 'azar ln(V) =',

    tabExplore: '1. Explorar / Generar',
    tabXray: '2. Rayos X y Cirugía',
    tabCausal: '3. Rastreo Causal',
    tabLens: '4. Logit Lens',
    tabEmbed: '5. Embeddings 2D',
    tabTrain: '6. Entrenar en Vivo',

    promptLabel: 'Secuencia de entrada (prompt)',
    btnGenerate: 'Generar',
    btnStop: 'Detener',
    btnGenOne: '+1 token',
    btnResetPrompt: 'Restablecer',
    tempLabel: 'Temperatura',
    topKLabel: 'Top-K',
    ribbonHint: 'Tokens BPE activos — haz clic en cualquier ficha para fijar la consulta t en todas las pestañas',

    arcsTitle: 'Arcos de Atención Causal',
    arcsDesc: 'Flujo de atención α(t, s) desde los tokens pasados s ≤ t hacia la consulta t. Selecciona capa y cabeza o haz clic en un arco para inspeccionar Q·K.',
    beamTitle: 'Árbol Beam Search (3 pasos)',
    beamDesc: 'Ramas más probables a 3 tokens de horizonte (3 → 2 → 2) con probabilidad condicionada y acumulada.',
    nextDistTitle: 'Predicción del siguiente token (clic para inyectar)',

    xrayTitle: 'Atlas de Cabezas, Capas y Neuronas MLP',
    xrayDesc: 'Haz clic en cualquier cabeza (L·H), bloque de Atención/MLP o neurona GELU individual para silenciarla (0×) o amplificarla (2×) en tiempo real.',
    btnResetSurgery: 'Restaurar cirugía',
    btnScanKl: 'Escanear impacto ΔKL',
    scannerTitle: 'Escáner causal ΔKL (ablación uno a uno)',
    parallelTitle: 'Generación Paralela: Original vs. Cirugía',
    parallelDesc: 'Misma semilla PRNG para revelar el punto exacto donde diverge el texto al intervenir el circuito.',
    btnRunParallel: 'Regenerar contraste',
    parallelOrig: 'Modelo intacto',
    parallelEdit: 'Con cirugía activa',
    qkvTitle: 'Microscopio Q · K · V (capa y cabeza activas)',
    mlpTitle: 'Neuronas MLP tras GELU (clic para silenciar / amplificar)',

    causalTitle: 'Rastreo Causal (Activation Patching)',
    causalDesc: 'Compara una secuencia limpia contra una corrupta y restaura activaciones limpias en cada (Etapa, Posición) y cada cabeza para descubrir exactamente dónde fluye la información.',
    btnLoadCausalPreset: 'Cargar par del preset',
    btnRunCausal: 'Ejecutar Rastreo Causal',
    cleanPromptLabel: 'Prompt limpio',
    corruptPromptLabel: 'Prompt corrupto',
    targetTokenLabel: 'Token objetivo (limpio)',
    foilTokenLabel: 'Token contraste (corrupto)',
    causalMatrixTitle: 'Matriz de recuperación Etapa × Posición',
    causalHeadsTitle: 'Contribución causal por cabeza individual',

    lensTitle: 'Logit Lens — Cristalización por Capa',
    lensDesc: 'Proyecta el vector del flujo residual en cada etapa a través de LN_f · W_lm para ver cómo converge la predicción.',
    entropyTitle: 'Curva de Entropía de Shannon H(p) entre capas',
    entropyDesc: 'Mide en bits cómo se reduce la incertidumbre desde los embeddings hasta la capa final.',

    pcaTitle: 'Geometría de Embeddings W_te (PCA 2D Exacta)',
    pcaDesc: 'Diagonalización exacta de Jacobi sobre la covarianza de W_te. Pasa el cursor sobre un token para ver sus vecinos más cercanos por similitud coseno en R^d.',
    pcaHoverDefault: 'Pasa el cursor sobre cualquier token en el mapa para inspeccionar sus vecinos más cercanos.',

    trainTitle: 'Entrenamiento en Vivo en el Navegador (AdamW)',
    trainDesc: 'Continúa entrenando el modelo actual o entrena desde cero con tu propio texto (párrafos separados por línea en blanco) y observa cristalizar las cabezas.',
    btnTrainStart: 'Entrenar en vivo',
    btnTrainPause: 'Pausar',
    btnStep1: '+1 paso',
    btnStep25: '+25 pasos',
    btnResetWeights: 'Reiniciar pesos al azar',
    btnRestorePreset: 'Restaurar checkpoint',
    lrLabel: 'Tasa aprendizaje',
    lossCurveTitle: 'Curva de pérdida (Train vs. Validación)',
    crystTitle: 'Cristalización de cabezas en vivo',
    customCorpusTitle: 'Corpus de entrenamiento (editable)',
    btnApplyCustom: 'Entrenar BPE + Transformer con este texto',

    footerNote: 'Micro-GPT · Caja de Cristal — GPT Pre-Norm BPE puro en JS + referencia CLI en Python 1:1',
    footerRepo: 'Repositorio en GitHub',
  },

  en: {
    appTitle: 'Micro-GPT · Glass Box',
    appSubtitle:
      'From-scratch Pre-Norm GPT with BPE (pure JS + 1:1 Python CLI parity): causal attention, 3-step Beam Tree, ΔKL surgery, Activation Patching, Logit Lens & live training.',
    presetLabel: 'Checkpoint',
    themeLight: 'Light',
    themeDark: 'Dark',
    shareBtn: 'Share link',
    shareCopied: 'Link copied',
    exportBtn: 'Export .json',
    importBtn: 'Import .json',

    mStep: 'Step',
    mLoss: 'Loss (train / val)',
    mPpl: 'Perplexity',
    mParams: 'Parameters · BPE',
    mStatus: 'Status',
    mBaselinePrefix: 'uniform ln(V) =',

    tabExplore: '1. Explore / Generate',
    tabXray: '2. X-Ray & Surgery',
    tabCausal: '3. Causal Tracing',
    tabLens: '4. Logit Lens',
    tabEmbed: '5. 2D Embeddings',
    tabTrain: '6. Train Live',

    promptLabel: 'Input sequence (prompt)',
    btnGenerate: 'Generate',
    btnStop: 'Stop',
    btnGenOne: '+1 token',
    btnResetPrompt: 'Reset',
    tempLabel: 'Temperature',
    topKLabel: 'Top-K',
    ribbonHint: 'Active BPE tokens — click any chip to inspect query position t across all tabs',

    arcsTitle: 'Causal Attention Arcs',
    arcsDesc: 'Attention flow α(t, s) from past tokens s ≤ t into query t. Select layer & head or click any arc to inspect Q·K.',
    beamTitle: '3-Step Beam Search Tree',
    beamDesc: 'Most probable 3-token continuations (3 → 2 → 2) with conditional and cumulative probability.',
    nextDistTitle: 'Next-token distribution (click to append)',

    xrayTitle: 'Head Atlas, Layer Blocks & MLP Neurons',
    xrayDesc: 'Click any attention head (L·H), Attention/MLP block, or individual GELU neuron to silence (0×) or amplify (2×) in real time.',
    btnResetSurgery: 'Reset surgery',
    btnScanKl: 'Scan ΔKL impact',
    scannerTitle: 'Causal ΔKL Scanner (single ablation)',
    parallelTitle: 'Parallel Generation: Original vs. Surgery',
    parallelDesc: 'Identical PRNG seed reveals the exact token where output diverges under circuit intervention.',
    btnRunParallel: 'Re-run contrast',
    parallelOrig: 'Intact model',
    parallelEdit: 'With active surgery',
    qkvTitle: 'Q · K · V Microscope (active layer & head)',
    mlpTitle: 'Post-GELU MLP Neurons (click to silence / amplify)',

    causalTitle: 'Causal Tracing (Activation Patching)',
    causalDesc: 'Contrasts a clean vs. corrupted sequence and patches clean activations at each (Stage, Position) and head to localize exact information flow.',
    btnLoadCausalPreset: 'Load preset pair',
    btnRunCausal: 'Run Causal Tracing',
    cleanPromptLabel: 'Clean prompt',
    corruptPromptLabel: 'Corrupted prompt',
    targetTokenLabel: 'Target token (clean)',
    foilTokenLabel: 'Foil token (corrupt)',
    causalMatrixTitle: 'Stage × Position Recovery Matrix',
    causalHeadsTitle: 'Per-Head Causal Restoration',

    lensTitle: 'Logit Lens — Layer-by-Layer Emergence',
    lensDesc: 'Projects the residual stream at every sub-stage through LN_f · W_lm to reveal how predictions crystallize.',
    entropyTitle: 'Shannon Entropy Curve H(p) across Layers',
    entropyDesc: 'Measures in bits how uncertainty collapses from embeddings to the final layer.',

    pcaTitle: 'W_te Embedding Geometry (Exact 2D PCA)',
    pcaDesc: 'Exact Jacobi eigendecomposition on W_te covariance. Hover any token to inspect cosine nearest neighbors in R^d.',
    pcaHoverDefault: 'Hover any token on the map to inspect its cosine nearest neighbors.',

    trainTitle: 'Live In-Browser Training (AdamW)',
    trainDesc: 'Continue training the active model or train from scratch on your own text (blocks separated by blank lines) and watch attention heads crystallize.',
    btnTrainStart: 'Train live',
    btnTrainPause: 'Pause',
    btnStep1: '+1 step',
    btnStep25: '+25 steps',
    btnResetWeights: 'Randomize weights',
    btnRestorePreset: 'Restore checkpoint',
    lrLabel: 'Learning rate',
    lossCurveTitle: 'Loss Curve (Train vs. Validation)',
    crystTitle: 'Live Head Crystallization',
    customCorpusTitle: 'Training corpus (editable)',
    btnApplyCustom: 'Train BPE + Transformer on this text',

    footerNote: 'Micro-GPT · Glass Box — Pure JS Pre-Norm BPE GPT + 1:1 Python CLI reference',
    footerRepo: 'GitHub Repository',
  },
};

export function createTranslator(lang = 'es') {
  let current = lang === 'en' ? 'en' : 'es';
  return {
    get lang() {
      return current;
    },
    setLang(next) {
      current = next === 'en' ? 'en' : 'es';
    },
    t(key) {
      return I18N[current]?.[key] ?? I18N.es[key] ?? key;
    },
  };
}
