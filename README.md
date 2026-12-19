# Micro-GPT · Caja de Cristal

Un **Micro-Transformer autorregresivo (GPT decoder-only)** construido desde cero en
JavaScript puro, sin dependencias ni *bundlers*, diseñado como un laboratorio de
**interpretabilidad mecanicista** que corre y se entrena en vivo dentro del navegador.

En lugar de una animación decorativa, el modelo ejecuta hacia adelante y hacia atrás un
Transformer real (`Float64Array`, retropropagación analítica exacta verificada por
diferencias finitas y optimizador AdamW), capturando cada tensor intermedio para que
puedas inspeccionar —e intervenir causalmente— su funcionamiento interno paso a paso.

**▶ Pruébalo en vivo: https://andres-dlt.github.io/micro-gpt-cristal/**

## Qué puedes observar y manipular

1. **Atención causal multicabeza y cirugía de cabezas**
   - Diagrama de arcos que muestra cuánta atención `α(t, s)` dirige la consulta `t` hacia
     los tokens pasados `s ≤ t`.
   - Atlas simultáneo de todas las cabezas (`L × H`) más matriz causal `T × T` ampliada
     con el triángulo futuro enmascarado (`−∞`).
   - **Cirugía causal en vivo**: haz clic en el botón inferior de cualquier cabeza para
     silenciarla (`0×`) o amplificarla (`2×`) y observa al instante cómo cambian las
     predicciones y la divergencia de Kullback-Leibler `D_KL` en bits.
2. **Logit Lens y predicción del siguiente token**
   - Proyecta el flujo residual en cada etapa (`Embedding → Capa 1 Attn → Capa 1 MLP → …`)
     a través de `LN_f · W_lm` para ver cómo cristaliza la hipótesis del siguiente carácter.
   - Distribución final interactiva con control de **Temperatura (`T`)**, **Top-K** y
     entropía de Shannon `H(p)` en bits. Al hacer clic en cualquier candidato lo añades
     directamente a la secuencia.
3. **Microscopio interno (`Q·K·V`, GELU y flujo residual)**
   - Inspección directa de los vectores `Q[t]`, `K[s]`, su producto elemento a elemento
     `Q ⊙ K`, el escalado `/ √d_k` y el vector de valor `V[s]`.
   - Mapa completo de las neuronas del bloque MLP tras la activación **GELU**, con
     porcentaje de activación y lectura exacta `(pre-GELU → GELU)`.
   - Evolución de la norma L2 del flujo residual `‖x‖₂` a través de cada subcapa.
4. **Dinámica de entrenamiento y geometría PCA 2D**
   - Curva de entropía cruzada de entrenamiento y validación frente a la línea base de
     azar uniforme `ln(V)`.
   - Proyección **PCA 2D en vivo** (iteración de potencias con deflación de Hotelling,
     sin librerías) sobre la matriz de embeddings `W_te`, con vecinos más cercanos por
     similitud coseno en el espacio original `R^d`.
5. **Cuatro corpora pre-entrenados + texto propio + exportación**
   - Abre inmediatamente con checkpoints pre-entrenados (*Nombres y Ciudades*, *Versos
     Clásicos*, *Paréntesis y Sumas* y *Micro-Python*) o reinicia pesos al azar para ver
     emerger las cabezas de atención desde cero.
   - Pega tu propio texto en el cuaderno inferior para entrenar un modelo al vuelo, y
     exporta o importa tus checkpoints en formato JSON.

## Arquitectura del motor

```text
Tokens ──► W_te + W_pe
             │
       ┌─────▼──────────────────────────────────────────────┐
       │  Bloque Transformer × N (Pre-LayerNorm)            │
       │  ├─ LN₁ ─► Q, K, V ─► Softmax(QKᵀ/√d_k + máscara)  │
       │  │         ─► Cirugía α_{l,h} ─► W_o ─► + Residual │
       │  └─ LN₂ ─► W_fc1 ─► GELU ─► W_fc2 ────► + Residual │
       └─────┬──────────────────────────────────────────────┘
             ▼
           LN_f ─► W_lm ─► Logits [T, V] ─► Softmax / Cross-Entropy
```

Tres configuraciones seleccionables desde la cabecera:

| Perfil | Capas | Cabezas | Dimensión `d` | MLP (`ffnDim`) | Ventana `T` |
| --- | :---: | :---: | :---: | :---: | :---: |
| Nano Didáctico | 1 | 2 | 16 | 32 | 24 |
| Cristal Estándar | 2 | 4 | 32 | 64 | 24 |
| Cristal Profundo | 3 | 4 | 40 | 80 | 28 |

## Cómo ejecutarlo localmente

No requiere paso de compilación ni instalar paquetes externos:

```bash
npm run serve
# o directamente:
python3 -m http.server 8765
```

Abre `http://localhost:8765` en tu navegador.

## Pruebas y verificación matemática

Las pruebas usan el corredor nativo de Node (`node --test`):

```bash
npm test
```

Incluyen:
- **Gradcheck numérico por diferencias finitas centrales** con error relativo `< 1e-6`
  sobre todos los tensores entrenables (`wte`, `wpe`, `ln1`, `wq/wk/wv/wo`, `ln2`,
  `w_fc1/w_fc2`, `lnf`, `wlm` y sesgos), incluso bajo escalas activas de cirugía de cabezas.
- **Invarianza causal estricta**: modificar tokens futuros produce diferencias de `0` bit a
  bit en todas las posiciones anteriores.
- **Propiedades de atención**: filas estocásticas (`∑ α = 1`) y triángulo superior nulo.
- **Consistencia de Logit Lens, PCA 2D, serialización JSON y determinismo** del
  entrenamiento con AdamW.

Para regenerar los checkpoints pre-entrenados en `assets/checkpoints/`:

```bash
npm run pretrain
```

## Estructura del repositorio

```text
├── index.html                 # Interfaz semántica y accesibilidad
├── css/styles.css             # Sistema de diseño editorial en CSS puro
├── js/
│   ├── engine/                # Motor Micro-GPT 100 % independiente del DOM
│   │   ├── rng.js             # PRNG determinista Mulberry32 + Box-Muller
│   │   ├── tokenizer.js       # Tokenizador de caracteres con <BOS> y <EOS>
│   │   ├── math.js            # GELU, Softmax, LayerNorm, Linear, PCA 2D, KL
│   │   ├── transformer.js     # Forward con traza, backprop exacto, cirugía y Logit Lens
│   │   ├── optimizer.js       # AdamW con clipping de norma global
│   │   └── corpora.js         # Corpora incluidos y división train/val determinista
│   └── ui/                    # Instrumentos visuales sincronizados
│       ├── attention-view.js  # Arcos SVG, atlas L×H y matriz causal T×T
│       ├── logit-lens-view.js # Logit Lens y distribución interactiva
│       ├── internals-view.js  # Microscopio Q·K·V, neuronas GELU y normas residuales
│       ├── charts-view.js     # Curva de pérdida y mapa PCA 2D interactivo
│       └── app.js             # Controlador, bucle de entrenamiento y experimentos
├── assets/
│   ├── favicon.svg
│   └── checkpoints/           # Checkpoints pre-entrenados (módulos ES diferidos)
├── scripts/pretrain.mjs       # Script reproducible de pre-entrenamiento
└── test/                      # Suite de pruebas matemáticas en Node
```

## Licencia

[MIT](LICENSE) — © 2026 Andres De La Torre F.
