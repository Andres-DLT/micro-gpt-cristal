# Micro-GPT · Caja de Cristal

**[Explorar el modelo](https://andres-dlt.github.io/micro-gpt-cristal/)** · [Ficha en el portafolio](https://andres-dlt.github.io/?lang=es&q=micro-gpt-cristal) · [English guide](README.en.md)

Sigue un token a través de las capas. Cada capa modifica su representación usando el contexto anterior. Al proyectar esas representaciones sobre el vocabulario puedes observar cuándo empieza a destacar una predicción y después comprobar qué cambia al intervenir en el cálculo.

[Código](#guía-del-código) · [Inicio local](#ejecutar-en-local) · [Validación numérica](#validación-numérica) · [Proyectos relacionados](#proyectos-relacionados)

**¿En qué capa aprende un Transformer a devolver la variable correcta?** Caja de Cristal permite seguir una predicción desde sus tokens, intervenir en una cabeza de atención y medir cuánto cambia el resultado. Está pensado para quienes estudian interpretabilidad y quieren experimentar con el modelo completo en su navegador.

[Transformer en JavaScript](src/transformer.js) · [Referencia en Python](python/micro_gpt.py) · [Pruebas](test/suite.test.mjs)

## Guía del código

Sigue una predicción desde la tokenización en [`src/bpe.js`](src/bpe.js) hasta [`src/transformer.js`](src/transformer.js). Para estudiar una intervención, revisa [`src/interpretability.js`](src/interpretability.js) y compara las salidas conservando el mismo texto de entrada y modelo.

### Comprobación práctica

Para reproducir una predicción, conserva el modelo, el texto exacto y la posición del token observado. Antes de comparar Python y JavaScript, comprueba que usan el mismo vocabulario y los mismos pesos. Un salto de línea adicional puede cambiar la entrada.

## Experimento · seguir la variable `total`

Selecciona **Micro-Coder JS** y conserva la entrada inicial. La última línea termina justo después de `return`.

```js
const total = 10;
return
```

1. En **Explorar / Generar** localiza los 10 tokens, incluido el inicio de secuencia. Observa la distribución del siguiente token antes de generar.
2. En **Logit Lens** sigue la última posición. Al proyectar el estado de cada etapa al vocabulario, el candidato principal pasa de un espacio a `·total`. El punto representa el espacio inicial.
3. Prueba **Rastreo Causal** con el par `total` y `valor`. Compara cuánto se recupera la preferencia por `total` al restaurar activaciones de la secuencia original.
4. Vuelve a **Explorar / Generar** y pulsa **+1 token**. Para reproducir la continuación de máxima probabilidad sin muestreo, usa el comando de Python de abajo.

| Etapa observada | Primer candidato | Probabilidad proyectada |
|---|---|---:|
| Embedding | `·` | 31,6 % |
| Atención del bloque 1 | `·total` | 91,6 % |
| MLP del bloque 1 | `·total` | 97,6 % |
| MLP del bloque 3 | `·total` | 98,9 % |

Valores del checkpoint `codigo-js` con `python3 python/micro_gpt.py --preset codigo-js --logit-lens --steps 6`. La generación voraz completa `return total;`. La proyección muestra cuándo se vuelve legible la señal. Para investigar qué componentes sostienen la predicción conviene comparar intervenciones controladas.

## El modelo por dentro

```mermaid
flowchart TB
    T["Texto"] --> B["BPE · identificadores"]
    B --> E["Embeddings de token y posición"]
    subgraph Bloque["Bloque Pre-Norm · repetir tres veces"]
        X["Flujo residual"] --> A["Normalización y atención causal · 4 cabezas"]
        X --> U["Suma residual"]
        A --> U
        U --> M["Normalización y MLP · GELU"]
        U --> V["Suma residual"]
        M --> V
    end
    E --> X
    V --> L["Normalización final y proyección al vocabulario"]
    L --> S["Logits y distribución del siguiente token"]
    A -.-> C["Ablación y parcheo de activaciones"]
    M -.-> C
    style S fill:#204e64,color:#fff,stroke:#204e64
```

El [tokenizador BPE](src/bpe.js), el [motor de entrenamiento](src/transformer.js) y los [experimentos de interpretabilidad](src/interpretability.js) usan JavaScript sin dependencias externas. La [interfaz](src/app.js) y las [visualizaciones](src/visuals.js) se ejecutan en el navegador. El motor independiente en Python permite comparar identificadores y logits con los mismos pesos.

El tamaño hace viable inspeccionar cada cabeza y entrenar con CPU. La ventana de 48 tokens y los [corpus específicos](src/corpora.js) limitan las conclusiones a estos modelos y tareas. Un cambio en la distribución de salida al silenciar una cabeza mide el efecto de esa intervención en la entrada elegida.

## Seis instrumentos interactivos de interpretabilidad

1. **Explorar / Generar**
   - Diagrama SVG de **arcos de atención causal** `α(t, s)` con fichas BPE clicables para
     fijar la consulta `t` en todas las pestañas.
   - **Árbol Beam Search de 3 pasos** (`3 → 2 → 2` ramas) con probabilidad condicionada y
     acumulada (clic en cualquier rama para inyectarla en el prompt).
   - Distribución del siguiente token con controles de Temperatura, Top-K y entropía `H(p)`.
2. **Rayos X y Cirugía**
   - Atlas completo `3 × 4` de cabezas, conmutadores por bloque (`Attn` / `MLP`) y mapa de
     **120 neuronas MLP tras GELU** donde cada componente se puede silenciar (`0×`) o
     amplificar (`2×`) al vuelo.
   - **Escáner causal ΔKL** (ablación uno a uno de cada cabeza en bits).
   - **Generación Paralela: Original vs. Cirugía** con idéntica semilla PRNG para señalar
     el token exacto donde diverge el texto.
   - Microscopio `Q · K · V` mostrando el producto elemento a elemento y `(Q·K)/√d_k`.
3. **Rastreo Causal (Activation Patching)**
   - Compara una secuencia limpia contra una corrupta y parchea activaciones limpias en
     cada **(Etapa × Posición)** y cada **cabeza individual** para buscar qué componentes modifican la preferencia entre dos tokens.
   - Incluye pares preconfigurados por checkpoint (`total vs valor` en JS,
     `biblioteca del norte vs sur` en español y `datos vs items` en Python).
4. **Logit Lens**
   - Proyección de las 7 etapas del flujo residual (`Emb`, `L1·Attn`, `L1·MLP`, …, `L3·MLP`)
     a través de `LN_f · W_lm`, junto con la **curva de entropía de Shannon `H(p)`** y las
     normas L2 residuales.
5. **Embeddings 2D**
   - Proyección **PCA 2D exacta** mediante diagonalización cíclica de Jacobi sobre la
     covarianza de `W_te`, más vecinos más cercanos por similitud coseno en `R^40`.
6. **Entrenar en Vivo**
   - Entrenamiento real con **AdamW** en el navegador (sobre los presets o tu propio texto
     entrenando un BPE nuevo al vuelo), curva de pérdida `train/val` vs `ln(V)`,
     cristalización de cabezas en directo, **Exportar/Importar `.json`**, **compartir
     estado por URL `#hash`**, modo **Claro/Oscuro** y conmutación **ES/EN**.

## Checkpoints preentrenados (`data/presets.json`)

Los tres modelos (`dModel=40, nLayers=3, nHeads=4, dFF=120, blockSize=48`, ~60 K
parámetros cada uno) se entrenan en paralelo con `worker_threads` y se almacenan con
cuantización **Int16 + Base64 (little-endian)** en [`data/presets.json`](data/presets.json):

| Preset | Dominio | Par de Rastreo Causal |
| --- | --- | --- |
| `codigo-js` | Micro-Coder JS | `const total = 10;\nreturn` vs `valor` |
| `prosa-es` | Prosa y tercetos en español | `biblioteca del norte` (`nieve`) vs `sur` (`arena`) |
| `codigo-py` | Micro-Python | `def procesar(datos):\n    return` vs `items` |


## Ejecutar en local

Usa Node.js 22 o posterior y Python 3.12 con el comando `python3` disponible en el `PATH`. Los scripts de npm lo usan tanto para servir la web como para comparar los motores.

```bash
git clone https://github.com/Andres-DLT/micro-gpt-cristal.git
cd micro-gpt-cristal
npm run serve
```

Abre [localhost en el puerto 8765](http://localhost:8765). Si tu intérprete se llama `python`, puedes iniciar la web con `python -m http.server 8765`.

Ejecutar el motor de referencia en Python puro (solo biblioteca estándar, Python 3.12+):

```bash
python3 python/micro_gpt.py --preset codigo-js --logit-lens --steps 6
python3 python/micro_gpt.py --preset prosa-es --logit-lens --steps 8
python3 python/micro_gpt.py --preset codigo-py --dump-logits
```

El [script de entrenamiento](scripts/train_presets.mjs) regenera los tres checkpoints en paralelo con `worker_threads`. Este paso opcional actualiza el archivo de pesos.

```bash
npm run train-presets
```

## Validación numérica

La prueba de paridad ejecuta el modelo de referencia con `python` en Windows y `python3` en macOS y Linux. Si tienes varios intérpretes, define `PYTHON` con la ruta del ejecutable de Python 3.12 o posterior. En PowerShell puedes usar `$env:PYTHON = (Get-Command python).Source`. En los ejemplos de este documento sustituye `python3` por `python` si corresponde.

```bash
npm test
```

La suite ([`test/suite.test.mjs`](test/suite.test.mjs)) verifica en Node 22 + Python 3.12:
1. Tokenizador BPE (determinismo, fusiones y round-trip `encode/decode`).
2. **Gradcheck numérico vs. analítico** (`relErr < 1e-6`) sobre todos los tensores,
   incluso bajo cirugía activa en cabezas, capas y neuronas MLP.
3. Convergencia y determinismo del optimizador **AdamW**.
4. Fidelidad de la cuantización **Int16 + Base64**.
5. Interpretabilidad: Logit Lens, escáner ΔKL, Rastreo Causal, Beam Search 3 pasos,
   Generación Paralela y PCA 2D exacta de Jacobi.
6. Auditoría estática de IDs DOM (`src/app.js` ↔ `index.html`) y presencia de las claves de traducción del HTML en `ES/EN`.
7. **Paridad Python ↔ JS en los prompts de referencia** (`maxLogitDiff < 1e-4`) y separación causal real
   en los 3 presets de `data/presets.json`.

## Proyectos relacionados

Para profundizar en la segmentación de texto, [gpt-tokenizer](https://github.com/Andres-DLT/gpt-tokenizer) compara BPE con vocabularios preentrenados. [Fundamenta](https://github.com/Andres-DLT/fundamenta-rag) estudia qué evidencia recuperar antes de generar una respuesta.

## Licencia

[MIT](LICENSE) — © 2026 Andres De La Torre F.
