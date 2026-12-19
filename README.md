# Micro-GPT · Caja de Cristal

Un **Micro-Transformer GPT Pre-Norm con tokenizador BPE** construido íntegramente desde
cero en JavaScript puro —sin librerías externas ni *bundlers*— acompañado de un **motor
de referencia CLI en Python puro** (`python/micro_gpt.py`) con **paridad numérica 1:1**
(`maxLogitDiff < 1e-4`). Cierra la trilogía de IA desde cero junto a
[`gpt-tokenizer`](https://github.com/Andres-DLT/gpt-tokenizer) y
[`fundamenta-rag`](https://github.com/Andres-DLT/fundamenta-rag).

**▶ Pruébalo en vivo: https://andres-dlt.github.io/micro-gpt-cristal/**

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
     cada **(Etapa × Posición)** y cada **cabeza individual** para localizar el circuito.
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

## Uso local y motor CLI en Python (paridad 1:1)

Abrir la interfaz web localmente (sin paso de compilación):

```bash
npm run serve
# abre http://localhost:8765
```

Ejecutar el motor de referencia en Python puro (solo biblioteca estándar, Python 3.12+):

```bash
python3 python/micro_gpt.py --preset codigo-js --logit-lens --steps 6
python3 python/micro_gpt.py --preset prosa-es --logit-lens --steps 8
python3 python/micro_gpt.py --preset codigo-py --dump-logits
```

Regenerar los 3 checkpoints en paralelo con `worker_threads`:

```bash
npm run train-presets
```

## Pruebas automatizadas (`npm test`)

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
6. Auditoría estática de IDs DOM (`src/app.js` ↔ `index.html`) y cobertura 100 % `ES/EN`.
7. **Paridad numérica 1:1 Python ↔ JS** (`maxLogitDiff < 1e-4`) y separación causal real
   en los 3 presets de `data/presets.json`.

## Licencia

[MIT](LICENSE) — © 2026 Andres De La Torre F.
