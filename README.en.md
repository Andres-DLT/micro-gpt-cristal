# Micro-GPT Cristal

[Open the live site](https://andres-dlt.github.io/micro-gpt-cristal/?view=guided&lang=en) · [Documentación en español](README.md) · [Portfolio](https://andres-dlt.github.io/?lang=en)

Watch a small language model decide what might come next, one layer at a time.

## Try it

Pick a position in the input and follow it through the layers. Compare the highest-ranked next token near the input with the final prediction. Then change an earlier token and repeat.

## How it works

Causal attention limits each position to its available context. Projecting intermediate states onto the vocabulary gives a common scale for comparing layers. This probe shows when a candidate becomes prominent. It cannot establish which component caused the final decision.

## Verify locally

Use Node 22 and Python 3. Run `npm test` to check the JavaScript implementation against Python. Set `PYTHON` to the interpreter path if you use a virtual environment. Compare the forward passes below before changing either implementation.

## Read the source

- [`src/bpe.js`](src/bpe.js)
- [`src/transformer.js`](src/transformer.js)
- [`src/interpretability.js`](src/interpretability.js)
- [`python/micro_gpt.py`](python/micro_gpt.py)
- [`test/suite.test.mjs`](test/suite.test.mjs)
