#!/usr/bin/env python3
"""
Motor de referencia CLI en Python puro (solo biblioteca estándar) para
Micro-GPT · Caja de Cristal.

Carga directamente `data/presets.json` (pesos cuantizados Int16+Base64 little-endian
y tokenizador BPE) y reproduce con paridad numérica 1:1 (< 1e-4, típicamente < 1e-11)
el forward pass, Logit Lens y generación del motor JavaScript (`src/transformer.js`).

Uso:
  python3 python/micro_gpt.py --preset codigo-js --prompt "const total = 10;\nreturn " --steps 6
  python3 python/micro_gpt.py --preset prosa-es --logit-lens
  python3 python/micro_gpt.py --preset codigo-py --dump-logits --json
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import pathlib
import re
import struct
import sys
from typing import Any

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
GELU_K = 0.044715
WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9_]")
TWO_CHAR_OPS = {"==", "!=", "<=", ">=", "+=", "-=", "=>"}


def gelu(x: float) -> float:
    u = SQRT_2_OVER_PI * (x + GELU_K * x * x * x)
    return 0.5 * x * (1.0 + math.tanh(u))


def softmax(logits: list[float], temperature: float = 1.0, top_k: int = 0) -> list[float]:
    n = len(logits)
    temp = max(temperature, 1e-5)
    threshold = -math.inf
    if 0 < top_k < n:
        threshold = sorted(logits, reverse=True)[top_k - 1]

    max_val = -math.inf
    for v in logits:
        if v < threshold:
            continue
        sc = v / temp
        if sc > max_val:
            max_val = sc

    out = [0.0] * n
    total = 0.0
    for i, v in enumerate(logits):
        if v < threshold:
            continue
        e = math.exp(v / temp - max_val)
        out[i] = e
        total += e

    if total > 0.0:
        inv = 1.0 / total
        for i in range(n):
            out[i] *= inv
    return out


def dequantize_int16_b64(blob: dict[str, Any] | list[float]) -> list[float]:
    if isinstance(blob, list):
        return [float(v) for v in blob]
    raw = base64.b64decode(blob["b64"])
    count = int(blob.get("len", len(raw) // 2))
    scale = float(blob["scale"])
    ints = struct.unpack(f"<{count}h", raw[: count * 2])
    return [v * scale for v in ints]


class BPETokenizer:
    def __init__(self, vocab: list[str], merges: list[list[str]]) -> None:
        self.vocab = list(vocab)
        self.merges = [(a, b) for a, b in merges]
        self.stoi = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.pad_id = self.stoi.get("<PAD>", 0)
        self.bos_id = self.stoi.get("<BOS>", 1)
        self.eos_id = self.stoi.get("<EOS>", 2)
        self.merge_ranks = {(a, b): rank for rank, (a, b) in enumerate(self.merges)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def pre_tokenize(text: str) -> list[str]:
        if not text:
            return []
        chunks: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in ("\n", "\r"):
                if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
                    i += 1
                chunks.append("\n")
                i += 1
                continue
            if ch == " ":
                j = i
                while j < n and text[j] == " ":
                    j += 1
                if j - i >= 2:
                    chunks.append(text[i:j])
                    i = j
                    continue
                if j < n and WORD_RE.match(text[j]):
                    k = j
                    while k < n and WORD_RE.match(text[k]):
                        k += 1
                    chunks.append(text[i:k])
                    i = k
                    continue
                chunks.append(" ")
                i += 1
                continue
            if WORD_RE.match(ch):
                j = i
                while j < n and WORD_RE.match(text[j]):
                    j += 1
                chunks.append(text[i:j])
                i = j
                continue
            two = text[i : i + 2]
            if two in TWO_CHAR_OPS:
                chunks.append(two)
                i += 2
                continue
            chunks.append(ch)
            i += 1
        return chunks

    def _encode_piece(self, piece: str) -> list[str]:
        symbols = list(piece)
        if len(symbols) <= 1:
            return symbols
        while len(symbols) > 1:
            best_rank = math.inf
            best_idx = -1
            for i in range(len(symbols) - 1):
                rank = self.merge_ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_idx = i
            if best_idx == -1:
                break
            left = symbols[best_idx]
            right = symbols[best_idx + 1]
            merged = left + right
            nxt: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == left and symbols[i + 1] == right:
                    nxt.append(merged)
                    i += 2
                else:
                    nxt.append(symbols[i])
                    i += 1
            symbols = nxt
        return symbols

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for piece in self.pre_tokenize(text):
            for tok in self._encode_piece(piece):
                tid = self.stoi.get(tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in tok:
                        cid = self.stoi.get(ch)
                        if cid is not None:
                            ids.append(cid)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], include_special: bool = False) -> str:
        out: list[str] = []
        for tid in ids:
            if 0 <= tid < len(self.vocab):
                if not include_special and tid in (self.pad_id, self.bos_id, self.eos_id):
                    continue
                out.append(self.vocab[tid])
        return "".join(out)

    def format_token(self, tid: int) -> str:
        if tid == self.pad_id:
            return "⟨PAD⟩"
        if tid == self.bos_id:
            return "⟨BOS⟩"
        if tid == self.eos_id:
            return "⟨EOS⟩"
        return self.vocab[tid].replace(" ", "·").replace("\n", "↵")


def layer_norm(x: list[float], gamma: list[float], beta: list[float], t_len: int, d: int, eps: float = 1e-5) -> list[float]:
    out = [0.0] * (t_len * d)
    for t in range(t_len):
        off = t * d
        mean = sum(x[off : off + d]) / d
        var = sum((x[off + j] - mean) ** 2 for j in range(d)) / d
        r = 1.0 / math.sqrt(var + eps)
        for j in range(d):
            out[off + j] = (x[off + j] - mean) * r * gamma[j] + beta[j]
    return out


def linear(x: list[float], w: list[float], b: list[float], t_len: int, in_d: int, out_d: int) -> list[float]:
    out = [0.0] * (t_len * out_d)
    for t in range(t_len):
        x_off = t * in_d
        o_off = t * out_d
        for o in range(out_d):
            out[o_off + o] = b[o]
        for i in range(in_d):
            xv = x[x_off + i]
            w_off = i * out_d
            for o in range(out_d):
                out[o_off + o] += xv * w[w_off + o]
    return out


class MicroGPTPython:
    """Motor Pre-Norm GPT con paridad numérica 1:1 frente a src/transformer.js."""

    def __init__(self, model_json: dict[str, Any]) -> None:
        self.config = dict(model_json["config"])
        weights_raw = model_json["weights"]
        self.w = {name: dequantize_int16_b64(blob) for name, blob in weights_raw.items()}

    def forward(self, token_ids: list[int]) -> dict[str, Any]:
        cfg = self.config
        d_model = cfg["dModel"]
        n_layers = cfg["nLayers"]
        n_heads = cfg["nHeads"]
        head_dim = d_model // n_heads
        d_ff = cfg["dFF"]
        block_size = cfg["blockSize"]
        vocab_size = cfg["vocabSize"]
        inv_sqrt = 1.0 / math.sqrt(head_dim)

        t_len = min(len(token_ids), block_size)
        ids = token_ids[-t_len:]

        wte = self.w["wte"]
        wpe = self.w["wpe"]
        x = [0.0] * (t_len * d_model)
        for t in range(t_len):
            tid = ids[t]
            for d in range(d_model):
                x[t * d_model + d] = wte[tid * d_model + d] + wpe[t * d_model + d]

        stages: list[tuple[str, list[float]]] = [("Embedding", list(x))]

        for l in range(n_layers):
            p = f"L{l}"
            x_in = x
            ln1 = layer_norm(x_in, self.w[f"{p}.ln1.gamma"], self.w[f"{p}.ln1.beta"], t_len, d_model)
            q = linear(ln1, self.w[f"{p}.attn.wq"], self.w[f"{p}.attn.bq"], t_len, d_model, d_model)
            k = linear(ln1, self.w[f"{p}.attn.wk"], self.w[f"{p}.attn.bk"], t_len, d_model, d_model)
            v = linear(ln1, self.w[f"{p}.attn.wv"], self.w[f"{p}.attn.bv"], t_len, d_model, d_model)

            ctx = [0.0] * (t_len * d_model)
            for h in range(n_heads):
                h_off = h * head_dim
                for t in range(t_len):
                    q_row = t * d_model + h_off
                    scores = []
                    max_sc = -math.inf
                    for s in range(t + 1):
                        k_row = s * d_model + h_off
                        dot = sum(q[q_row + j] * k[k_row + j] for j in range(head_dim))
                        sc = dot * inv_sqrt
                        scores.append(sc)
                        if sc > max_sc:
                            max_sc = sc
                    exps = [math.exp(sc - max_sc) for sc in scores]
                    inv_sum = 1.0 / sum(exps)
                    weights = [e * inv_sum for e in exps]

                    c_row = t * d_model + h_off
                    for s, wt in enumerate(weights):
                        v_row = s * d_model + h_off
                        for j in range(head_dim):
                            ctx[c_row + j] += wt * v[v_row + j]

            attn_out = linear(ctx, self.w[f"{p}.attn.wo"], self.w[f"{p}.attn.bo"], t_len, d_model, d_model)
            post_attn = [x_in[i] + attn_out[i] for i in range(len(x_in))]
            stages.append((f"Capa {l + 1} · Atención", post_attn))

            ln2 = layer_norm(post_attn, self.w[f"{p}.ln2.gamma"], self.w[f"{p}.ln2.beta"], t_len, d_model)
            mlp_pre = linear(ln2, self.w[f"{p}.mlp.w1"], self.w[f"{p}.mlp.b1"], t_len, d_model, d_ff)
            mlp_act = [gelu(val) for val in mlp_pre]
            mlp_out = linear(mlp_act, self.w[f"{p}.mlp.w2"], self.w[f"{p}.mlp.b2"], t_len, d_ff, d_model)
            post_mlp = [post_attn[i] + mlp_out[i] for i in range(len(post_attn))]
            stages.append((f"Capa {l + 1} · MLP", post_mlp))
            x = post_mlp

        ln_f = layer_norm(x, self.w["lnf.gamma"], self.w["lnf.beta"], t_len, d_model)
        logits = linear(ln_f, self.w["wlm"], self.w["blm"], t_len, d_model, vocab_size)
        last_off = (t_len - 1) * vocab_size
        last_logits = logits[last_off : last_off + vocab_size]
        last_probs = softmax(last_logits)
        return {
            "ids": ids,
            "T": t_len,
            "logits": logits,
            "last_logits": last_logits,
            "last_probs": last_probs,
            "stages": stages,
        }

    def logit_lens(self, trace: dict[str, Any], pos: int | None = None, top_n: int = 3) -> list[dict[str, Any]]:
        cfg = self.config
        d_model = cfg["dModel"]
        vocab_size = cfg["vocabSize"]
        t = trace["T"] - 1 if pos is None else max(0, min(pos, trace["T"] - 1))

        out = []
        for name, arr in trace["stages"]:
            vec = arr[t * d_model : (t + 1) * d_model]
            ln = layer_norm(vec, self.w["lnf.gamma"], self.w["lnf.beta"], 1, d_model)
            lg = linear(ln, self.w["wlm"], self.w["blm"], 1, d_model, vocab_size)
            pr = softmax(lg)
            ranked = sorted(range(vocab_size), key=lambda v: pr[v], reverse=True)[:top_n]
            out.append({"stage": name, "top": [(v, pr[v], lg[v]) for v in ranked]})
        return out


def load_preset(presets_path: pathlib.Path, preset_id: str) -> tuple[dict[str, Any], BPETokenizer, MicroGPTPython]:
    data = json.loads(presets_path.read_text(encoding="utf-8"))
    if preset_id not in data["presets"]:
        raise SystemExit(f"Preset desconocido: {preset_id}. Disponibles: {', '.join(data['presets'])}")
    preset = data["presets"][preset_id]
    tok = BPETokenizer(preset["tokenizer"]["vocab"], preset["tokenizer"]["merges"])
    model = MicroGPTPython(preset["model"])
    return preset, tok, model


def main() -> None:
    default_presets = pathlib.Path(__file__).resolve().parent.parent / "data" / "presets.json"
    parser = argparse.ArgumentParser(description="Motor CLI de referencia en Python para Micro-GPT · Caja de Cristal")
    parser.add_argument("--presets", type=pathlib.Path, default=default_presets, help="Ruta a data/presets.json")
    parser.add_argument("--preset", default="codigo-js", help="ID del preset (codigo-js, prosa-es, codigo-py)")
    parser.add_argument("--prompt", default=None, help="Texto de entrada (acepta \\n escapados)")
    parser.add_argument("--steps", type=int, default=8, help="Número de tokens greedy a generar")
    parser.add_argument("--logit-lens", action="store_true", help="Mostrar cristalización Logit Lens por etapa")
    parser.add_argument("--dump-logits", action="store_true", help="Imprimir IDs y logits finales en JSON (para pruebas de paridad)")
    args = parser.parse_args()

    preset, tok, model = load_preset(args.presets, args.preset)
    prompt = preset["defaultPrompt"] if args.prompt is None else args.prompt.replace("\\n", "\n")
    ids = tok.encode(prompt, add_bos=True)
    trace = model.forward(ids)

    if args.dump_logits:
        payload = {
            "preset": args.preset,
            "ids": trace["ids"],
            "last_logits": trace["last_logits"],
            "last_probs": trace["last_probs"],
        }
        sys.stdout.write(json.dumps(payload))
        return

    print(f"=== Micro-GPT Python CLI · preset={args.preset} · V={tok.vocab_size} ===")
    print(f"Prompt ({len(ids)} tokens BPE): {[tok.format_token(i) for i in ids]}")

    if args.logit_lens:
        print("\nLogit Lens (última posición):")
        for row in model.logit_lens(trace, top_n=3):
            cands = ", ".join(f"{tok.format_token(v)} {p * 100:.1f}%" for v, p, _ in row["top"])
            print(f"  {row['stage']:<22} -> {cands}")

    seq = list(ids)
    for _ in range(max(0, args.steps)):
        tr = model.forward(seq)
        best = max(range(len(tr["last_probs"])), key=lambda v: tr["last_probs"][v])
        if best == tok.eos_id:
            break
        seq.append(best)

    print("\nGeneración greedy:")
    print(tok.decode(seq))


if __name__ == "__main__":
    main()
