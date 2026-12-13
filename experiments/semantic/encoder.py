"""Frozen rubert-tiny2 encoder for short marketplace text, using PyTorch."""
from functools import lru_cache
import json
from pathlib import Path
import re
import struct
import numpy as np
import torch
import torch.nn.functional as F


class Encoder:
    def __init__(self, directory):
        directory = Path(directory)
        with (directory / "model.safetensors").open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
        self.weights = {}
        for key, spec in header.items():
            if key.startswith("bert.") and spec["dtype"] == "F32":
                array = np.memmap(directory / "model.safetensors", mode="c", dtype="<f4",
                                  offset=8 + size + spec["data_offsets"][0], shape=tuple(spec["shape"]))
                self.weights[key[5:]] = torch.from_numpy(array)
        self.vocab = json.loads((directory / "tokenizer.json").read_text())["model"]["vocab"]
        self.config = json.loads((directory / "config.json").read_text())
        assert self.config["hidden_size"] == 312 and self.config["num_hidden_layers"] == 3

    @lru_cache(100000)
    def pieces(self, token):
        ids = []
        pos = 0
        while pos < len(token):
            for end in range(len(token), pos, -1):
                part = ("" if pos == 0 else "##") + token[pos:end]
                if part in self.vocab:
                    ids.append(self.vocab[part])
                    pos = end
                    break
            else:
                return [self.vocab["[UNK]"]]
        return ids

    def tokenize(self, text):
        ids = []
        for word in re.findall(r"[^\W_]+|[^\s\w]|_", text):
            ids.extend(self.pieces(word) if len(word) <= 100 else [self.vocab["[UNK]"]])
            if len(ids) >= 30:
                break
        return [self.vocab["[CLS]"], *ids[:30], self.vocab["[SEP]"]]

    @torch.inference_mode()
    def encode(self, strings):
        tokens = [self.tokenize(s) for s in strings]
        order = np.argsort([len(t) for t in tokens], kind="stable")
        w = self.weights
        out = np.empty((len(strings), 312), np.float32)

        def linear(x, name):
            return F.linear(x, w[name + ".weight"], w[name + ".bias"])

        def norm(x, name):
            return F.layer_norm(x, (312,), w[name + ".weight"], w[name + ".bias"], 1e-12)

        for i in range(0, len(order), 128):
            idx = order[i:i + 128]
            length = len(tokens[idx[-1]])
            ids = torch.tensor([tokens[j] + [0] * (length - len(tokens[j])) for j in idx])
            x = norm(w["embeddings.word_embeddings.weight"][ids] +
                     w["embeddings.position_embeddings.weight"][:length] +
                     w["embeddings.token_type_embeddings.weight"][0], "embeddings.LayerNorm")
            for layer in range(3):
                k = f"encoder.layer.{layer}."
                q, key, v = [linear(x, k + "attention.self." + n).reshape(
                    len(idx), length, 12, 26).transpose(1, 2) for n in ("query", "key", "value")]
                a = F.scaled_dot_product_attention(q, key, v, attn_mask=(ids != 0)[:, None, None, :])
                a = a.transpose(1, 2).reshape(len(idx), length, 312)
                x = norm(x + linear(a, k + "attention.output.dense"), k + "attention.output.LayerNorm")
                x = norm(x + linear(F.gelu(linear(x, k + "intermediate.dense")), k + "output.dense"),
                         k + "output.LayerNorm")
            out[idx] = F.normalize(x[:, 0], dim=1).numpy()
        return out
