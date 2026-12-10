"""Train-only BPE preparation and reproducible mixed text/graph batches."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_data(
    source: Path, destination: Path, vocab_size: int = 2048, node_count: int = 128
) -> dict:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    destination.mkdir(parents=True, exist_ok=True)
    special = ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "[EDGE]", "[END]", "[QUERY]", "[ANSWER]"]
    special += [f"[HOPS_{h}]" for h in range(1, 17)]
    special += [f"[NODE_{n}]" for n in range(node_count)]
    if vocab_size < len(special) + 256:
        raise ValueError("vocabulary too small for byte alphabet and special tokens")
    if vocab_size > 65536:
        raise ValueError("uint16 corpus format supports at most 65536 tokens")
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    # Validation and test text must never enter tokenizer fitting.
    tokenizer.train([str(source / "train.txt")], trainer=trainer)
    tokenizer.save(str(destination / "tokenizer.json"))
    manifest = {
        "format": 1,
        "tokenizer_training_split": "train",
        "node_count": node_count,
        "vocab_size": tokenizer.get_vocab_size(),
        "tokenizer_sha256": digest(destination / "tokenizer.json"),
        "special_ids": {token: tokenizer.token_to_id(token) for token in special},
        "sources": {},
        "graph_split": "SHA256(canonical input token ids + answer) modulo 100: train<80, valid80..89, test90..99",
        "test_accessed": False,
    }
    for split in ("train", "valid"):
        path = source / f"{split}.txt"
        encoded = np.array(tokenizer.encode(path.read_text()).ids, dtype=np.uint16)
        np.save(destination / f"{split}.npy", encoded)
        manifest["sources"][split] = {
            "sha256": digest(path),
            "bytes": path.stat().st_size,
            "tokens": len(encoded),
        }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class TextData:
    def __init__(self, root: Path):
        self.root = root
        self.manifest = json.loads((root / "manifest.json").read_text())
        if digest(root / "tokenizer.json") != self.manifest["tokenizer_sha256"]:
            raise ValueError("tokenizer hash mismatch")
        self.ids = self.manifest["special_ids"]
        self.nodes = [self.ids[f"[NODE_{n}]"] for n in range(self.manifest["node_count"])]
        self.text = {s: np.load(root / f"{s}.npy", mmap_mode="r") for s in ("train", "valid")}

    def lm_batch(
        self, split: str, length: int, batch: int, seed: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        tokens = self.text[split]
        if length + 1 > len(tokens):
            raise ValueError("text split shorter than requested context")
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, len(tokens) - length, size=batch)
        samples = np.stack([tokens[start : start + length + 1] for start in starts]).astype(
            np.int64
        )
        return (
            torch.from_numpy(samples[:, :-1].copy()),
            torch.from_numpy(samples[:, 1:].copy()),
            torch.ones(batch, length, dtype=torch.bool),
        )

    @staticmethod
    def graph_split(tokens: list[int], answer: int) -> tuple[str, str]:
        encoded = np.asarray(tokens + [answer], dtype="<u4").tobytes()
        hexdigest = hashlib.sha256(encoded).hexdigest()
        bucket = int(hexdigest[:8], 16) % 100
        return ("train" if bucket < 80 else "valid" if bucket < 90 else "test"), hexdigest

    def graph_batch(
        self, split: str, length: int, hops: int, batch: int, seed: int
    ) -> tuple[Tensor, Tensor, Tensor, list[str]]:
        if split not in ("train", "valid", "test") or not 1 <= hops <= 16:
            raise ValueError("invalid split or hops")
        rng = random.Random(seed)
        count = min(len(self.nodes), (length - 5) // 4)
        if count < hops or count < 2:
            raise ValueError("context too short for graph task")
        examples, labels, hashes = [], [], []
        while len(examples) < batch:
            cycle = rng.sample(self.nodes, len(self.nodes))
            successor = dict(zip(cycle, cycle[1:] + cycle[:1]))
            query = rng.choice(cycle)
            path, cursor = [], query
            for _ in range(hops):
                path.append(cursor)
                cursor = successor[cursor]
            candidates = [node for node in cycle if node not in path]
            keys = path + rng.sample(candidates, count - len(path))
            rng.shuffle(keys)
            prefix = [self.ids["[BOS]"]]
            for key in keys:
                prefix += [key, self.ids["[EDGE]"], successor[key], self.ids["[END]"]]
            prefix += [self.ids["[QUERY]"], query, self.ids[f"[HOPS_{hops}]"], self.ids["[ANSWER]"]]
            assigned, hexdigest = self.graph_split(prefix, cursor)
            if assigned != split:
                continue
            examples.append(prefix)
            labels.append(cursor)
            hashes.append(hexdigest)
        tokens = torch.full((batch, length), self.ids["[PAD]"], dtype=torch.long)
        mask = torch.zeros_like(tokens, dtype=torch.bool)
        for index, prefix in enumerate(examples):
            tokens[index, : len(prefix)] = torch.tensor(prefix)
            mask[index, : len(prefix)] = True
        return tokens, torch.tensor(labels), mask, hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--node-count", type=int, default=128)
    args = parser.parse_args()
    print(
        json.dumps(prepare_data(args.source, args.out, args.vocab_size, args.node_count), indent=2)
    )


if __name__ == "__main__":
    main()
