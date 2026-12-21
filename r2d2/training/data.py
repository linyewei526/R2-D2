"""Build a disk-backed token index from chat JSONL. Each rank reads just its own records."""

import json

import numpy as np
import torch

from ..runtime import dump, read


def examples(stream):
    for line in stream:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status", "success") != "success":
            continue
        turns = row.get("conversations", row.get("messages"))
        if not turns:
            raise ValueError("Expected a nonempty conversations or messages array")
        yield turns


def encode(tokenizer, turns, max_length):
    # Encode the non-thinking response prefix exactly as at evaluation.
    ids = []
    pending = []
    for msg in turns:
        if msg["role"] != "assistant":
            pending.append(msg)
            continue
        if not pending or pending[-1]["role"] != "user":
            raise ValueError("An assistant response must follow a user message")
        prefix = tokenizer.apply_chat_template(
            pending, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if ids:
            prefix = "\n" + prefix
        ids.extend(-(t + 1) for t in tokenizer.encode(prefix, add_special_tokens=False))
        ids.extend(
            t + 1 for t in tokenizer.encode(msg["content"] + "<|im_end|>", add_special_tokens=False)
        )
        pending = []
        if len(ids) >= max_length:
            break
    values = np.array(ids[:max_length], dtype=np.int32)
    if np.any((values[:-1] > 0) & (values[1:] > 0)):
        return values


def prepare(args):
    from transformers import AutoTokenizer

    root = args.output / "tokens"
    root.mkdir(exist_ok=True)
    info = {
        "file": str(args.data),
        "size": args.data.stat().st_size,
        "modified": args.data.stat().st_mtime_ns,
        "target": str(args.target),
        "max_length": args.max_length,
    }
    if (root / "index.json").exists():
        if read(root / "index.json") != info:
            raise ValueError("Input changed. Use a fresh --output directory.")
        return
    tok = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    offsets = [0]
    with args.data.open() as stream, (root / "tokens.bin").open("wb") as f:
        for n, turns in enumerate(examples(stream)):
            row = encode(tok, turns, args.max_length)
            if row is not None:
                f.write(row.tobytes())
                offsets.append(offsets[-1] + len(row))
            if (n + 1) % 10000 == 0:
                print("Indexed", n + 1, flush=True)
    if len(offsets) < 2:
        raise ValueError("No supervised pairs found within the context window")
    np.save(root / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    dump(root / "index.json", info)


class Corpus:
    def __init__(self, output):
        self.offsets = np.load(output / "tokens/offsets.npy", mmap_mode="r")
        self.data = np.memmap(output / "tokens/tokens.bin", dtype=np.int32, mode="r")
        if len(self.data) != self.offsets[-1]:
            raise ValueError("Incomplete token index")

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        a, b = self.offsets[i : i + 2]
        x = torch.tensor(self.data[a:b], dtype=torch.long)
        return x.abs() - 1, x > 0
