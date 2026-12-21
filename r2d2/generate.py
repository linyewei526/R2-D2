"""Regenerate Open-PerfectBlend assistant turns with the non-thinking Qwen3 template."""

import argparse
import itertools
import json
import os

from .paths import external, model_path
from .runtime import LOCK_ROOT, HeldLock, dump, lease_port, read


def source_rows(root, limit):
    import numpy as np
    import pyarrow.parquet as pq

    shards = sorted((root / "data").glob("train*.parquet")) or sorted(root.glob("train*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No training shards in {root}")
    size = sum(pq.ParquetFile(p).metadata.num_rows for p in shards)
    # Same seed-42 train/holdout split, traversed in file order for streaming.
    holdout = set(np.random.default_rng(42).permutation(size)[: int(np.ceil(size * 0.05))].tolist())
    index = count = 0
    for path in shards:
        for batch in pq.ParquetFile(path).iter_batches(256, columns=["conversations"]):
            for row in batch.to_pylist():
                ordinal = index
                index += 1
                if ordinal in holdout:
                    continue
                mapping = {"human": "user", "gpt": "assistant", "system": "system"}
                turns = [
                    dict(
                        role=mapping.get(m.get("from"), m.get("role", "unknown")),
                        content=m.get("value", m.get("content")),
                    )
                    for m in row["conversations"]
                ]
                yield dict(id=ordinal, ordinal=count, conversations=turns)
                count += 1
                if limit and count >= limit:
                    return


def complete_batch(engine, tok, records, cap, context):
    states = [
        dict(id=r["id"], ordinal=r["ordinal"], conversations=[], status="success") for r in records
    ]
    pending = []
    for r, s in zip(records, states):
        turns = [x for x in r["conversations"] if x["role"] != "assistant"]
        if (
            not any(x["role"] == "user" for x in turns)
            or any(
                x["role"] not in {"system", "user"} or not isinstance(x["content"], str) for x in turns
            )
            or (r["conversations"] and r["conversations"][0]["role"] == "assistant")
        ):
            s.update(status="skipped", reason="invalid conversation")
        pending.append(iter(turns))
    while True:
        active = []
        inputs = []
        settings = []
        for s, it in zip(states, pending):
            if s["status"] != "success":
                continue
            for msg in it:
                s["conversations"].append(msg)
                if msg["role"] == "user":
                    ids = tok.apply_chat_template(
                        s["conversations"],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                        return_dict=False,
                    )
                    remaining = context - len(ids) - 1
                    if remaining < 1:
                        s.update(status="skipped", reason="prompt exceeds context")
                        break
                    active.append(s)
                    inputs.append(ids)
                    settings.append(
                        dict(
                            temperature=0.7,
                            top_p=0.8,
                            top_k=20,
                            min_p=0.0,
                            max_new_tokens=min(cap, remaining),
                        )
                    )
                    break
        if not active:
            break
        results = engine.generate(input_ids=inputs, sampling_params=settings)
        if len(results) != len(active):
            raise RuntimeError("engine returned incomplete batch")
        for s, v in zip(active, results):
            answer = v["text"]
            if not answer.strip() or any(tag in answer for tag in ("<think>", "</think>")):
                s.update(status="skipped", reason="empty answer or thinking markers")
            else:
                s["conversations"].append(dict(role="assistant", content=answer))
    return states


def generate(a):
    import sglang as sgl
    from transformers import AutoTokenizer

    path = a.output / "train.jsonl"
    config = {"target": str(a.target), "data": str(a.data), "limit": a.limit, "cap": a.max_new_tokens}
    meta = a.output / "generation.json"
    if meta.exists():
        if read(meta) != config:
            raise ValueError("Generation configuration changed. Choose another --output.")
    elif path.exists():
        raise FileExistsError(path)
    dump(meta, config)
    if (a.output / "complete.json").exists() and path.is_file():
        print(path, read(a.output / "complete.json"))
        return
    count = success = 0
    if path.exists():
        with path.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                item = json.loads(line)
                if item["ordinal"] != count:
                    raise ValueError("Out-of-order journal")
                count += 1
                success += item["status"] == "success"
    rows = itertools.islice(source_rows(a.data, a.limit), count, None)
    tok = AutoTokenizer.from_pretrained(a.target, local_files_only=True)
    context = read(a.target / "config.json")["max_position_embeddings"]
    port, lock = lease_port()
    with lock:
        engine = sgl.Engine(
            model_path=str(a.target),
            tp_size=1,
            dtype="bfloat16",
            attention_backend="flashinfer",
            port=port,
            mem_fraction_static=0.72,
            max_running_requests=a.batch_size,
            random_seed=42,
            log_level="warning",
        )
        try:
            with path.open("a", buffering=1) as stream:
                while batch := list(itertools.islice(rows, a.batch_size)):
                    for sample in complete_batch(engine, tok, batch, a.max_new_tokens, context):
                        stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        count += 1
                        success += sample["status"] == "success"
                    print("regenerated", count, "usable", success, flush=True)
        finally:
            engine.shutdown()
    if not success:
        raise ValueError("No generated samples")
    dump(a.output / "complete.json", dict(inputs=count, success=success))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=model_path, required=True)
    p.add_argument("--data", type=external, required=True)
    p.add_argument("--output", type=external, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if min(args.batch_size, args.max_new_tokens, args.limit if args.limit is not None else 1) < 1:
        p.error("Limits must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        TRITON_CACHE_DIR=str(args.output / "cache"),
        TOKENIZERS_PARALLELISM="false",
    )
    with (
        HeldLock(args.output / ".writer", "generation"),
        HeldLock(LOCK_ROOT / f"gpu_{args.gpu}.lock", "GPU"),
    ):
        generate(args)


if __name__ == "__main__":
    main()
