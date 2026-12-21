"""Read public benchmark prompts offline from their cloned dataset directories."""

import json
from dataclasses import dataclass

SOURCES = {
    "gsm8k": ("openai/gsm8k", "main/test", "main/test-*.parquet"),
    "humaneval": ("openai/openai_humaneval", "test", "openai_humaneval/test-*.parquet"),
    "math500": ("HuggingFaceH4/MATH-500", "test", "test.jsonl"),
    "aime25": ("MathArena/aime_2025", "AIME I + II, train storage split", "data/train-*.parquet"),
    "mbpp": ("google-research-datasets/mbpp", "sanitized/test", "sanitized/test-*.parquet"),
    "livecodebench": ("livecodebench/code_generation_lite", "release_v6", None),
    "mt-bench": ("HuggingFaceH4/mt_bench_prompts", "raw LMSYS questions", "raw/question.jsonl"),
    "alpaca": ("tatsu-lab/alpaca", "train instructions", "data/train-*.parquet"),
    "arena-hard": (
        "lmarena-ai/arena-hard-auto-v0.1",
        "v0.1, train storage split",
        "data/train-*.parquet",
    ),
}


@dataclass(frozen=True)
class Prompt:
    sample_id: str
    turns: tuple[str, ...]


def paths_for(dataset, datasets_root):
    source, split, pattern = SOURCES[dataset]
    name = source.split("/")[-1]
    checkout = datasets_root / name

    for root in (checkout, checkout / name, datasets_root / source):
        if dataset == "livecodebench":
            paths = [root / ("test.jsonl" if i == 1 else f"test{i}.jsonl") for i in range(1, 7)]
            if all(p.is_file() for p in paths):
                return source, split, paths
        else:
            paths = sorted(root.glob(pattern))
            if paths:
                return source, split, paths
    raise FileNotFoundError(f"missing {source} files in {checkout}")


def iter_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def format_prompt(dataset, row, index):
    id_fields = ("question_id", "problem_idx", "task_id", "prompt_id", "unique_id")
    identity = next((row[key] for key in id_fields if key in row), index)
    if dataset in ("mt-bench", "arena-hard"):
        turns = row.get("turns", row.get("prompt"))
        if not isinstance(turns, list):
            raise ValueError(f"{dataset} has no conversation for {identity}")
        users = tuple(x["content"] if isinstance(x, dict) else x for x in turns)
        if dataset == "mt-bench" and len(users) != 2:
            raise ValueError(f"MT-Bench question {identity} does not have two turns")
    elif dataset == "alpaca":
        instruction = row["instruction"].strip()
        context = (row.get("input") or "").strip()
        users = (f"{instruction}\n\n{context}" if context else instruction,)
    elif dataset == "mbpp":
        description = row.get("prompt", row.get("text"))
        tests = "\n".join(row["test_list"])
        users = (
            f"Write a Python function to solve the following task.\n\n{description}\n\nExamples:\n{tests}",
        )
    elif dataset == "livecodebench":
        starter = (row.get("starter_code") or "").strip()
        appendix = (
            "\n\nUse this starter code:\n```python\n" + starter + "\n```"
            if starter
            else "\n\nRead input from standard input and write output to standard output."
        )
        users = ("Write a Python solution.\n\n" + row["question_content"].strip() + appendix,)
    elif dataset == "gsm8k":
        users = (row["question"].strip() + "\n\nGive the final numerical answer as a boxed value.",)
    elif dataset == "humaneval":
        users = (
            "Complete the following Python function. Return Python code.\n\n```python\n"
            + row["prompt"]
            + "\n```",
        )
    else:
        users = (row["problem"].strip() + "\n\nGive the final answer as a boxed value.",)
    if not users or any(not isinstance(x, str) or not x.strip() for x in users):
        raise ValueError(f"empty or invalid prompt for {dataset}:{identity}")
    return Prompt(str(identity), users)


def prompts(dataset, root, limit=None):
    import pyarrow.parquet as pq

    _, _, paths = paths_for(dataset, root)
    count = 0
    for path in paths:
        rows = (
            (
                row
                for batch in pq.ParquetFile(path).iter_batches(batch_size=256)
                for row in batch.to_pylist()
            )
            if path.suffix == ".parquet"
            else iter_jsonl(path)
        )
        for row in rows:
            yield format_prompt(dataset, row, count)
            count += 1
            if limit and count >= limit:
                return
    if not count:
        raise ValueError(f"No examples for {dataset}")
