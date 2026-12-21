"""Sweep one or more decoding methods over local benchmarks at concurrency one."""

import argparse
import csv
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from . import runtime as rt
from .benchmarks import SOURCES, paths_for, prompts
from .paths import external, model_path

METHODS = ("ar", "dspark", "r2d2")


def positive(x):
    if int(x) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(x)


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=model_path, required=True)
    p.add_argument("--first", type=model_path)
    p.add_argument("--second", type=model_path)
    p.add_argument("--data", type=external, required=True)
    p.add_argument("--output", type=external, required=True)
    p.add_argument("--methods", nargs="+", type=str.lower, choices=METHODS, default=METHODS)
    p.add_argument("--temperatures", nargs="+", type=float, choices=(0.0, 1.0), default=(0, 1))
    p.add_argument("--benchmarks", nargs="+", choices=tuple(SOURCES), default=tuple(SOURCES))
    p.add_argument("--gpu", default=0, type=int)
    p.add_argument("--limit", type=positive)
    p.add_argument("--max-new-tokens", type=positive, default=1024)
    p.add_argument("--context-length", type=positive, default=8192)
    p.add_argument("--mem-fraction", type=float, default=0.70)
    args = p.parse_args(argv)
    if not args.first and set(args.methods) - {"ar"}:
        p.error("--first is required for DSpark and R2-D2")
    if not args.second and "r2d2" in args.methods:
        p.error("--second is required for R2-D2")
    if not 0 < args.mem_fraction < 1:
        p.error("Invalid memory fraction")
    args.temperatures = list(map(int, args.temperatures))
    for key in ("methods", "benchmarks", "temperatures"):
        setattr(args, key, list(dict.fromkeys(getattr(args, key))))
    return args


def serve(args, method, t, port, tmp):
    for k in list(os.environ):
        if k.startswith(("R2D2_", "SGLANG_DSPARK_", "SGLANG_RAGGED_VERIFY_")):
            del os.environ[k]
    os.environ.update(R2D2_TEMP=str(t), R2D2_RECEIPTS=str(tmp / "receipts.jsonl"))
    cmd = [
        sys.executable,
        "-m",
        "r2d2.server",
        "--model-path",
        str(args.target),
        "--host",
        rt.HTTP_HOST,
        "--port",
        str(port),
        "--tp-size",
        "1",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "flashinfer",
        "--cuda-graph-max-bs-decode",
        "1",
        "--cuda-graph-backend-prefill=disabled",
        "--mem-fraction-static",
        str(args.mem_fraction),
        "--random-seed",
        "42",
        "--page-size",
        "1",
        "--max-running-requests",
        "1",
        "--context-length",
        str(args.context_length),
        "--file-storage-path",
        str(tmp / "storage"),
    ]
    if method != "ar":
        cmd += [
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-draft-model-path",
            str(args.first),
            "--speculative-dspark-block-size",
            "16",
            "--speculative-num-draft-tokens",
            "17",
            "--speculative-draft-attention-backend",
            "flashinfer",
        ]
        os.environ["SGLANG_DSPARK_FOLDED_PROPOSAL"] = "1"
    if method == "r2d2":
        os.environ["R2D2_SECOND"] = str(args.second)
    return cmd


def read_receipt(stream):
    """Wait for the scheduler's final line, which can arrive after the last HTTP chunk."""
    deadline = time.monotonic() + 5
    line = ""
    while time.monotonic() < deadline:
        line += stream.readline()
        if line.endswith("\n"):
            return json.loads(line)
        time.sleep(0.002)
    raise RuntimeError("Timed out reading completed decode metadata")


def evaluate(args, tokenizer, ds, method, t, out):
    """Resume at a complete question. Both MT-Bench turns use the same conversation."""
    settings = SimpleNamespace(
        mode="ar" if method == "ar" else "dspark-static",
        gpu_id=args.gpu,
        dataset=ds,
        temperature=t,
        top_p=1.0,
        top_k=-1 if t else 1,
        seed=42,
        request_timeout=600,
    )
    journal = out / "requests.jsonl"
    entries = []
    if journal.exists():
        with journal.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                entries.append(json.loads(line))
    panel = list(prompts(ds, args.data, args.limit))

    def question(port, i, warm=False):
        conv = []
        rows = []
        for n, text in enumerate(panel[i].turns):
            conv.append(dict(role="user", content=text))
            prompt = tokenizer.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            reply, tpot = rt.send_request(
                port,
                SimpleNamespace(index=2 * i + n),
                prompt,
                settings,
                32 if warm else args.max_new_tokens,
                warm,
            )
            meta = reply["meta_info"]
            if (meta.get("finish_reason") or {}).get("type") == "abort":
                raise RuntimeError(f"Aborted response: {meta['finish_reason']}")
            conv.append(dict(role="assistant", content=reply["text"]))
            rows.append(
                (meta["id"], int(meta["completion_tokens"]), int(meta.get("spec_verify_ct") or 0), tpot)
            )
        return rows

    if len(entries) < len(panel):
        with tempfile.TemporaryDirectory(prefix="r2d2-") as tmpdir:
            tmp = Path(tmpdir)
            port, lease = rt.lease_port()
            with lease:
                cmd = serve(args, method, t, port, tmp)
                proc, log = rt.start_server(settings, cmd, out)
                try:
                    rt.wait_for_server(proc, port, 900)
                    question(port, 0, True)
                    rt.flush_cache(port)
                    with (tmp / "receipts.jsonl").open() as times, journal.open("a", buffering=1) as f:
                        for i in range(len(entries), len(panel)):
                            rows = question(port, i)
                            receipts = {}
                            for _, tokens, v, _ in rows:
                                if tokens <= 1 and not v:
                                    continue
                                rid, *rec = read_receipt(times)
                                receipts[rid] = rec
                            if set(receipts) != {rid for rid, tokens, v, _ in rows if tokens > 1 or v}:
                                raise RuntimeError("Unmatched decode receipt")
                            record = [rows, receipts]
                            entries.append(record)
                            f.write(json.dumps(record) + "\n")
                            if i < 2 or (i + 1) % 20 == 0:
                                print(ds, method, t, i + 1, len(panel), flush=True)
                finally:
                    rt.stop_server(proc, logging.getLogger(__name__))
                    log.close()
    return rt.summarize(
        [r for rows, _ in entries for r in rows],
        {k: v for _, receipts in entries for k, v in receipts.items()},
        method == "ar",
    )


def report(root):
    records = {}
    for f in sorted(root.glob("t*/*/*/metrics.json")):
        _, t, ds, method = f.parent.parts[-4:]
        records[t, ds, method] = rt.read(f)
    tmp = root / "summary.tmp"
    with tmp.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            ["temperature", "benchmark", "method", "TPF", "TPOT_ms", "cycle_ms", "speedup_vs_AR"]
        )
        groups = {}

        def emit(t, ds, m, values):
            writer.writerow([t[1:], ds, m, *["" if x is None else f"{x:.6f}" for x in values]])

        for (t, ds, m), r in records.items():
            ar = records.get((t, ds, "ar"))
            v = [
                r["tpf"],
                r["tpot_ms"],
                r["loop_ms"],
                ar["tpot_ms"] / r["tpot_ms"] if ar and ar["tpot_ms"] and r["tpot_ms"] else None,
            ]
            groups.setdefault((t, m), []).append(v)
            emit(t, ds, m, v)
        for (t, m), group in groups.items():
            if len(group) == len(SOURCES):
                emit(t, "average", m, [fmean(x) if None not in x else None for x in zip(*group)])
    tmp.replace(root / "summary.csv")


def main():
    args = options()
    rt.install_signal_handlers()
    for ds in args.benchmarks:
        paths_for(ds, args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(TOKENIZERS_PARALLELISM="false", TRITON_CACHE_DIR=str(args.output / "cache"))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    with (
        rt.HeldLock(rt.LOCK_ROOT / f"gpu_{args.gpu}.lock", "GPU"),
        rt.HeldLock(args.output / ".writer", "output"),
    ):
        for ds in args.benchmarks:
            for t in args.temperatures:
                for method in args.methods:
                    root = args.output / f"t{t}" / ds / method
                    root.mkdir(parents=True, exist_ok=True)
                    cfg = {
                        k: str(v)
                        for k, v in vars(args).items()
                        if k
                        not in (
                            "gpu",
                            "temperatures",
                            "methods",
                            "benchmarks",
                            "output",
                            "first",
                            "second",
                        )
                    }
                    if method != "ar":
                        cfg["first"] = str(args.first)
                    if method == "r2d2":
                        cfg["second"] = str(args.second)
                    for other in root.parent.glob("*/config.json"):
                        existing = rt.read(other)
                        if any(cfg[k] != existing[k] for k in cfg.keys() & existing.keys()):
                            raise ValueError(
                                f"Cannot compare different settings with {other}. Choose a new --output."
                            )
                    if (root / "config.json").exists() and rt.read(root / "config.json") != cfg:
                        raise ValueError(f"Run configuration changed, choose another --output: {root}")
                    rt.dump(root / "config.json", cfg)
                    if not (root / "metrics.json").exists():
                        print("Starting", ds, method, t, flush=True)
                        result = evaluate(args, tok, ds, method, t, root)
                        rt.dump(root / "metrics.json", result)
                    report(args.output)
                    print(ds, method, t, rt.read(root / "metrics.json"), flush=True)


if __name__ == "__main__":
    main()
