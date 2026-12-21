"""SGLang lifecycle and streaming request logic for concurrency one."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import logging
import os
import signal
import socket
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Any, TextIO

import requests

LOCK_ROOT = Path(tempfile.gettempdir()) / "dspark_eval_locks"
HTTP_HOST = socket.gethostbyname("localhost")


class HeldLock:
    def __init__(self, path: Path, description: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.description = description
        self.handle: TextIO = path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.handle.close()
            raise RuntimeError(f"{description} is already reserved: {path}") from error
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "created_at": datetime.now().astimezone().isoformat(),
                }
            )
        )
        self.handle.flush()

    def close(self) -> None:
        if not self.handle.closed:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()

    def __enter__(self) -> "HeldLock":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class HeldLocks:
    def __init__(self, locks: list[HeldLock]):
        self.locks = locks

    def close(self) -> None:
        for lock in reversed(self.locks):
            lock.close()

    def __enter__(self) -> "HeldLocks":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def lease_port():
    for _ in range(50):
        with socket.socket() as s:
            s.bind(("localhost", 0))
            port = s.getsockname()[1]
        if port + 10000 > 65535 or not port_is_free("localhost", port + 10000):
            continue
        primary = None
        try:
            primary = HeldLock(LOCK_ROOT / f"port_{port}.lock", str(port))
            return port, HeldLocks(
                [primary, HeldLock(LOCK_ROOT / f"port_{port + 10000}.lock", str(port + 10000))]
            )
        except RuntimeError:
            if primary:
                primary.close()
    raise RuntimeError("No available port pair")


def start_server(
    args: argparse.Namespace,
    command: list[str],
    result_dir: Path,
) -> tuple[subprocess.Popen[str], TextIO]:
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu_id),
            "PYTHONDONTWRITEBYTECODE": "1",
            "TRITON_CACHE_DIR": os.environ.get(
                "TRITON_CACHE_DIR", str(result_dir.parent / "triton_cache")
            ),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    if args.mode == "dspark-static":
        environment["SGLANG_RAGGED_VERIFY_MODE"] = "static"
    else:
        environment.pop("SGLANG_RAGGED_VERIFY_MODE", None)
    server_log = (result_dir / "server.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        env=environment,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    return process, server_log


def wait_for_server(
    process: subprocess.Popen[str],
    port: int,
    timeout_seconds: float,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    health_url = f"http://{HTTP_HOST}:{port}/health"
    last_error = "server did not answer"
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(f"SGLang exited during startup with code {return_code}")
        try:
            response = requests.get(health_url, timeout=2)
            if response.ok:
                return
            last_error = f"HTTP {response.status_code}"
        except requests.RequestException as error:
            last_error = str(error)
        time.sleep(1)
    raise TimeoutError(f"SGLang did not become healthy within {timeout_seconds}s: {last_error}")


def stop_server(process: subprocess.Popen[str] | None, logger: logging.Logger) -> None:
    if process is None or process.poll() is not None:
        return
    logger.info("Stopping SGLang process group pid=%s", process.pid)
    for sig, timeout in (
        (signal.SIGINT, 20),
        (signal.SIGTERM, 10),
        (signal.SIGKILL, 5),
    ):
        if process.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            process.send_signal(sig) if sig == signal.SIGINT else os.killpg(process.pid, sig)
        try:
            process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            continue


def flush_cache(port: int) -> None:
    response = requests.get(f"http://{HTTP_HOST}:{port}/flush_cache", timeout=60)
    response.raise_for_status()


def send_request(
    port: int,
    sample,
    rendered_prompt: str,
    args: argparse.Namespace,
    max_new_tokens: int,
    warmup: bool = False,
) -> tuple[dict[str, Any], float | None]:
    started = time.perf_counter()
    latest_payload: dict[str, Any] = {}
    ttft_seconds: float | None = None
    with requests.post(
        f"http://{HTTP_HOST}:{port}/generate",
        json={
            "text": rendered_prompt,
            "rid": f"{'warmup' if warmup else 'eval'}-{args.dataset}-{sample.index}",
            "sampling_params": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "max_new_tokens": max_new_tokens,
                "sampling_seed": (args.seed + sample.index) % (2**31),
            },
            "stream": True,
        },
        timeout=args.request_timeout,
        stream=True,
    ) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines(chunk_size=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(b"data: "):
                line = line[6:]
            if line == b"[DONE]":
                continue
            payload = json.loads(line)
            if isinstance(payload, list):
                if len(payload) != 1:
                    raise ValueError(f"Unexpected streamed response list length: {len(payload)}")
                payload = payload[0]
            if not isinstance(payload, dict):
                raise TypeError("SGLang streamed a non-object response")
            latest_payload = payload
            metadata = payload.get("meta_info", {}) or {}
            if ttft_seconds is None and int(metadata.get("completion_tokens", 0) or 0) > 0:
                ttft_seconds = time.perf_counter() - started
    latency = time.perf_counter() - started
    if not latest_payload:
        raise ValueError("SGLang stream ended without a response payload")
    metadata = latest_payload.get("meta_info", {}) or {}
    completion_tokens = int(metadata.get("completion_tokens", 0) or 0)
    decode_seconds = max(0.0, latency - ttft_seconds) if ttft_seconds is not None else None
    tpot = (
        decode_seconds / (completion_tokens - 1)
        if decode_seconds is not None and completion_tokens > 1
        else None
    )

    return latest_payload, tpot


def install_signal_handlers() -> None:
    def interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)


def read(path):
    return json.loads(path.read_text())


def dump(path, data):
    tmp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def summarize(rows, receipts, ar):
    tpf, tpot = [], []
    ncycles = seconds = 0
    seen = set()
    for rid, tokens, verifies, latency in rows:
        if rid in seen or tokens < 1:
            raise ValueError(f"Duplicate or empty request {rid}")
        seen.add(rid)
        if latency is not None:
            tpot.append(1000 * latency)
        if rid in receipts:
            duration, count, native = receipts[rid]
            expected = tokens - 1 if ar else verifies
            if not (duration > 0 and count == native == expected and count > 0):
                raise ValueError(
                    f"Decode window mismatch {rid}: {duration}, {count}, {native}, {expected}"
                )
            seconds += duration
            ncycles += count
        elif tokens != 1 or verifies:
            raise ValueError(f"Missing terminal decode receipt {rid}")
        if ar:
            if verifies:
                raise ValueError("AR unexpectedly used a speculative verify")
            tpf.append(1.0)
        elif verifies > 0:
            tpf.append(tokens / verifies)
    if set(receipts) - seen:
        raise ValueError("Unpaired decode receipts")
    return {
        "tpf": fmean(tpf) if tpf else None,
        "tpot_ms": fmean(tpot) if tpot else None,
        "loop_ms": 1000 * seconds / ncycles if ncycles else None,
    }
