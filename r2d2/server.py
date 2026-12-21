"""Read native scheduler coordinates. One extra wall-clock read per finished request."""

import json
import os
import time


def install(destination):
    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
    )

    previous = SchedulerBatchResultProcessor.process_batch_result_decode
    records = open(destination, "a", buffering=1)
    active = None
    first_iter = first_launch = None

    def process(processor, batch, result):
        nonlocal active, first_iter, first_launch
        req = batch.reqs[0]
        if req.finished() or req.is_retracted or not req.rid.startswith("eval-"):
            return previous(processor, batch, result)
        if active is not req:
            params = getattr(req, "sampling_params", None)
            if (
                os.getenv("R2D2_TEMP") == "1"
                and params is not None
                and (params.temperature != 1.0 or params.top_k <= 1 or params.top_p != 1.0)
            ):
                raise RuntimeError("Evaluation request did not enter unrestricted T=1 sampling")
            active = req
            first_iter, first_launch = batch.forward_iter, batch.launch_ts
        output = previous(processor, batch, result)
        if req.finished():
            end = time.monotonic()
            cycles = batch.forward_iter - first_iter + 1
            expected = len(req.output_ids) - 1 if batch.spec_algorithm.is_none() else req.spec_verify_ct
            records.write(json.dumps([req.rid, end - first_launch, cycles, expected]) + "\n")
            active = None
        return output

    SchedulerBatchResultProcessor.process_batch_result_decode = process


def scheduler(*args, **kwargs):
    install(os.environ["R2D2_RECEIPTS"])
    if os.environ.get("R2D2_SECOND"):
        from r2d2.inference.worker import run_scheduler
    else:
        from sglang.srt.managers.scheduler import run_scheduler_process as run_scheduler
    return run_scheduler(*args, **kwargs)


import sys

from sglang.srt.entrypoints.http_server import launch_server
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args
from sglang.srt.utils import kill_process_tree

if __name__ == "__main__":
    load_plugins()
    try:
        launch_server(prepare_server_args(sys.argv[1:]), run_scheduler_process_func=scheduler)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
