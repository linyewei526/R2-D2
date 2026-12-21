"""Train a DSpark First drafter, R2-D2 Second drafter or both, with local teacher capture."""

import argparse
import json
import math
import os
import pickle
from contextlib import ExitStack
from datetime import timedelta

import torch
import torch.distributed as dist

from .paths import external, model_path
from .runtime import HeldLock, dump, read
from .training.data import Corpus, prepare
from .training.model import First, Second, export, first_config, load_first
from .training.objective import backward_record


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=model_path, required=True)
    p.add_argument("--data", type=external, required=True, help="Chat JSONL")
    p.add_argument("--output", type=external, required=True)
    p.add_argument("--first", type=model_path, help="Start Second training from this exported First")
    p.add_argument("--stage", choices=("first", "second", "both"))
    for name, default in [
        ("first-epochs", 5),
        ("second-epochs", 5),
        ("global-batch", 512),
        ("anchors", 512),
        ("chunk", 32),
        ("max-length", 4096),
        ("save-every", 20),
    ]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument(
        "--stop-after", type=int, help="Pause the current stage after this many total updates"
    )
    p.add_argument("--lr", type=float, default=6e-4)
    a = p.parse_args(argv)
    if a.stage is None:
        a.stage = "second" if a.first else "both"
    if (a.stage == "second") != (a.first is not None):
        p.error("Use --first with --stage second only")
    if (
        min(
            a.lr,
            a.first_epochs,
            a.second_epochs,
            a.global_batch,
            a.anchors,
            a.chunk,
            a.max_length,
            a.save_every,
            a.stop_after if a.stop_after is not None else 1,
        )
        <= 0
    ):
        p.error("Training parameters must be positive")
    if not a.data.is_file():
        p.error("Expected a chat JSONL file")
    return a


def sync():
    if dist.is_initialized():
        dist.barrier()


def lr_at(index, total, lr):
    warm = math.ceil(0.04 * total)
    if index < warm:
        return lr * (index + 1) / warm
    return 0.5 * lr * (1 + math.cos(math.pi * (index - warm) / max(1, total - warm)))


def windows(n, epochs, batch, skip):
    """Stream deterministic epoch shuffles, carrying partial batches across epochs."""
    buf = []
    for e in range(skip * batch // n, epochs):
        permutation = torch.randperm(n, generator=torch.Generator().manual_seed(42 + e)).tolist()
        start = max(0, skip * batch - e * n)
        buf.extend(permutation[start:])
        used = 0
        while used + batch <= len(buf):
            yield buf[used : used + batch]
            used += batch
        buf = buf[used:]
    if buf:
        yield buf


def save(root, step, net, optimizer):
    tmp = root / "saving.tmp"
    torch.save(dict(step=step, model=net.state_dict(), optimizer=optimizer.state_dict()), tmp)
    tmp.replace(root / f"step-{step:08d}.pt")
    for path in sorted(root.glob("step-*.pt"))[:-2]:
        path.unlink()


def run(args, stage, first_path, target, corpus, device, rank, world):
    cfg = first_config(target.config)
    dest = args.output / stage
    folder = dest / "checkpoints"
    model_dir = dest / "model"
    epochs = args.first_epochs if stage == "first" else args.second_epochs
    total = math.ceil(len(corpus) * epochs / args.global_batch)
    # Preserve the ten-epoch LR schedule even when exporting earlier.
    horizon = math.ceil(len(corpus) * max(10, epochs) / args.global_batch)
    spec = dict(
        stage=stage,
        epochs=epochs,
        lr=args.lr,
        batch=args.global_batch,
        anchors=args.anchors,
        chunk=args.chunk,
        source=str(first_path),
        steps=total,
        horizon=horizon,
        records=len(corpus),
    )
    if first_path:
        spec["source_mtime"] = (first_path / "model.safetensors").stat().st_mtime_ns
    if (dest / "plan.json").exists() and read(dest / "plan.json") != spec:
        raise ValueError("Existing training plan differs. Use a new --output.")
    if (dest / "complete.json").exists():
        model_path(model_dir)
        return True
    if not rank:
        folder.mkdir(parents=True, exist_ok=True)
        dump(dest / "plan.json", spec)
    sync()
    torch.manual_seed(42)
    if stage == "first":
        first = First(cfg).to(device)
        second = None
        net = first
    else:
        first = load_first(first_path, cfg, device)
        second = Second(first).float().to(device)
        net = second
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0, fused=True)
    step = 0
    for path in sorted(folder.glob("step-*.pt"), reverse=True):
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except (RuntimeError, EOFError, OSError, pickle.UnpicklingError) as error:
            print(f"Unreadable checkpoint {path}: {error}", flush=True)
            continue
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        del state
        if not rank:
            print("Restored", stage, step, flush=True)
        break
    if not step and list(folder.glob("step-*.pt")):
        raise RuntimeError("No readable recovery checkpoint")
    net.train()
    for samples in windows(len(corpus), epochs, args.global_batch, step):
        if args.stop_after and step >= args.stop_after:
            return False
        stats = torch.zeros(4, device=device)
        opt.zero_grad(set_to_none=True)
        for j in range(rank, len(samples), world):
            torch.manual_seed(42 + step * args.global_batch + j)
            stats += backward_record(target, first, second, corpus[samples[j]], args, device)
        if world > 1:
            dist.all_reduce(stats)
            # Reduce sums, including zero contributions from ranks missing a final short batch.
            for p in net.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
        if stats[1] > 0:
            for p in net.parameters():
                if p.grad is not None:
                    p.grad.div_(stats[1])
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = lr_at(step, horizon, args.lr)
            opt.step()
        else:
            grad = torch.zeros((), device=device)
        step += 1
        stop = args.stop_after and step >= args.stop_after and step < total
        if not rank:
            info = dict(
                stage=stage,
                step=step,
                total=total,
                loss=float(stats[0] / stats[1].clamp_min(1)),
                lr=opt.param_groups[0]["lr"],
                grad_norm=float(grad),
            )
            if second is not None:
                info["delta_k"] = float(stats[2] / stats[3].clamp_min(1))
            print(json.dumps(info), flush=True)
            with (dest / "train.jsonl").open("a") as f:
                f.write(json.dumps(info) + "\n")
            if step % args.save_every == 0 or stop or step == total:
                save(folder, step, net, opt)
        if stop:
            sync()
            return False
    if step != total:
        raise RuntimeError(f"Unexpected final step {step} != {total}")
    if not rank:
        export(net, cfg, model_dir, target, first_path)
        dump(dest / "complete.json", spec)
        print(f"Exported {model_dir}", flush=True)
    sync()
    return True


def main():
    a = options()
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    with ExitStack() as stack:
        if world > 1:
            dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=12))
            stack.callback(dist.destroy_process_group)
        if not rank:
            a.output.mkdir(parents=True, exist_ok=True)
            stack.enter_context(HeldLock(a.output / ".writer", "training"))
            prepare(a)
        sync()
        from transformers import AutoModelForCausalLM

        corpus = Corpus(a.output)
        target = (
            AutoModelForCausalLM.from_pretrained(
                a.target, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
            )
            .to(device)
            .requires_grad_(False)
            .eval()
        )
        if a.stage != "second":
            if not run(a, "first", None, target, corpus, device, rank, world):
                return
            torch.cuda.empty_cache()
        if a.stage != "first":
            run(a, "second", a.first or a.output / "first/model", target, corpus, device, rank, world)


if __name__ == "__main__":
    main()
