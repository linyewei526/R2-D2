"""Small correctness checks without weights or benchmark downloads."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch
from r2d2 import evaluate, train
from r2d2.paths import ROOT, external
from r2d2.runtime import dump, summarize
from r2d2.training.model import First, Second, attention_mask
from r2d2.training.objective import prefix_length, sample_cuts, weighted_objective


class Core(unittest.TestCase):
    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").touch()
            (p / "model.safetensors").touch()
            common = ["--data", d, "--target", d, "--output", d]
            a = evaluate.options(common + ["--first", d, "--second", d])
            self.assertEqual(len(a.methods) * len(a.temperatures) * len(a.benchmarks), 54)
            a = evaluate.options(common + ["--methods", "ar", "--temperatures", "1"])
            self.assertEqual((a.methods, len(a.benchmarks), a.temperatures), (["ar"], 9, [1]))
            args = train.options(["--data", str(p / "config.json"), "--target", d, "--output", d])
            self.assertEqual((args.first_epochs, args.second_epochs, args.stage), (5, 5, "both"))
            self.assertRaises(ValueError, external, ROOT / "checkpoints")

    def test_report_when_ar_added_later(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for m, time in [("r2d2", 2.0), ("ar", 10.0)]:
                folder = root / "t1" / "gsm8k" / m
                folder.mkdir(parents=True)
                dump(folder / "metrics.json", {"tpf": 1, "tpot_ms": time, "loop_ms": 10})
                evaluate.report(root)
                with (root / "summary.csv").open() as f:
                    rows = {r["method"]: r["speedup_vs_AR"] for r in csv.DictReader(f)}
                self.assertEqual(rows["r2d2"], "" if m == "r2d2" else "5.000000")
            self.assertEqual(rows["ar"], "1.000000")

    def test_resume(self):
        for batch in (1, 2, 5, 9):
            plan = list(train.windows(5, 3, batch, 0))
            self.assertEqual(sum(map(len, plan)), 15)
            for done in range(len(plan) + 1):
                self.assertEqual(list(train.windows(5, 3, batch, done)), plan[done:])

    def test_boundary(self):
        k = torch.arange(17).repeat(200)
        b = sample_cuts(k)
        self.assertTrue(((b <= k) & ((b == 0) == (k == 0))).all())
        truth = torch.tensor([[1, 2, 3, 4]])
        self.assertEqual(prefix_length(torch.tensor([[1, 2, 7, 4]]), truth, truth > 0).item(), 2)

    def test_visibility(self):
        fixed = torch.tensor([[1, 0, 0], [1, 1, 0]], dtype=torch.bool)
        valid = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
        m = attention_mask(torch.tensor([2, 3]), 4, fixed, valid)[0, 0]
        self.assertEqual(
            [torch.where(row)[0].tolist() for row in m],
            [[0, 1, 4], [0, 1, 4, 5], [], [0, 1, 2, 7, 8], [0, 1, 2, 7, 8], [0, 1, 2, 7, 8, 9]],
        )

    def test_initialization_and_gradients(self):
        cfg = dict(
            hidden_size=8,
            intermediate_size=12,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            vocab_size=20,
            markov_rank=4,
            target_layer_ids=[1],
        )
        first = First(cfg).requires_grad_(False)
        net = Second(first)
        for j, k in enumerate((0, 2, 4)):
            src = first.layers[k].mlp.up_proj.weight
            dst = net.layers[j].mlp.up_proj.weight
            self.assertTrue(torch.equal(src, dst))
            self.assertNotEqual(src.data_ptr(), dst.data_ptr())
        h, c = torch.randn(2, 1, 3, 8)
        z = net.fuse(h, torch.tensor([[0.0, 0.5, 1.0]]), c, torch.tensor([[True, False, False]]))
        torch.testing.assert_close(z[:, 0], c[:, 0])
        torch.testing.assert_close(z[:, 1], (h[:, 1] + net.condition_adapter.norm(c[:, 1])) / 2)
        torch.testing.assert_close(z[:, 2], h[:, 2])
        z.sum().backward()
        self.assertGreater(net.condition_adapter.proj.weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in first.parameters()))

    def test_objective_and_metrics(self):
        logits = torch.zeros(1, 3, 5, requires_grad=True)
        weights = torch.tensor([[0.0, 1.0, 0.5]])
        loss = weighted_objective(logits, logits, torch.zeros(1, 3, dtype=torch.long), weights)
        torch.testing.assert_close(loss, 0.15 * torch.tensor(5.0).log())
        loss.backward()
        self.assertEqual(logits.grad[:, 0].abs().sum().item(), 0)
        r = summarize(
            [("a", 10, 2, 0.002), ("b", 6, 3, 0.004)], {"a": (0.02, 2, 2), "b": (0.03, 3, 3)}, False
        )
        self.assertEqual(r, dict(tpf=3.5, tpot_ms=3.0, loop_ms=10.0))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Cuda(unittest.TestCase):
    def test_rejection_and_prefix_sharing(self):
        from r2d2.inference.native_residual import draw
        from r2d2.inference.tree import PrefixTree, _index

        # Equal target and draft distributions always preserve the proposal.
        # At one rejected position the residual has a single alternative.
        q = torch.zeros(16, 128, device="cuda")
        q[:, 0] = 1
        p = torch.zeros(17, 128, device="cuda")
        p[:, 0] = 1
        p[4, 0] = 0
        p[4, 2] = 1
        field = torch.empty(17, device="cuda", dtype=torch.int32)
        rows = torch.zeros((5, 16), device="cuda", dtype=torch.long)
        draw(
            p,
            q,
            rows[0],
            torch.full((16,), 0.5, device="cuda"),
            torch.tensor([0.2], device="cuda"),
            field,
        )
        self.assertEqual(field.tolist(), [0] * 4 + [2] + [0] * 12)
        rows[1:, 4] = 2
        rows[2:, 6] = 3
        rows[3:, 8] = 4
        tree = PrefixTree("cuda", 5)
        limits = torch.full((5,), 16, device="cuda", dtype=torch.int32)
        priority = torch.arange(16, device="cuda", dtype=torch.int32).repeat(5)
        for mass, expected in [(0.0, 24), (1.0, 32)]:
            votes = torch.full((5, 5, 16), mass, device="cuda")
            _index[(1,)](
                rows,
                rows[0],
                tree.tokens,
                tree.depth,
                tree.owner,
                tree.paths,
                tree.count,
                tree.caps,
                priority,
                5,
                limits,
                votes,
            )
            self.assertEqual(tree.count.item(), expected)
            self.assertEqual(tree.paths[0].tolist(), list(range(17)))
            owners = {}
            for row, path, cap in zip(rows.tolist(), tree.paths.tolist(), tree.caps.tolist()):
                for j in range(1, cap + 1):
                    prefix = tuple(row[:j])
                    self.assertEqual(owners.setdefault(prefix, path[j]), path[j])
                    self.assertGreater(path[j], 0)
            self.assertEqual(len(set(owners.values())), expected - 1)
