# R2-D2

## Remask Tokens, Reuse States: Double Drafting with Confidence-Weighted Fusion for Speculative Decoding Acceleration

[Linye Wei](https://linyewei526.github.io/)¹ · Puyang Hong² · Meng Li¹<br>
¹ Peking University · ² Southeast University

[Project & interactive demos](https://linyewei526.github.io/blog/r2-d2/) · [Installation](#installation) · [Evaluation](#usage) · [Training](#training) · [Citation](#citation)

R2-D2 gives a speculative drafter a second chance to fix a block before the target verifies it. The first drafter proposes 16 tokens. A smaller second drafter keeps the prefix, remasks the suffix and reuses the first drafter's hidden states in proportion to its token confidence. Four repairs share one batched forward pass. The verifier keeps the entire first draft and checks selected repair prefixes in the same target pass.

**Supported target** · [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) in non-thinking mode. More models coming soon.

## Results

Under greedy decoding, R2-D2 achieves **5.15×** mean speedup over autoregressive decoding across nine benchmarks. DSpark achieves **4.44×**. Each benchmark receives equal weight.

[![Greedy decoding on Qwen3-4B. Speedup over AR across nine math, code and chat benchmarks.](assets/greedy-speedup.png)](https://linyewei526.github.io/blog/r2-d2/#results)

The [interactive results](https://linyewei526.github.io/blog/r2-d2/#results) also show sampling at temperature 1. The middle series is a cut-selection ablation. The `r2d2` command runs the final method shown in purple.

## Installation

Use Linux x86-64, Python 3.11, an NVIDIA GPU with BF16 support and a CUDA 13 toolchain with `nvcc` and a C++17 compiler on `PATH`. We tested on 80 GB A100 GPUs. Inference uses one GPU, FlashInfer and CUDA Graphs. The sampling kernel compiles on first use.

```bash
git clone https://github.com/linyewei526/R2-D2.git
cd R2-D2
uv venv --python 3.11 "$HOME/.venvs/r2d2"
source "$HOME/.venvs/r2d2/bin/activate"
printf 'torchaudio\ntorchcodec\nflash-attn-4\n' | uv pip install -r requirements.txt --excludes -
nvcc --version
python -m unittest discover -s tests -v
```

The install command skips the audio, video and FlashAttention 4 dependencies of the full server distribution. This text-only setup uses FlashInfer.

Run the commands below from the repository root. The SGLang worker integration uses the version pinned in `requirements.txt`. It runs in the evaluation server process and requires no edits to an installed SGLang checkout.

## Usage

### Set external paths

Keep weights, datasets and outputs outside this checkout. Use separate, writable output directories for different experiments. The following examples use the same paths throughout.

```bash
export WORK="$HOME/r2d2-work"
export TARGET="$WORK/models/Qwen3-4B"
export FIRST="$WORK/train/first/model"
export SECOND="$WORK/train/second/model"
export BENCH="$WORK/benchmarks"
mkdir -p "$WORK/models" "$BENCH"
hf download Qwen/Qwen3-4B --local-dir "$TARGET"
```

If you already have both drafters, set `FIRST` and `SECOND` to their exported directories. Each contains `config.json` and `model.safetensors`. Otherwise, follow [Training](#training) to create them. AR needs only the target. DSpark needs the target and First. R2-D2 needs all three.

### Prepare benchmarks

Download only the benchmarks you plan to use. Put each Hugging Face dataset snapshot under `$BENCH/<dataset-name>` or `$BENCH/<owner>/<dataset-name>`.

```bash
hf download openai/gsm8k --repo-type dataset --local-dir "$BENCH/gsm8k"
```

| `--benchmarks` | Dataset | Files inside its snapshot |
|---|---|---|
| `gsm8k` | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | `main/test-*.parquet` |
| `math500` | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | `test.jsonl` |
| `aime25` | [MathArena/aime_2025](https://huggingface.co/datasets/MathArena/aime_2025) | `data/train-*.parquet` |
| `humaneval` | [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval) | `openai_humaneval/test-*.parquet` |
| `mbpp` | [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp) | `sanitized/test-*.parquet` |
| `livecodebench` | [livecodebench/code_generation_lite](https://huggingface.co/datasets/livecodebench/code_generation_lite) | `test.jsonl` and `test2.jsonl` through `test6.jsonl` |
| `mt-bench` | [HuggingFaceH4/mt_bench_prompts](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts) | `raw/question.jsonl` |
| `arena-hard` | [lmarena-ai/arena-hard-auto-v0.1](https://huggingface.co/datasets/lmarena-ai/arena-hard-auto-v0.1) | `data/train-*.parquet` |
| `alpaca` | [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | `data/train-*.parquet` |

### Run one configuration

Try two GSM8K questions with greedy R2-D2. Remove `--limit 2` for the whole dataset.

```bash
python -m r2d2.evaluate --gpu 0 --target "$TARGET" --first "$FIRST" --second "$SECOND" \
  --data "$BENCH" --output "$WORK/quick" --methods r2d2 --temperatures 0 --benchmarks gsm8k --limit 2
```

### Run a subset

Each filter accepts one or more space-separated values. **Omitting a filter selects every value on that axis.** For example, this compares AR and R2-D2 on two benchmarks at both temperatures.

```bash
python -m r2d2.evaluate --gpu 0 --target "$TARGET" --first "$FIRST" --second "$SECOND" \
  --data "$BENCH" --output "$WORK/paired" --methods ar r2d2 --benchmarks gsm8k humaneval
```

### Run the full evaluation

```bash
python -m r2d2.evaluate --gpu 0 --target "$TARGET" --first "$FIRST" --second "$SECOND" \
  --data "$BENCH" --output "$WORK/full"
```

This runs **54 configurations** sequentially on one GPU. The defaults are `--methods ar dspark r2d2`, `--temperatures 0 1` and all nine datasets. Omit only `--benchmarks` to run selected methods and temperatures across all datasets. Each cell runs one request at a time with up to 1,024 generated tokens and an 8,192-token context. MT-Bench retains the first response for its second turn.

The runner updates `summary.csv` after each cell. Repeat the command to resume at the last complete question. Keep input files unchanged when resuming. To add a missing AR baseline, rerun with `--methods ar`, the same input settings and output directory. The table will fill in speedups for completed methods.

| Column | Meaning |
|---|---|
| `TPF` | Mean of generated tokens divided by verification rounds per response. AR advances one token per step. |
| `TPOT_ms` | Mean client time per output token after the first token, in milliseconds. |
| `cycle_ms` | Total server decode time divided by the number of decode or draft–verify rounds, in milliseconds. |
| `speedup_vs_AR` | AR TPOT divided by method TPOT for the same dataset and temperature. Blank until AR is available. |

A nine-benchmark average appears when all nine cells for a method and temperature are available. The speedup column averages the per-benchmark ratios. These runs measure decoding efficiency and do not execute generated code or grade answers.

## Training

### Prepare training conversations

Use an existing chat JSONL file or regenerate assistant turns from [Open-PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend) with Qwen3-4B. The generator reads `data/train*.parquet`, holds out 5% of rows with seed 42, and writes a resumable `train.jsonl` under the requested output directory.

```bash
export BLEND="$WORK/data/open-perfectblend"
hf download mlabonne/open-perfectblend --repo-type dataset --local-dir "$BLEND"
python -m r2d2.generate --gpu 0 --target "$TARGET" --data "$BLEND" --output "$WORK/regenerated"
export CHAT="$WORK/regenerated/train.jsonl"
```

For an existing corpus, set `CHAT` to that file. Each line should contain a `messages` or `conversations` list with `role` and `content` fields. A minimal record looks like this.

```json
{"messages":[{"role":"user","content":"What is 6 times 7?"},{"role":"assistant","content":"6 times 7 is 42."}]}
```

### Train both drafters from scratch

The default is **5 epochs for First followed by 5 epochs for Second**. The first stage initializes the five-layer DSpark drafter. The second freezes that drafter, copies layers 1, 3 and 5 and its final normalization, and trains the three-layer repair model. The target stays frozen. Each GPU captures its own target features.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 -m r2d2.train \
  --target "$TARGET" --data "$CHAT" --output "$WORK/train"
```

For a single GPU, use `CUDA_VISIBLE_DEVICES=0 python -m r2d2.train` with the same arguments. Each worker needs enough memory for the target, drafter and optimizer. Use `--chunk` to reduce the number of anchors processed together. The defaults use a global batch of 512 conversations, up to 512 anchors per record, chunks of 32, a 4,096-token limit, and a peak learning rate of 0.0006 with 4% warmup on a ten-epoch cosine schedule. Set `--first-epochs` and `--second-epochs` to change the training endpoints.

### Train one stage

Use `--stage first` for a standalone DSpark drafter. If you already have a compatible 16-token First, provide its path via `--first` to train only Second.

```bash
CUDA_VISIBLE_DEVICES=0 python -m r2d2.train --stage first \
  --target "$TARGET" --data "$CHAT" --output "$WORK/first-only"

CUDA_VISIBLE_DEVICES=0 python -m r2d2.train --first "$FIRST" \
  --target "$TARGET" --data "$CHAT" --output "$WORK/second-only"
```

Each run writes `first/model` or `second/model` below its `--output` directory. Pass the exported model directories to `r2d2.evaluate`. For example, set `SECOND="$WORK/second-only/second/model"` after the second command.

The trainer saves every 20 optimizer steps and keeps the latest two checkpoints per stage. Run the same command again to resume. Completed stages are reused. For a short deployment test use a separate output directory, a small corpus, `--global-batch 4 --anchors 4 --chunk 2 --stop-after 1`, then remove `--stop-after` to continue.

### How the two stages fit together

- [Training](r2d2/training/objective.py) samples a repair cut at or before the first mismatch. It uses a position-decayed combination of 0.1 cross-entropy and 0.9 probability L1. The first drafter also trains its confidence head.
- [Fusion](r2d2/training/model.py) keeps the sampled prefix embeddings. At each masked position the probability of the token emitted by First weights its hidden state. The remaining weight goes to a normalized, projected mask embedding. The projection starts as the identity.
- [Inference](r2d2/inference/worker.py) selects four cuts, batches the repairs, and merges identical token prefixes. The complete First path remains available in both the 24-row and 32-row verification graphs. At temperature 1, the second drafter sees the actual sampled prefix.

## Citation

If you use R2-D2, please cite our work.

```bibtex
@misc{wei2026remask,
  title  = {{Remask Tokens, Reuse States: Double Drafting with Confidence-Weighted Fusion for Speculative Decoding Acceleration}},
  author = {Wei, Linye and Hong, Puyang and Li, Meng},
  year   = {2026},
  url    = {https://linyewei526.github.io/blog/r2-d2/}
}
```

## Acknowledgements

We thank the authors of DSpark, DFlash and D-Loop for their work on block drafting and refinement. R2-D2 builds on [Qwen3](https://github.com/QwenLM/Qwen3), [SpecForge](https://github.com/sgl-project/SpecForge), [SGLang](https://github.com/sgl-project/sglang), [FlashInfer](https://github.com/flashinfer-ai/flashinfer) and [Triton](https://github.com/triton-lang/triton).

The code is released under the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md). Models and datasets are distributed separately under their own terms.

## Contact

[Linye Wei](https://linyewei526.github.io/) · [lywei25@stu.pku.edu.cn](mailto:lywei25@stu.pku.edu.cn)
