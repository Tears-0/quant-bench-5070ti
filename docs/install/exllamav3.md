# Install recipe: ExLlamaV3 (EXL3)

EXL3 is the strongest quality-per-bit contender in the matrix and the format most people
have not benchmarked properly. Its continuous bits-per-weight knob is what makes the
quality-vs-bpw curve (figure 2) a curve rather than four disconnected points.

## Environment (as installed, 2026-10-29)

Native Windows, from the official release wheel — no source build was needed:

```bash
uv venv .venv-exl3 --python 3.12
uv pip install -r requirements/exl3.txt --python .venv-exl3
.venv-exl3/Scripts/python -c "import torch, exllamav3.version as v; print(torch.cuda.get_arch_list(), v.__version__)"
```

| Component | Version |
|---|---|
| exllamav3 | 1.6.5, wheel `exllamav3-1.6.5+cu128.torch2.11.0-cp312-cp312-win_amd64.whl` (GitHub release) |
| torch | 2.11.0+cu128 (`sm_120` in the arch list) |
| triton | `triton-windows` (ExLlamaV3's kernels are Triton on Windows) |

If a future wheel lacks consumer Blackwell, build from source against the same torch with
`TORCH_CUDA_ARCH_LIST="12.0" uv pip install --no-build-isolation -e .` and record the commit
here; the run records read the version from `exllamav3.version.__version__`.

## Producing EXL3 artifacts

```bash
.venv-exl3/Scripts/quantbench quantize --model qwen3-8b --formats exl3:4.0,exl3:5.0
```

which runs `python -m exllamav3.conversion.convert_model -i <hf-checkout> -o <out-dir>
-w <work-dir> -b <bpw>` (with `--resume` when the work directory already holds a partial
conversion) and writes a `.manifest.json` beside each artifact with the command line,
calibration, duration and SHA-256. All bpw levels are converted from the **same** source
checkpoint with identical settings, so bits-per-weight is the only variable on the curve.

**Calibration.** The converter uses its bundled calibration mix (C4, code, multilingual,
technical, wiki, 250 rows x 2048 tokens). 43% of its rows are Wikipedia text, so it was
checked against the WikiText-2 test split before use: 0 shared 12-word shingles (a positive
control on the test split itself returns 100%). Recorded in `quantize/exl3.py`.

The artifact directory name embeds the variant verbatim
(`models/<slug>/<slug>-exl3-4.0bpw`) to match `configs/formats/exl3.yaml`.
Qwen3-4B at 4.0 bpw took 706 s to convert.

## How the harness drives ExLlamaV3

In-process, inside the worker subprocess; there is no maintained server surface.

* **Generation** uses ExLlamaV3's own `Generator` over its paged KV cache. Each request is
  a greedy `Job` (`ArgmaxSampler`, `min_new_tokens = max_new_tokens`, no stop conditions:
  the `ignore_eos` equivalent). A token's timestamp is taken when `iterate()` returns it to
  the host, the same meaning as an SSE frame from llama-server.
* **No prefix reuse.** The paged cache deduplicates identical prompt pages across jobs, and
  measured iterations repeat one prompt, so the page table is reset before every iteration.
  Verified: the five TTFT samples of a b1/ctx512 run are 63.4-64.8 ms (a cache hit would
  collapse iterations 2-5).
* **Cache sizing.** The cache is sized to the workload, `(prompt + generate) x batch`
  rounded up to 256-token pages, plus one page per sequence, so the recorded KV MiB is the
  workload's own and not a fixed maximum. `model.load()` simulates one prefill chunk
  through the cache, so the chunk size is capped at the cache size (see failures).
* **Scoring** is a cache-less forward (`attn_mode = flash_attn_nc`) over each chunk of the
  fixed evaluation stream with an fp32 log-softmax in row slices, exactly like the
  Transformers scorer. It feeds the top-k-reference KL estimator.

KV cache dtype maps onto ExLlamaV3's cache layers:

| Config value | Cache |
|---|---|
| `fp16` / `f16` / `auto` | `CacheLayer_fp16` |
| `q8_0` | `CacheLayer_quant`, 8-bit K and V |
| `q6`, `q5` | `CacheLayer_quant`, 6- / 5-bit K and V |
| `q4_0` | `CacheLayer_quant`, 4-bit K and V |

## Status of this adapter

Verified on hardware (2026-10-29) with Qwen3-4B EXL3 4.0 bpw:

| Check | Result |
|---|---|
| quality (top-k reference) | KL 0.0333, top-1 92.8%, effective bpw 4.0097 |
| latency b1 / 512 / 128 | decode 191.3 tok/s (IQR 0.91), TTFT 64 ms, ITL p50/p99 5.10/6.47 ms |
| tokens per sequence | 128 in every iteration |
| memory | weights 2,079 MiB, KV 144 MiB, attributed peak 2,726 MiB (per-process WDDM) |
