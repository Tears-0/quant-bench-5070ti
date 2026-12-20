# Install recipe: vLLM on consumer Blackwell (`sm_120`)

This is the highest-risk dependency in the repo. Requirements §12 anticipates that it may
not work at all, and the fallback is documented rather than hidden: if vLLM cannot be made
to run on `sm_120` within reasonable effort, the failure is written up in
[`docs/failures.md`](../failures.md) with versions and errors, INT4 coverage moves to
Transformers + `GPTQModel` kernels, and ExLlamaV3 carries the second high-performance
engine.

## Environment (as installed, 2026-10-29)

There is no native Windows vLLM, so it runs in WSL2 (Ubuntu 26.04), in `~/qb/.venv-vllm`,
with the repo installed editable from `/mnt/d/...`. Models are read from `/mnt/d`.

| Component | Version |
|---|---|
| vllm | 0.32.0 (PyPI wheel; `sm_120` present) |
| torch | 2.13.0+cu130 |
| llmcompressor | 0.15.0 (compressed-tensors 0.20.1) |
| flashinfer-python | 0.7.0.post1 |
| flashinfer-cubin, flashinfer-jit-cache | 0.7.0.post1 (+cu130), **added 2026-12-20** (see below) |
| gptqmodel | 7.6.0, in its **own** venv `~/qb/.venv-gptq` (see below) |

WSL2's default memory limit is half the host's RAM (15 GiB here). That is why the AWQ
producer offloads to disk for Tiers B/C (see failures).

**A C compiler is required** in the distro (`sudo apt install -y build-essential`):
GPTQModel's `pypcre` dependency builds from source, and llm-compressor's final compression
step JIT-builds a Triton kernel.

### FlashInfer's prebuilt kernels (2026-12-20)

FlashInfer compiles its kernels at first use, which needs `nvcc` and ninja; the distro has
no CUDA toolkit. Without them, vLLM's FLASHINFER attention backend, and the FP8 KV cache
(which forces FlashInfer), fail at startup (docs/failures.md). The owner approved adding
FlashInfer's own prebuilt kernels instead of a toolkit:

```bash
~/qb/.venv-vllm/bin/vllm download-kernels   # --dry-run shows the exact pins first
```

This installs `flashinfer-cubin==0.7.0.post1` and `flashinfer-jit-cache==0.7.0.post1+cu130`
(with its per-arch parts, including `sm120f`) from `flashinfer.ai/whl`, pinned to the installed
`flashinfer-python`. A `uv pip freeze` diff before and after showed those 8 packages added and
nothing else changed. The 42 earlier vLLM records were measured without them; only the 5
FlashInfer runs were repeated. `VLLM_USE_FLASHINFER_SAMPLER=0` is kept, so the sampler is
unchanged across all vLLM runs.

### GPTQModel gets a separate venv (2026-11-01)

Installed into `.venv-vllm`, GPTQModel 7.6.0 would downgrade numpy (2.3.5 → 2.2.6) and add
`torchao` 0.18, which vLLM imports when it is present. To keep the serving environment
exactly as measured, GPTQModel lives in `~/qb/.venv-gptq` with the same torch,
transformers, accelerate, datasets, safetensors, tokenizers and triton versions as
`.venv-vllm`:

```bash
uv venv --python 3.12 ~/qb/.venv-gptq
uv pip freeze --python ~/qb/.venv-vllm/bin/python \
  | grep -E '^(torch|transformers|accelerate|datasets|safetensors|tokenizers|triton)==' > ~/qb/gptq-pins.txt
uv pip install --python ~/qb/.venv-gptq/bin/python -c ~/qb/gptq-pins.txt \
  torch transformers accelerate datasets 'gptqmodel>=2.0.0'
uv pip install --python ~/qb/.venv-gptq/bin/python -c ~/qb/gptq-pins.txt -e /mnt/d/<repo>
```

The same venv runs the GPTQ *quality* workers: vLLM cannot return log-probs on the
reference's support, so quality is scored by Transformers on the same checkpoint
(`scripts/wsl_vllm_runs.sh` sets `QUANTBENCH_PYTHON_VLLM` and `VLLM_BIN` for those two runs).
Transformers 5.19 would route GPTQ through optimum, which is not installed, so the engine
loads GPTQ with `GPTQModel.load(..., backend=BACKEND.GPTQ_TORCH)`. GPTQModel's default
backend picks its Marlin kernel, and that kernel JIT-builds with ninja and `nvcc`, which
this distro does not have (docs/failures.md).

vLLM gets its own virtual environment. Its torch pin conflicts with the ExLlamaV3 and HF
sets, which is why the engine dependency sets are separate files rather than extras of one
lockfile (see open question Q8).

```bash
uv venv .venv-vllm --python 3.12
uv pip install -r requirements/vllm.txt --python .venv-vllm
```

## Verify the arch list before anything else

```bash
.venv-vllm/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
```

`sm_120` must appear. If it does not, the wheel was not built for consumer Blackwell and
every kernel launch will fail with
`CUDA error: no kernel image is available for execution on the device`.

## If the prebuilt wheel lacks `sm_120`

Prebuilt vLLM wheels have historically shipped without consumer-Blackwell arch flags. Build
from source against a cu128+ torch:

```bash
git clone https://github.com/vllm-project/vllm
cd vllm
git checkout <COMMIT>
TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=8 \
  uv pip install --no-build-isolation -e . --python ../.venv-vllm
```

Then record exactly what you used, because the run records carry it:

```bash
export VLLM_VERSION=<version-or-nightly-tag>
export VLLM_COMMIT=<git-sha>
```

Whichever artifact you ended up with — wheel URL or source commit — write it into this file
in the same PR. §11.2 requires the install to be a versioned artifact, not folklore.

## Attention backend is a variable, not a detail

FlashAttention builds for `sm_120` may be unavailable or broken depending on version;
community reports indicate AWQ works through `awq_marlin` on `sm_120`, sometimes only with
the Triton attention backend. The harness therefore treats the backend as a swept,
recorded variable, passed as `--attention-backend` (vLLM 0.32 no longer reads the
`VLLM_ATTENTION_BACKEND` environment variable; see failures):

| Config value | `--attention-backend` |
|---|---|
| `flash_attn` | `FLASH_ATTN` |
| `flashinfer` | `FLASHINFER` |
| `triton` / `triton_attn` | `TRITON_ATTN` |
| `auto` | not passed (vLLM chooses) |

The record carries both the requested backend and the one vLLM reports in its log, and a
run whose reported backend differs from the requested one fails instead of being mislabelled.

`configs/profiles/core.yaml` sweeps three backends on one Tier B AWQ configuration. If one
of them fails to start, that is a data point, not a broken run: the record carries
`engine_unsupported` with the server's stderr.

## FP8 is conditional

GB203 has FP8 tensor cores, but vLLM's `cutlass_scaled_mm` path for block-scaled FP8 has had
`sm_120` gaps. `configs/formats/fp8.yaml` is marked `conditional: true`, the planner emits a
note when it is included, and nothing in the README promises FP8 works until a successful
run record exists. If the server refuses to start, copy the kernel error into
`docs/failures.md` and drop FP8 from the core matrix (§12).

## How the harness drives vLLM

As an OpenAI-compatible **server subprocess**, not in-process:

* streaming responses give honest per-token arrival timestamps;
* a segfault costs one data point rather than the session;
* the CLI never imports vLLM, so `quantbench preflight` still works on a machine where the
  import is exactly what is broken.

Prefix caching is disabled explicitly (`--no-enable-prefix-caching`) — otherwise the second
measured iteration is a cache hit and prefill silently disappears from the measurement.

## Scoring

vLLM's `prompt_logprobs` exposes its own top-k, not log-probs on an arbitrary reference
support, so quality for vLLM-served formats is routed to a designated scoring engine
(Transformers on the same checkpoint) and the record carries `scored_by_engine`. Native
scoring can be enabled per spec with `engine.extra.allow_native_scoring`, in which case the
resulting KL is flagged `tail_mass_estimated`.
