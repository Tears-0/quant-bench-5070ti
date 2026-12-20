# quant-bench-5070ti

**Which quantization format and inference engine should you actually run on a 16 GB
consumer card, and what exactly do you give up?**

A reproducible single-card benchmark matrix for the NVIDIA RTX 5070 Ti (Blackwell GB203,
`sm_120`, 16 GB GDDR7), covering GGUF K-quants and i-quants, AWQ, GPTQ, FP8, NF4 and EXL3
across llama.cpp, vLLM, ExLlamaV3 and HF Transformers.

> **Status: `core` profile complete (2026-12-20).** Qwen3-4B, 8B and 14B; 188 runs: 180
> `ok` and 8 `oom` (a result, not an error: see the [OOM ledger](docs/failures.md#oom-ledger)).
> llama.cpp, ExLlamaV3 and Transformers ran on native Windows. vLLM ran separately in WSL2.
> Its 5 FlashInfer runs (FP8 KV cache, FLASHINFER attention) were completed on 2026-12-20
> with FlashInfer's prebuilt kernels, checked against same-session controls. FP8 weights are
> not in this profile.
> Full analysis: **[docs/findings.md](docs/findings.md)**.
>
> **In one paragraph:** at batch 1, an imatrix GGUF on llama.cpp (IQ4_XS) was the fastest
> option on 4B and 8B, and better than plain Q4_K_M. EXL3 4.0 gave the lowest KL of any 4-bit
> format at about the same speed. vLLM with GPTQ wins batched serving of short prompts, by up
> to 1.55×, but its edge is gone by 8K-token prompts. Perplexity hid KL gaps of up to 31×.
> A q8_0 KV cache is close to free; q4_0 is not. On vLLM, FlashInfer (and so the FP8 KV cache,
> which forces it) ran 27–52% slower than the default FlashAttention 2.

---

## The hero chart

![Headline Pareto: KL divergence vs decode throughput at batch 1](figures/01-headline-pareto.png)

_Figure 1 — quality cost (KL divergence vs the FP16 reference, log x, lower is better)
against decode throughput at batch 1, one panel per model. Marker size ∝ weight memory,
colour = engine, shape = format family, dashed line = Pareto frontier within the model.
llama.cpp points use llama-perplexity KL, the others top-128 reference KL; compare within
one estimator._

## Recommendation table

The fastest measured configuration at batch 1 within each KL budget, per model.

<!-- BEGIN quantbench:recommendations -->
| model | prompt | KL budget (nats/token) | use | its KL | KL estimator | decode tok/s (p50, b1) | peak VRAM, device (MiB) | peak VRAM, this run (MiB) | tied configs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | 2048 | 0.010 | — | — | — | — | — | — | — |
| Qwen3-14B | 2048 | 0.050 | exl3:4.0 (exllamav3) | 0.014 | topk-reference | 84.0 | 8298 | 8298 | 1 |
| Qwen3-14B | 2048 | 0.100 | exl3:4.0 (exllamav3) | 0.014 | topk-reference | 84.0 | 8298 | 8298 | 1 |
| Qwen3-4B | 512 | 0.010 | exl3:6.0 (exllamav3) | 0.004 | topk-reference | 159.8 | 4088 | 4088 | 1 |
| Qwen3-4B | 512 | 0.050 | gguf:IQ4_XS (llama.cpp) | 0.047 | llama-perplexity | 233.1 | 2576 | 2576 | 1 |
| Qwen3-4B | 512 | 0.100 | gguf:IQ4_XS (llama.cpp) | 0.047 | llama-perplexity | 233.1 | 2576 | 2576 | 1 |
| Qwen3-8B | 512 | 0.010 | — | — | — | — | — | — | — |
| Qwen3-8B | 512 | 0.050 | gguf:IQ4_XS (llama.cpp) | 0.030 | llama-perplexity | 152.0 | 4472 | 4472 | 1 |
| Qwen3-8B | 512 | 0.100 | gguf:IQ4_XS (llama.cpp) | 0.030 | llama-perplexity | 152.0 | 4472 | 4472 | 1 |

**Chosen from 10 candidate configuration(s) only** (awq:INT4 (vllm), exl3:4.0 (exllamav3), exl3:6.0 (exllamav3), gguf:IQ4_XS (llama.cpp), gguf:Q4_K_M (llama.cpp), gguf:Q4_K_M-imat (llama.cpp), gguf:Q5_K_M (llama.cpp), gguf:Q8_0 (llama.cpp), gptq:INT4 (vllm), nf4:NF4 (transformers); model: Qwen3-14B, Qwen3-4B, Qwen3-8B; KL estimator: llama-perplexity, topk-reference). A row is the fastest *measured* configuration within its KL budget at batch 1, timed at one prompt length per model (the one most configurations ran at). It is not a claim about formats that have not run. Configurations whose IQRs overlap are reported as tied rather than ranked (§6.9). Ranking is within a model. The two KL estimators (llama-perplexity: full vocabulary vs the F16 GGUF; topk-reference: top-128 support vs the BF16 checkpoint) are different instruments, so 'its KL' compares cleanly only within one estimator. Peak VRAM is per-process (Windows GPU Process Memory counters) for native runs. For vLLM under WSL2 it is device-wide minus the pre-load baseline, and it is vLLM's up-front reservation, not what the configuration needed.
<!-- END quantbench:recommendations -->

## Hypotheses

Stated up front, answered with data. Confirming, refuting, or being unable to resolve any
of them is an acceptable outcome.

- **H1** — Q5_K_M is a strictly better quality-per-VRAM tradeoff than Q4_K_M for models
  ≤ 8B, but the ordering inverts once KV-cache pressure at long context dominates.
- **H2** — Perplexity delta materially understates quantization damage compared to KL
  divergence against the FP16 reference; two quants with near-identical PPL can differ
  substantially in top-1 token agreement.
- **H3** — On `sm_120`, INT4 formats with Marlin-class kernels (AWQ/GPTQ via vLLM) beat
  GGUF Q4_K_M on batched throughput, but GGUF wins or ties at batch size 1 — the regime
  most local users actually run.
- **H4** — KV-cache quantization buys more usable context per GB than weight quantization
  does, per unit of quality lost.

<!-- BEGIN quantbench:hypotheses -->
| hypothesis | statement | evidence | verdict |
| --- | --- | --- | --- |
| H1 | Q5_K_M beats Q4_K_M on quality-per-VRAM below 8B, inverting under KV pressure | data present — see docs/findings.md | first half supported (Q5_K_M cuts KL ~3x for +16% weights); inversion not seen at <= 8B, appears at 14B / 32K |
| H2 | PPL delta understates quantization damage relative to KL divergence | data present (n=15) — see docs/findings.md | supported: equal PPL hides 1.75-31x KL gaps; KL-PPL rank correlation only 0.62 in llama-perplexity |
| H3 | INT4 + Marlin-class kernels beat GGUF Q4_K_M batched, but not at batch 1 | data present — see docs/findings.md | supported at short prompts (vLLM INT4 up to 1.55x batched); fades by 2K-8K prompts; batch 1 ties (Q4_K_M) or loses to IQ4_XS |
| H4 | KV-cache quantization buys more usable context per GB than weight quantization | data present — see docs/findings.md | supported for q8_0 KV (~130x less KL per GiB than a weight step); not for q4_0 KV (about par); 8B Q4_K_M only. vLLM FP8 KV: 2x capacity, quality unmeasured |
<!-- END quantbench:hypotheses -->

## What ran, what didn't

<!-- BEGIN quantbench:coverage -->
| model | format_variant | ok | oom |
| --- | --- | --- | --- |
| Qwen3-14B | awq:INT4 | 2 | 1 |
| Qwen3-14B | bf16:reference | 1 | 0 |
| Qwen3-14B | exl3:4.0 | 3 | 1 |
| Qwen3-14B | gguf:F16 | 1 | 0 |
| Qwen3-14B | gguf:IQ4_XS | 4 | 0 |
| Qwen3-14B | gguf:Q4_K_M | 4 | 0 |
| Qwen3-14B | gguf:Q5_K_M | 2 | 1 |
| Qwen3-4B | awq:INT4 | 9 | 0 |
| Qwen3-4B | bf16:reference | 3 | 0 |
| Qwen3-4B | exl3:3.0 | 1 | 0 |
| Qwen3-4B | exl3:4.0 | 9 | 0 |
| Qwen3-4B | exl3:5.0 | 1 | 0 |
| Qwen3-4B | exl3:6.0 | 9 | 0 |
| Qwen3-4B | gguf:F16 | 1 | 0 |
| Qwen3-4B | gguf:IQ4_XS | 9 | 0 |
| Qwen3-4B | gguf:Q4_K_M | 11 | 0 |
| Qwen3-4B | gguf:Q4_K_M-imat | 9 | 0 |
| Qwen3-4B | gguf:Q5_K_M | 9 | 0 |
| Qwen3-4B | gguf:Q6_K | 1 | 0 |
| Qwen3-4B | gguf:Q8_0 | 11 | 0 |
| Qwen3-4B | gptq:INT4 | 9 | 0 |
| Qwen3-4B | nf4:NF4 | 8 | 1 |
| Qwen3-8B | awq:INT4 | 17 | 0 |
| Qwen3-8B | bf16:reference | 1 | 0 |
| Qwen3-8B | exl3:4.0 | 9 | 1 |
| Qwen3-8B | exl3:5.0 | 1 | 0 |
| Qwen3-8B | gguf:F16 | 1 | 0 |
| Qwen3-8B | gguf:IQ4_XS | 9 | 1 |
| Qwen3-8B | gguf:Q4_K_M | 15 | 1 |
| Qwen3-8B | gguf:Q4_K_M-imat | 1 | 0 |
| Qwen3-8B | gguf:Q5_K_M | 9 | 1 |
| Qwen3-8B | gguf:Q6_K | 1 | 0 |
| Qwen3-8B | gptq:INT4 | 10 | 0 |
<!-- END quantbench:coverage -->

Build failures and unsupported paths are published in [docs/failures.md](docs/failures.md)
with exact versions and errors. That file is a credibility asset, not an embarrassment.

## Downstream accuracy (lm-eval)

<!-- BEGIN quantbench:accuracy -->
| model | task | n | reference | gguf:Q4_K_M | gguf:Q8_0 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B | arc_challenge | 1172 | 53.9 | 52.6 (97.6%; Δ -1.3 [-2.8, +0.3], tied) | 53.8 (99.8%; Δ -0.1 [-0.5, +0.4], tied) |
| Qwen3-4B | hellaswag | 10042 | 68.4 | 67.9 (99.2%; Δ -0.5 [-0.9, -0.1], **worse**) | 68.4 (100.0%; Δ +0.0 [-0.1, +0.1], tied) |
| Qwen3-4B | gsm8k | 1319 | 86.2 | 84.2 (97.7%; Δ -2.0 [-3.6, -0.3], **worse**) | 86.3 (100.1%; Δ +0.1 [-0.7, +0.8], tied) |
| Qwen3-4B | mmlu_subset | 2175 | 60.8 | 59.4 (97.7%; Δ -1.4 [-3.4, +0.6], tied) | 61.1 (100.5%; Δ +0.3 [-0.6, +1.1], tied) |
| Qwen3-4B | mmlu_abstract_algebra | 100 | 59.0 | 56.0 (94.9%; Δ -3.0 [-10.1, +4.1], tied) | 60.0 (101.7%; Δ +1.0 [-2.4, +4.4], tied) |
| Qwen3-4B | mmlu_college_computer_science | 100 | 68.0 | 63.0 (92.6%; Δ -5.0 [-10.1, +0.1], tied) | 67.0 (98.5%; Δ -1.0 [-3.0, +1.0], tied) |
| Qwen3-4B | mmlu_high_school_mathematics | 270 | 48.9 | 49.6 (101.5%; Δ +0.7 [-3.1, +4.6], tied) | 49.6 (101.5%; Δ +0.7 [-0.3, +1.8], tied) |
| Qwen3-4B | mmlu_professional_law | 1534 | 47.8 | 47.0 (98.2%; Δ -0.8 [-2.4, +0.7], tied) | 48.0 (100.3%; Δ +0.1 [-0.2, +0.4], tied) |
| Qwen3-4B | mmlu_world_religions | 171 | 80.1 | 81.3 (101.5%; Δ +1.2 [-1.1, +3.5], tied) | 80.7 (100.7%; Δ +0.6 [-0.6, +1.7], tied) |

Scores in %. Each cell: score (retention vs reference; paired Δ in points with its 95% interval over the *same* items; verdict). "tied" means the interval contains zero (§6.9). Pairing is per item on byte-identical prompts (lm-eval `prompt_hash`), which is why the intervals are much tighter than the published per-score standard errors. MMLU subset = unweighted mean of the five pinned subjects. GGUF quants are scored dequantized through Transformers, in fp16 like the reference (open question Q15).
<!-- END quantbench:accuracy -->

## Latency, memory and power measurements

Every successful latency run, one row each, is generated into
[docs/findings.md](docs/findings.md#latency-memory-and-power-measurements). It has about
180 rows, too many for this page. Figures 4–9 draw it.

## Measurement environment

<!-- BEGIN quantbench:environment -->
| gpu_name | driver | engine | engine_version | is_wsl | vram_accounting |
| --- | --- | --- | --- | --- | --- |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | vllm | 0.32.0 | True | device_wide |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | vllm | — | True | — |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | transformers | 5.20.1 | False | per_process_wddm |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | exllamav3 | 1.6.5 | False | per_process_wddm |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | llama.cpp | b11706 | False | per_process_wddm |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | vllm | 5.19.0 | True | device_wide |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | transformers | 5.20.1 | False | device_wide |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | llama.cpp | b11706 | False | device_wide |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | transformers | 5.20.1 | False | — |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | exllamav3 | — | False | — |
| NVIDIA GeForce RTX 5070 Ti | 617.14 | llama.cpp | — | False | — |
<!-- END quantbench:environment -->

---

## Reproduce it

Without a GPU — regenerate every figure from the committed results:

```bash
uv sync --extra dev
uv run quantbench plot --results results/results.parquet --out figures/
```

The committed figures were generated on Linux, as in CI, and regenerate byte-identically
there. On Windows they come out pixel-identical but not byte-identical: the PNG compression
stream differs (different zlib builds), and SVG marker paths write `0` where Linux writes `-0`.

With a 16 GB Blackwell card:

```bash
uv run quantbench preflight                 # asserts sm_120 is in torch's arch list
uv run quantbench models fetch --config configs/models/qwen3-8b.yaml
uv run quantbench quantize --model qwen3-8b --formats gguf:Q4_K_M,gguf:Q5_K_M,awq,exl3:4.0
uv run quantbench reference build --model qwen3-8b
uv run quantbench plan --profile core --out plan.core.json
uv run quantbench run --plan plan.core.json --resume
uv run quantbench analyze && uv run quantbench plot && uv run quantbench report
```

`make core` chains plan → run → analyze → plot → report. Engine environments install
separately (`requirements/{hf,vllm,exl3}.txt`) because their torch pins conflict; see
[docs/install/](docs/install/).

Dry-run the whole pipeline on a machine with no GPU at all:

```bash
uv run quantbench plan --profile smoke --out plan.smoke.json
uv run quantbench run --plan plan.smoke.json --dry-run
```

Dry-run output is produced by a mock engine, marked `synthetic: true`, written to
`results/dryrun/`, and excluded from analysis by default. It exercises the schema and the
pipeline; it says nothing about hardware.

## How the numbers are made

The full protocol is in [docs/methodology.md](docs/methodology.md). The parts that matter
most:

- **KL divergence against the FP16 reference is the primary quality metric**, not
  perplexity. A quant can post *lower* PPL than its own FP16 parent while being
  demonstrably less faithful.
- **Per-token arrival timestamps** are recorded for every request, so ITL p90/p95/p99 are
  measured rather than inferred. Tail latency is invisible in a mean.
- **Four separate VRAM numbers** — weights, KV cache, allocator peak, and process-level
  NVML peak. Only the last one decides whether a configuration actually fits.
- **Randomized, interleaved run order** with a recorded seed, plus a cooldown gate, so GPU
  temperature drift is not confounded with format.
- **One subprocess per run**: an OOM or a segfault costs one data point, not the session,
  and `OOM` is a recorded outcome rather than an exception.
- **Statistical honesty**: medians and IQRs. Configurations whose IQRs overlap are reported
  as tied, not ranked.

## Non-goals

Absence here is deliberate, not oversight:

- Training, fine-tuning, LoRA (NF4 appears only as an *inference* baseline).
- Multi-GPU, tensor parallelism, distributed serving.
- CPU-only or Apple Silicon inference.
- Subjective "vibe" evaluation or LLM-as-judge scoring.
- Production serving concerns: autoscaling, routing, auth.
- Beating published SOTA numbers. The contribution is methodology plus a reproducible
  single-card matrix.
- Datacenter Blackwell (`sm_100`). Findings are scoped to consumer GB20x.

## Limitations

- Single GPU, single sample of one card: silicon lottery and cooling are uncontrolled.
- Engine version churn — results are a dated snapshot with every version pinned per record.
- Cross-engine perplexity is not directly comparable; quality metrics are computed in one
  harness over one token stream wherever possible, and labelled `scored_by_engine` where
  not.
- The measurement host is a Windows desktop. Other processes hold 2–5 GiB of the card,
  and session-to-session speed varies by ~8% (methodology §6.7). Treat smaller differences
  between sessions as ties.
- vLLM has no native Windows build. Its 48 runs were a separate block in WSL2, after the
  native runs (open question Q17). Its numbers carry an OS effect and a session effect, and
  its peak VRAM is a reservation. Its 5 FlashInfer runs came seven weeks later, after
  FlashInfer's prebuilt kernels were installed. Same-session controls reproduced the November
  baselines within 0.2%.
- Downstream accuracy (lm-eval) covers Tier A only (Qwen3-4B Q8_0 and Q4_K_M).
- FP8 W8A8 is in the format catalogue but was not part of the core profile.

## Layout

```
configs/    hardware, models, formats, run profiles, eval definitions
src/        the harness (schema, planner, runner, engines, metrics, analysis)
results/    raw/<run_id>.json (never edited) + results.parquet
figures/    committed SVG + PNG, regenerable without a GPU
docs/       methodology, findings, failures, open questions, install recipes
```

## License

MIT. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
