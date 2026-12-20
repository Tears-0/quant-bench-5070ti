# Same-session controls for the 2026-12-20 FlashInfer runs

The 5 FlashInfer runs (FP8 KV cache, FLASHINFER attention) were measured on 2026-12-20,
seven weeks after the FLASH_ATTN baselines they are compared with. To separate the backend
effect from session drift (methodology §6.7), three baselines were repeated in the same
session, with the same environment hash, into this directory (`QUANTBENCH_RESULTS`), so the
records of truth in `results/raw/` were not touched:

| run (Qwen3-8B AWQ, vLLM, FLASH_ATTN) | 2026-11-01 | 2026-12-20 |
|---|---|---|
| b1 x 2,048, decode tok/s | 126.5 | 126.6 |
| b1 x 8,192, decode tok/s | 111.7 | 111.9 |
| b16 x 2,048, aggregate tok/s | 284.1 | 284.1 |

Every control reproduces within 0.2%, so the November baselines stand and the FlashInfer
differences are not a session effect. These records are not read by `quantbench analyze`.
The November server logs for these three runs are kept in `logs/2026-11-01-vllm-baselines/`
(the per-run log path is shared, and the controls overwrote it).
