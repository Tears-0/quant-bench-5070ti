"""ExLlamaV3 engine adapter (EXL3, trellis/QTIP-based quantization).

EXL3 is the strongest quality-per-bit contender in the matrix and the format most people
have not benchmarked properly; its continuous bits-per-weight knob is what makes a smooth
quality-vs-bpw curve possible (§4.2). ExLlamaV3 has no maintained HTTP server surface, so
this adapter uses the Python API in-process — inside the worker subprocess, imported lazily,
so a broken install cannot take down the CLI (§11.1).

Written against ExLlamaV3 1.6.5 (official Windows wheel, Triton kernels; see
``docs/install/exllamav3.md``). Design choices mirror the llama.cpp adapter so the engines
are comparable:

* **Generation uses the engine's own scheduler.** ExLlamaV3 manages a *paged* KV cache
  (block tables, per-sequence lengths) through its ``Generator``; re-implementing that here
  would be fragile and unrepresentative. Each request is a greedy ``Job``
  (``ArgmaxSampler``) with ``min_new_tokens = max_new_tokens = N`` and no stop conditions —
  the ``ignore_eos`` equivalent (§6.5). A token's arrival time is taken when ``iterate()``
  hands it back to the host, the same meaning as an SSE frame arriving from llama-server.
* **No prefix reuse.** The paged cache deduplicates identical prompt pages across jobs;
  measured iterations repeat one prompt, so the page table is re-randomized before every
  iteration (otherwise iteration 2+ would skip prefill and TTFT would be meaningless).
* **Scoring** is a cache-less forward (``attn_mode = flash_attn_nc``) over each chunk of the
  fixed evaluation stream, with an fp32 log-softmax in row slices, exactly like the
  Transformers scorer.
"""

from __future__ import annotations

import contextlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from quantbench.engines.base import (
    BaseEngine,
    EngineMetadata,
    EngineOOM,
    EngineUnsupported,
    GenReport,
    LoadReport,
    PreflightResult,
    ScoreReport,
    SequenceTiming,
)
from quantbench.schema import RunSpec

MB = 1024 * 1024
PAGE_SIZE = 256  # ExLlamaV3 cache page size, tokens

KV_BITS = {"q8_0": 8, "q6": 6, "q5": 5, "q4_0": 4}


def _is_oom(exc: BaseException) -> bool:
    # the loader's own pre-check ("Insufficient VRAM in split for model and cache") is an
    # OOM too: it refuses a model + cache that does not fit rather than letting CUDA fail
    text = str(exc).lower()
    return (
        "out of memory" in text
        or "insufficient vram" in text
        or type(exc).__name__ == "OutOfMemoryError"
    )


class ExLlamaV3Engine(BaseEngine):
    name = "exllamav3"

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self.cache: Any = None
        self.tokenizer: Any = None
        self.generator: Any = None
        self._torch: Any = None
        self._meta: dict[str, Any] = {}

    # -- lifecycle ---------------------------------------------------------------------

    def preflight(self, spec: RunSpec) -> PreflightResult:
        try:
            import exllamav3  # noqa: F401
            import torch
        except ImportError as exc:
            return PreflightResult(
                ok=False,
                reason=f"install requirements/exl3.txt (see docs/install/exllamav3.md): {exc}",
                can_generate=False,
            )
        if not torch.cuda.is_available():
            return PreflightResult(ok=False, reason="CUDA is not available", can_generate=False)
        if "sm_120" not in torch.cuda.get_arch_list():
            return PreflightResult(
                ok=False,
                reason=f"torch build lacks sm_120 kernels: {list(torch.cuda.get_arch_list())}",
                can_generate=False,
            )
        path = spec.quant.artifact_path
        if not path or not (Path(path) / "config.json").exists():
            return PreflightResult(ok=False, reason=f"EXL3 artifact missing: {path}")
        kv = (spec.engine.kv_cache_dtype or "fp16").lower()
        if kv not in {"fp16", "f16", "auto", *KV_BITS}:
            return PreflightResult(ok=False, reason=f"unsupported kv_cache_dtype {kv!r}")
        return PreflightResult(ok=True, can_generate=True, can_score=True)

    def _cache_layer(self, spec: RunSpec) -> dict[str, Any]:
        """Map this repo's KV dtype vocabulary onto ExLlamaV3's cache layer classes."""
        from exllamav3 import CacheLayer_fp16, CacheLayer_quant

        kv = (spec.engine.kv_cache_dtype or "fp16").lower()
        if kv in {"fp16", "f16", "auto"}:
            return {"layer_type": CacheLayer_fp16}
        bits = KV_BITS[kv]
        return {"layer_type": CacheLayer_quant, "k_bits": bits, "v_bits": bits}

    def load(self, spec: RunSpec) -> LoadReport:
        import torch
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer

        self._torch = torch
        path = str(spec.quant.artifact_path)
        w = spec.workload
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        try:
            config = Config.from_directory(path)
            self.model = Model.from_config(config)
            # ExLlamaV3 allocates cache tensors during model.load(), so the Cache must be
            # constructed first. Weights and KV are then split using the cache's own
            # storage_size() (engine-reported), not a second allocation delta.
            batch = max(1, w.batch_size)
            chunk = 2048
            if w.kind != "quality":
                tokens = (w.prompt_tokens + w.generate_tokens) * batch
                max_tokens = (math.ceil(tokens / PAGE_SIZE) + batch) * PAGE_SIZE
                self.cache = Cache(
                    self.model,
                    max_num_tokens=max_tokens,
                    max_batch_size=batch,
                    **self._cache_layer(spec),
                )
                # load() simulates one prefill chunk through the cache, so a chunk must fit
                # in it; size the chunk to the cache rather than inflating the cache (which
                # would overstate KV memory for short workloads).
                chunk = min(2048, max_tokens)
            self.model.load(max_chunk_size=chunk)
            torch.cuda.synchronize()
            total_mb = (torch.cuda.memory_allocated() - before) / MB
            kv_mb = (
                sum(layer.storage_size() for layer in self.cache.layers.values()) / MB
                if self.cache is not None
                else None
            )
            weights_mb = total_mb - (kv_mb or 0.0)
            self._meta["kv_mb"] = kv_mb
            self.tokenizer = Tokenizer.from_config(config)
            if self.cache is not None:
                self.generator = Generator(
                    model=self.model,
                    cache=self.cache,
                    tokenizer=self.tokenizer,
                    max_batch_size=batch,
                    max_chunk_size=chunk,
                )
                self._meta["max_chunk_size"] = chunk
        except Exception as exc:
            if _is_oom(exc):
                raise EngineOOM(str(exc)) from exc
            raise EngineUnsupported(f"{type(exc).__name__}: {exc}") from exc
        load_time = time.perf_counter() - t0
        self._loaded = True
        self._meta.update(
            {
                "bpw": spec.quant.bits_nominal,
                "kv_cache_dtype": (spec.engine.kv_cache_dtype or "fp16").lower(),
                "attention": "exllamav3 triton (flash_attn mode)",
                "page_size": PAGE_SIZE,
            }
        )
        weight_bytes = sum(f.stat().st_size for f in Path(path).glob("*.safetensors")) or None
        return LoadReport(
            load_time_s=load_time,
            vram_weights_mb=weights_mb,
            weight_file_bytes=weight_bytes,
            kv_cache_mb_reported=kv_mb,
            extra=dict(self._meta),
        )

    def teardown(self) -> None:
        if self._torch is not None:
            self.generator = None
            self.cache = None
            if self.model is not None:
                with contextlib.suppress(Exception):  # best effort on the way out
                    self.model.unload()
            self.model = None
            self._torch.cuda.empty_cache()
        self._loaded = False

    # -- generation --------------------------------------------------------------------

    def generate(self, batch: list[list[int]], spec: RunSpec) -> GenReport:
        torch = self._torch
        if torch is None or self.generator is None:
            raise EngineUnsupported("exllamav3: generate() called before load()")
        from exllamav3 import ArgmaxSampler, Job

        w = spec.workload
        n_gen = w.generate_tokens
        # No prefix reuse between measured iterations (see module docstring).
        self.generator.pagetable.reset_page_table()
        jobs = [
            Job(
                input_ids=torch.tensor([ids], dtype=torch.long),
                max_new_tokens=n_gen,
                min_new_tokens=n_gen if w.ignore_eos else 0,
                sampler=ArgmaxSampler(),
                seed=w.seed,
                stop_conditions=[] if w.ignore_eos else [self.tokenizer.eos_token_id],
                identifier=i,
            )
            for i, ids in enumerate(batch)
        ]
        stamps: dict[int, list[float]] = {i: [] for i in range(len(batch))}
        finish: dict[int, str | None] = {i: None for i in range(len(batch))}
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            self.generator.enqueue(jobs)
            while self.generator.num_remaining_jobs():
                results = self.generator.iterate()
                now_ms = (time.perf_counter() - t0) * 1000.0
                for r in results:
                    if r.get("stage") != "streaming":
                        continue
                    ident = int(r["job"].identifier)
                    toks = r.get("token_ids")
                    n = int(toks.numel()) if toks is not None else 0
                    stamps[ident].extend([now_ms] * n)
                    if r.get("eos"):
                        finish[ident] = str(r.get("eos_reason") or "length")
        except Exception as exc:
            if _is_oom(exc):
                raise EngineOOM(str(exc)) from exc
            raise
        wall_ms = (time.perf_counter() - t0) * 1000.0
        sequences = [
            SequenceTiming(
                submit_ms=0.0,
                token_timestamps_ms=stamps[i],
                prompt_tokens=len(batch[i]),
                generated_tokens=len(stamps[i]),
                finish_reason=finish[i],
            )
            for i in range(len(batch))
        ]
        return GenReport(
            sequences=sequences,
            wall_time_ms=wall_ms,
            submit_ms=0.0,
            vram_kv_mb=self._meta.get("kv_mb"),
            vram_peak_allocated_mb=torch.cuda.max_memory_allocated() / MB,
            extra={"scheduler": "exllamav3.Generator"},
        )

    # -- scoring -----------------------------------------------------------------------

    def score(self, tokens: Any, spec: RunSpec) -> ScoreReport:
        import torch

        from quantbench.metrics.quality import LogprobArtifact

        if self.model is None:
            raise EngineUnsupported("exllamav3: score() called before load()")

        ids = np.asarray(tokens["ids"], dtype=np.int64)
        ctx = int(tokens.get("ctx", 2048))
        stride = int(tokens.get("stride", ctx))
        topk = int(tokens.get("topk", 128))
        row_block = int(tokens.get("row_block", 256))
        ref_topk_ids = tokens.get("ref_topk_ids")

        topk_ids: list[np.ndarray[Any, Any]] = []
        topk_lps: list[np.ndarray[Any, Any]] = []
        tgt_ids: list[np.ndarray[Any, Any]] = []
        tgt_lps: list[np.ndarray[Any, Any]] = []
        aligned: list[np.ndarray[Any, Any]] = []
        position = 0
        try:
            with torch.inference_mode():
                for start in range(0, max(len(ids) - 1, 0), stride):
                    chunk = ids[start : start + ctx]
                    if len(chunk) < 2:
                        break
                    inp = torch.tensor(chunk[None, :], dtype=torch.long)
                    logits = self.model.forward(
                        input_ids=inp, params={"attn_mode": "flash_attn_nc"}
                    )
                    logits = logits[0, :-1]
                    targets = inp[0, 1:].to(logits.device)
                    n = logits.shape[0]
                    ref_rows = (
                        torch.as_tensor(
                            np.asarray(ref_topk_ids)[position : position + n],
                            dtype=torch.long,
                            device=logits.device,
                        )
                        if ref_topk_ids is not None
                        else None
                    )
                    for lo in range(0, n, row_block):
                        hi = min(lo + row_block, n)
                        lp = torch.log_softmax(logits[lo:hi].float(), dim=-1)
                        vals, idx = torch.topk(lp, k=topk, dim=-1)
                        topk_ids.append(idx.cpu().numpy())
                        topk_lps.append(vals.cpu().numpy())
                        tgt = targets[lo:hi]
                        tgt_ids.append(tgt.cpu().numpy())
                        tgt_lps.append(lp.gather(1, tgt[:, None]).squeeze(1).cpu().numpy())
                        if ref_rows is not None:
                            aligned.append(lp.gather(1, ref_rows[lo:hi]).cpu().numpy())
                        del lp
                    del logits
                    position += n
        except Exception as exc:
            if _is_oom(exc):
                raise EngineOOM(str(exc)) from exc
            raise

        if not topk_ids:
            raise EngineUnsupported("evaluation stream is too short to score")
        artifact = LogprobArtifact(
            topk_ids=np.concatenate(topk_ids).astype(np.int64),
            topk_logprobs=np.concatenate(topk_lps).astype(np.float64),
            target_ids=np.concatenate(tgt_ids).astype(np.int64),
            target_logprobs=np.concatenate(tgt_lps).astype(np.float64),
            ref_aligned_logprobs=np.concatenate(aligned).astype(np.float64) if aligned else None,
            meta={
                "engine": self.name,
                "model": spec.model.name,
                "quant": f"{spec.quant.format}:{spec.quant.variant}",
                "ctx": ctx,
                "stride": stride,
                "topk": topk,
                "eval_stream_sha": tokens.get("eval_stream_sha"),
            },
        )
        artifact.save(Path(tokens["out_path"]))
        nll = float(-artifact.target_logprobs.sum())
        return ScoreReport(
            n_positions=artifact.n_positions,
            scored_by_engine=self.name,
            artifact_path=str(tokens["out_path"]),
            ppl=float(np.exp(nll / artifact.n_positions)),
            nll_sum=nll,
        )

    # -- metadata ----------------------------------------------------------------------

    def describe(self) -> EngineMetadata:
        version = None
        try:
            from exllamav3.version import __version__

            version = str(__version__)
        except ImportError:
            pass
        return EngineMetadata(
            name=self.name,
            version=version,
            attention_backend=self._meta.get("attention", "exllamav3 triton"),
            kv_cache_dtype=self._meta.get("kv_cache_dtype"),
            kernels=["exl3 trellis (triton)"],
            extra=dict(self._meta),
        )
