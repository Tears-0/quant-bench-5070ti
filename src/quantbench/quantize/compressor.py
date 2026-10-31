"""AWQ (W4A16) and FP8 (W8A8) production via ``llm-compressor``.

``AutoAWQ`` is deprecated and archived — this repo does not use it (§4.2). Its
functionality moved into ``llm-compressor``, which is also the FP8 path.

FP8 on consumer Blackwell is *conditional*: GB203 has FP8 tensor cores but the vLLM
``cutlass_scaled_mm`` path for block-scaled FP8 has had ``sm_120`` gaps. Producing the
artifact is not evidence that it runs; that is verified empirically by the vLLM engine, and
a failure is recorded as a finding (§3.2, §12).
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from quantbench.quantize.base import (
    QuantizationError,
    QuantizeResult,
    calibration_documents,
    finalize,
)


def _version() -> str | None:
    try:
        import llmcompressor

        return getattr(llmcompressor, "__version__", None)
    except ImportError:
        return None


def _load_calibration(path: Path, n_samples: int, max_seq_len: int, tokenizer: Any) -> Any:
    from datasets import Dataset

    data = Dataset.from_dict({"text": calibration_documents(path, n_samples)})
    return data.map(
        lambda row: tokenizer(row["text"], truncation=True, max_length=max_seq_len, padding=False),
        remove_columns=data.column_names,
    )


def _load_offloaded(model_dir: Path, cpu_budget_gib: float, offload_dir: Path) -> Any:
    """Load BF16 weights with a CPU budget, spilling the rest to disk.

    llm-compressor holds the whole model off-GPU and onloads one decoder layer at a time;
    8B/14B BF16 do not fit in WSL2's default RAM, so accelerate places what does not fit
    in ``offload_dir`` and llm-compressor converts that into its own CPU+disk offloading.
    Placement changes speed only, not the arithmetic of the calibrated layer.
    """
    from transformers import AutoModelForCausalLM

    offload_dir.mkdir(parents=True, exist_ok=True)
    return AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype="auto",
        device_map="auto",
        max_memory={0: 0, "cpu": f"{cpu_budget_gib}GiB"},
        offload_folder=str(offload_dir),
    )


def quantize_awq(
    model_dir: Path,
    out_dir: Path,
    calibration_file: Path,
    n_samples: int = 512,
    max_seq_len: int = 512,
    cpu_budget_gib: float = 9.0,
    offload_dir: Path | None = None,
) -> QuantizeResult:
    """AWQ INT4 (W4A16, group 128, lm_head excluded) from the pinned local checkout.

    512 sequences of at most 512 tokens matches the imatrix calibration (c4-en-512seq).
    """
    try:
        from llmcompressor import oneshot
        from llmcompressor.modifiers.awq import AWQModifier
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise QuantizationError(f"install requirements/vllm.txt for llm-compressor: {exc}") from exc

    t0 = time.perf_counter()
    # QUANTBENCH_OFFLOAD_DIR puts the spill on a fast local disk (WSL2's ext4 rather than
    # a 9P-mounted Windows drive); the folder is scratch and is removed on success
    scratch = os.environ.get("QUANTBENCH_OFFLOAD_DIR")
    offload = offload_dir or (
        Path(scratch) / out_dir.name if scratch else out_dir.with_name(out_dir.name + "-offload")
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = _load_offloaded(model_dir, cpu_budget_gib, offload)
    recipe = AWQModifier(scheme="W4A16", targets=["Linear"], ignore=["lm_head"])
    oneshot(
        model=model,
        processor=tokenizer,
        dataset=_load_calibration(calibration_file, n_samples, max_seq_len, tokenizer),
        recipe=recipe,
        max_seq_length=max_seq_len,
        num_calibration_samples=n_samples,
        output_dir=str(out_dir),
    )
    tokenizer.save_pretrained(out_dir)
    del model
    shutil.rmtree(offload, ignore_errors=True)
    return finalize(
        QuantizeResult(
            artifact_path=out_dir,
            producer="llm-compressor(AWQModifier)",
            producer_version=_version(),
            command=[
                "llmcompressor.oneshot",
                str(model_dir),
                "W4A16",
                f"calib={calibration_file.name}",
                f"n={n_samples}",
                f"seq={max_seq_len}",
                f"cpu_budget={cpu_budget_gib}GiB",
            ],
            duration_s=time.perf_counter() - t0,
            calibration_dataset=f"{calibration_file.name}[:{n_samples}]@{max_seq_len}",
            extra={"scheme": "W4A16", "group_size": 128, "ignored": ["lm_head"]},
        )
    )


def quantize_fp8(
    model_id: str,
    out_dir: Path,
    dynamic: bool = True,
    revision: str | None = None,
) -> QuantizeResult:
    """FP8 W8A8. Dynamic activation scales need no calibration data."""
    try:
        from llmcompressor import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise QuantizationError(f"install requirements/vllm.txt for llm-compressor: {exc}") from exc

    t0 = time.perf_counter()
    scheme = "FP8_DYNAMIC" if dynamic else "FP8"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype="auto")
    oneshot(
        model=model,
        recipe=QuantizationModifier(targets=["Linear"], scheme=scheme, ignore=["lm_head"]),
        output_dir=str(out_dir),
    )
    tokenizer.save_pretrained(out_dir)
    return finalize(
        QuantizeResult(
            artifact_path=out_dir,
            producer="llm-compressor(QuantizationModifier)",
            producer_version=_version(),
            command=["llmcompressor.oneshot", model_id, scheme],
            duration_s=time.perf_counter() - t0,
            calibration_dataset=None if dynamic else "activation-calibrated",
            extra={
                "scheme": scheme,
                "note": "kernel support on sm_120 is verified at run time, not here",
            },
        )
    )
