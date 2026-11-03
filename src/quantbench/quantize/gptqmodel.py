"""GPTQ INT4 production via ``GPTQModel``.

``AutoGPTQ`` is archived — this repo does not use it (§4.2). ``GPTQModel`` is the
maintained successor and carries the Blackwell-era GPTQ/AWQ kernel work, which matters
because the resulting checkpoint has to run on ``sm_120`` through either vLLM's
``gptq_marlin`` path or Transformers.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from quantbench.quantize.base import (
    QuantizationError,
    QuantizeResult,
    calibration_documents,
    finalize,
)


def _version() -> str | None:
    try:
        import gptqmodel

        return getattr(gptqmodel, "__version__", None)
    except ImportError:
        return None


def quantize_gptq(
    model_dir: Path,
    out_dir: Path,
    calibration_file: Path,
    n_samples: int = 512,
    max_seq_len: int = 512,
    bits: int = 4,
    group_size: int = 128,
) -> QuantizeResult:
    """Produce a GPTQ INT4 (W4A16) checkpoint from the pinned local checkout.

    Calibration is the same file and the same 512 documents x <= 512 tokens as AWQ and the
    imatrix (c4-en-512seq), so the INT4 arms differ in algorithm, not in data (§6.7).
    """
    try:
        from gptqmodel import GPTQModel, QuantizeConfig
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise QuantizationError(f"install requirements/vllm.txt for GPTQModel: {exc}") from exc

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    # plain dicts: GPTQModel 7.6 rejects transformers' BatchEncoding as a calibration row
    calibration = []
    for doc in calibration_documents(calibration_file, n_samples):
        enc = tokenizer(doc, truncation=True, max_length=max_seq_len)
        calibration.append(
            {"input_ids": list(enc["input_ids"]), "attention_mask": list(enc["attention_mask"])}
        )
    # GPTQModel keeps the not-yet-quantized layers on disk (offload_to_disk, its default),
    # which is what lets 8B BF16 calibrate inside WSL2's 15 GiB; the spill goes to the same
    # scratch location as llm-compressor's (QUANTBENCH_OFFLOAD_DIR) and is removed on success
    scratch = os.environ.get("QUANTBENCH_OFFLOAD_DIR")
    offload = (
        Path(scratch) / out_dir.name if scratch else out_dir.with_name(out_dir.name + "-offload")
    )
    # desc_act=False: vLLM 0.32 refuses dynamic group activation ordering (desc_act=True,
    # a g_idx permutation at run time). GPTQModel then applies act_group_aware ordering
    # (static, at quantization time), which keeps most of act-order's benefit and needs no
    # runtime permutation
    config = QuantizeConfig(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=True,
        offload_to_disk=True,
        offload_to_disk_path=str(offload),
    )
    model = GPTQModel.load(str(model_dir), config)
    model.quantize(calibration, batch_size=1)
    model.save(str(out_dir))
    tokenizer.save_pretrained(out_dir)
    del model
    shutil.rmtree(offload, ignore_errors=True)

    return finalize(
        QuantizeResult(
            artifact_path=out_dir,
            producer="GPTQModel",
            producer_version=_version(),
            command=[
                "GPTQModel.quantize",
                str(model_dir),
                f"bits={bits}",
                f"group_size={group_size}",
                f"calib={calibration_file.name}",
                f"n={n_samples}",
                f"seq={max_seq_len}",
            ],
            duration_s=time.perf_counter() - t0,
            calibration_dataset=f"{calibration_file.name}[:{n_samples}]@{max_seq_len}",
            extra={
                "bits": bits,
                "group_size": group_size,
                "desc_act": False,
                "act_group_aware": getattr(config, "act_group_aware", None),
                "sym": True,
                "true_sequential": config.true_sequential,
                # modules that see too little calibration fall back to RTN; on a dense model
                # every module sees every token, but the setting is recorded with the artifact
                "fallback": str(config.fallback),
            },
        )
    )
