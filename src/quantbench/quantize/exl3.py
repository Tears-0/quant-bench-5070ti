"""EXL3 production via ExLlamaV3's converter (``exllamav3.conversion.convert_model``).

EXL3's continuous bits-per-weight knob is what makes a smooth quality-vs-bpw curve
possible, so this is the format that most directly tests "how much quality does a bit buy"
(§4.2, figure 2). Conversions at {3.0, 4.0, 5.0, 6.0} bpw come from the *same* source
checkpoint with the same calibration settings, so bpw is the only variable.

The converter ships inside the prebuilt wheel (no source checkout needed) and is run as a
module in the engine environment (``requirements/exl3.txt``).

Calibration (§6.7): the converter's bundled mix (c4, code, multilingual, technical, wiki,
tiny; 250 rows x 2048 tokens by default) gives 43% of its rows to Wikipedia text. That mix
was checked against the WikiText-2 test split before use: 0 of 7,024 long lines and 0 of
307,022 twelve-word shingles of ``wiki.utf8`` occur in the evaluation corpus (the same check
on the corpus against itself matches 100%), and likewise for the other bundled files. The
record names the mix and the check.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

from quantbench.quantize.base import QuantizeResult, finalize, run_command

CALIBRATION = (
    "exllamav3 bundled mix (c4/code/multilingual/technical/wiki/tiny, 250x2048); "
    "verified disjoint from WikiText-2 test (0 shared 12-word shingles)"
)


ALLOC_CONF = "max_split_size_mb:512,garbage_collection_threshold:0.8"


def _version() -> str | None:
    try:
        from exllamav3.version import __version__

        return str(__version__)
    except ImportError:
        return None


def convert(
    model_dir: Path,
    out_dir: Path,
    bpw: float,
    head_bpw: float | None = None,
    work_dir: Path | None = None,
    calibration_dataset: str | None = None,
) -> QuantizeResult:
    """Convert an HF checkpoint to EXL3 at the requested bits-per-weight."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work = work_dir or out_dir.with_name(out_dir.name + "-work")
    work.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "exllamav3.conversion.convert_model",
        "-i",
        str(model_dir),
        "-o",
        str(out_dir),
        "-w",
        str(work),
        "-b",
        str(bpw),
    ]
    if head_bpw is not None:
        cmd += ["-hb", str(head_bpw)]
    if (work / "args.json").exists():
        cmd.append("--resume")  # the converter checkpoints; an interrupted job resumes

    t0 = time.perf_counter()
    # Windows PyTorch has no expandable segments; capping block splits keeps the 2.9 GiB
    # lm_head refit of 14B from failing on a fragmented cache. Allocation only, not math.
    log = run_command(cmd, timeout=12 * 3600, env={"PYTORCH_CUDA_ALLOC_CONF": ALLOC_CONF})
    result = finalize(
        QuantizeResult(
            artifact_path=out_dir,
            producer="exllamav3.conversion.convert_model",
            producer_version=_version(),
            command=cmd,
            duration_s=time.perf_counter() - t0,
            calibration_dataset=calibration_dataset or CALIBRATION,
            log_tail=log[-4000:],
            extra={
                "bpw": bpw,
                "head_bpw": head_bpw,
                "work_dir": str(work),
                "pytorch_cuda_alloc_conf": ALLOC_CONF,
            },
        )
    )
    # The work dir holds resume checkpoints (~3x the source checkpoint: 32 GB for 14B).
    # Once the artifact and its manifest exist it is dead weight on a full disk.
    shutil.rmtree(work, ignore_errors=True)
    return result
