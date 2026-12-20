"""Every figure in the repo (requirements.md §9.2).

Rules this module enforces:

* **Deterministic.** Fixed rcParams, a fixed SVG hash salt, no timestamps in file metadata.
  Regenerating figures from unchanged results produces byte-identical files, so a diff in
  ``figures/`` always means a change in the data.
* **No GPU.** Figures regenerate from committed results on any machine.
* **No invented data.** A figure whose inputs are missing is *skipped* with a stated
  reason; it is never drawn from partial or estimated values.
* **Colorblind-safe.** The Okabe–Ito palette throughout, with marker shape carrying format
  family so the encoding survives greyscale printing.

Every figure carries a caption stating N and the hardware, per §9.2.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from quantbench.analysis import stats

#: Okabe–Ito, colorblind-safe.
PALETTE = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
    "#F0E442",  # yellow
    "#000000",  # black
    "#882255",  # wine
    "#44AA99",  # teal
    "#999999",  # grey
    "#117733",  # dark green
]

#: KL estimator -> (line style, legend label). Never pooled on one line (methodology §2).
ESTIMATOR_STYLES: dict[str, tuple[str, str]] = {
    "llama-perplexity": ("-", "full-vocab KL vs F16 GGUF (llama.cpp)"),
    "topk-reference": ("--", "top-128 KL vs BF16 (Transformers)"),
}

FORMAT_MARKERS = {
    "gguf": "o",
    "awq": "s",
    "gptq": "D",
    "exl3": "^",
    "fp8": "v",
    "nf4": "P",
    "bf16": "*",
    "fp16": "*",
}

VRAM_CEILING_MB = 16303  # RTX 5070 Ti, as reported by NVML; overridden by the caller


@dataclass
class FigureResult:
    name: str
    paths: list[Path] = field(default_factory=list)
    skipped: bool = False
    reason: str | None = None
    n: int = 0


def apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (8.0, 5.0),
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "legend.frameon": False,
            "svg.hashsalt": "quant-bench-5070ti",  # deterministic element ids
            "svg.fonttype": "none",
            "path.simplify": False,
        }
    )


_CAPTIONS: dict[int, str] = {}


def caption(fig: Figure, text: str) -> None:
    """Attach a caption; :func:`save` places it beneath everything the axes draw."""
    _CAPTIONS[id(fig)] = text


def _place_caption(fig: Figure) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    bottoms = [bb.y0 for ax in fig.axes if (bb := ax.get_tightbbox(renderer)) is not None]
    y_px = min(bottoms) if bottoms else 0.0
    # a figure-level legend hangs just under the panels (tick labels included), and the
    # caption goes under that
    if fig.legends:
        for legend in fig.legends:
            legend.set_bbox_to_anchor((0.5, y_px / fig.bbox.height - 0.01), fig.transFigure)
        fig.canvas.draw()
        y_px = min([y_px, *(lg.get_window_extent(renderer).y0 for lg in fig.legends)])
    text = _CAPTIONS.pop(id(fig), None)
    if text is None:
        return
    y = y_px / fig.bbox.height - 0.02
    fig.text(0.0, y, text, fontsize=8, va="top", ha="left", wrap=True, color="#444444")


def estimator_note(frame: pd.DataFrame) -> str:
    """Which KL estimator(s) a figure's points came from (methodology §2)."""
    names = sorted(
        {str(e) for e in frame.get("kl_estimator", pd.Series(dtype=str)).dropna().unique()}
    )
    labels = {
        "llama-perplexity": "full-vocabulary KL vs F16 GGUF (llama.cpp)",
        "topk-reference": "top-k KL vs BF16 (Transformers reference)",
    }
    if not names:
        return ""
    text = "; ".join(labels.get(n, n) for n in names)
    warn = " Mixed estimators: compare within one only." if len(names) > 1 else ""
    return f"KL: {text}.{warn}"


def hardware_note(frame: pd.DataFrame) -> str:
    gpus = sorted({str(g) for g in frame.get("gpu_name", pd.Series(dtype=str)).dropna().unique()})
    drivers = sorted({str(d) for d in frame.get("driver", pd.Series(dtype=str)).dropna().unique()})
    flags = frame.get("is_wsl", pd.Series(dtype=bool)).fillna(False).astype(bool)
    parts = [", ".join(gpus) or "hardware not recorded"]
    if drivers:
        parts.append(f"driver {', '.join(drivers)}")
    if flags.all() and len(flags):
        parts.append("WSL2 (latency-noisy)")
    elif flags.any():
        wsl_engines = sorted({str(e) for e in frame.loc[flags, "engine"].dropna()})
        parts.append(f"native Windows; {', '.join(wsl_engines)} in WSL2 (a separate session)")
    return " | ".join(parts)


def vram_note(frame: pd.DataFrame) -> str:
    modes = set(frame.get("vram_accounting", pd.Series(dtype=str)).dropna().unique())
    if modes == {"per_process"}:
        return "Peak is process-level NVML, which exceeds the allocator figure."
    if modes and modes <= {"per_process", "per_process_wddm"}:
        return (
            "Peak is per-process GPU memory (Windows GPU Process Memory counters where NVML "
            "has none under WDDM), which exceeds the allocator figure."
        )
    if "device_wide" in modes and modes & {"per_process", "per_process_wddm"}:
        return (
            "Peak is per-process (Windows GPU Process Memory counters) for native runs; under "
            "WSL2 there is no per-process accounting, so it is device-wide minus the pre-load "
            "baseline."
        )
    if "device_wide" in modes:
        return (
            "Peak is device-wide NVML minus the pre-load baseline: this driver model (Windows "
            "WDDM) offers no per-process accounting, so other processes' VRAM is subtracted, "
            "not attributed."
        )
    return "VRAM accounting mode not recorded."


def save(fig: Figure, out_dir: Path, name: str, watermark: bool = False) -> list[Path]:
    if watermark:
        fig.text(
            0.5,
            0.5,
            "SYNTHETIC DATA",
            fontsize=44,
            color="#CC0000",
            alpha=0.18,
            ha="center",
            va="center",
            rotation=30,
            transform=fig.transFigure,
        )
    for ax in fig.axes:
        # Minor tick labels on a log axis collide ("3x10^-3 4x10^-3"); majors suffice.
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale() == "log":
            ax.yaxis.set_minor_formatter(NullFormatter())
    _place_caption(fig)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for suffix, metadata in ((".svg", {"Date": None}), (".png", {"Software": None})):
        path = out_dir / f"{name}{suffix}"
        fig.savefig(path, metadata=metadata)
        paths.append(path)
    plt.close(fig)
    return paths


def _num(value: object, default: float = float("nan")) -> float:
    """Coerce a dataframe cell to a float for plotting; never raises."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _at_batch(frame: pd.DataFrame, batch_size: int = 1) -> pd.DataFrame:
    """Rows at one batch size, tolerating frames that never recorded the column."""
    if "batch_size" not in frame.columns:
        return frame
    return frame.loc[frame["batch_size"] == batch_size]


def _skip(name: str, reason: str) -> FigureResult:
    return FigureResult(name=name, skipped=True, reason=reason)


def _color_map(values: list[str]) -> dict[str, str]:
    return {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(sorted(set(values)))}


# --------------------------------------------------------------------------------------
# 1. headline Pareto — the README hero image
# --------------------------------------------------------------------------------------


def _variant_label(format_variant: object) -> str:
    """Short point label: the GGUF type, else the format family (AWQ and GPTQ are both INT4)."""
    fmt, _, variant = str(format_variant).partition(":")
    if fmt == "gguf":
        return variant
    if fmt == "exl3":
        return f"EXL3 {variant}"
    return fmt.upper()


def fig_headline_pareto(
    frame: pd.DataFrame, out_dir: Path, watermark: bool = False
) -> FigureResult:
    name = "01-headline-pareto"
    joined = stats.quality_vs_latency(frame, batch_size=1)
    joined = joined.dropna(subset=["kl_mean", "decode_tok_s_p50"]) if not joined.empty else joined
    # one panel per model, like-for-like rows only: a frontier pooled across model sizes
    # would only say that smaller models are faster
    joined = stats.canonical_b1(joined)
    if joined.empty:
        return _skip(name, "no configuration has both a batch-1 latency run and a KL measurement")

    models = sorted(joined["model"].astype(str).unique(), key=_model_order)
    colors = _color_map([str(e) for e in joined["engine"].unique()])
    fig, axes = plt.subplots(
        1, len(models), figsize=(4.6 * len(models), 4.8), squeeze=False, sharex=True
    )
    for ax, model in zip(axes[0], models, strict=True):
        sub = joined[joined["model"].astype(str) == model]
        for row in sub.itertuples():
            family = str(row.format_variant).split(":")[0]
            weights = getattr(row, "vram_weights_mb", None)
            ax.scatter(
                _num(row.kl_mean),
                _num(row.decode_tok_s_p50),
                s=30 + (0.012 * weights if weights and pd.notna(weights) else 30),
                c=colors[str(row.engine)],
                marker=FORMAT_MARKERS.get(family, "o"),
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
            )
            ax.annotate(
                _variant_label(row.format_variant),
                (_num(row.kl_mean), _num(row.decode_tok_s_p50)),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=7,
                color="#333333",
            )
        front = stats.pareto_frontier(sub, x="kl_mean", y="decode_tok_s_p50")
        edge = front[front["pareto"]].sort_values("kl_mean")
        if len(edge) > 1:
            ax.plot(
                edge["kl_mean"],
                edge["decode_tok_s_p50"],
                color="#666666",
                lw=1.2,
                ls="--",
                zorder=2,
            )
        prompt = sub["prompt_tokens"].dropna()
        ax.set_title(f"{model}" + (f" — {int(prompt.iloc[0])}-token prompt" if len(prompt) else ""))
        ax.set_xscale("log")
        ax.set_xlabel("KL vs FP16 reference (nats/token, log)")
    axes[0][0].set_ylabel("decode tok/s at batch 1 (higher is better)")
    handles = [Line2D([], [], marker="o", ls="", color=c, label=e) for e, c in colors.items()]
    axes[0][-1].legend(handles=handles, title="engine", loc="best")
    fig.suptitle("Quality cost vs decode speed, batch 1", fontweight="bold")
    caption(
        fig,
        f"N = {len(joined)} configurations. Marker size ∝ weight memory, shape = format "
        "family, dashed line = Pareto frontier within the model. Default KV cache; one prompt "
        f"length per model. {estimator_note(joined)} {hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=len(joined))


def _model_order(model: str) -> float:
    """Sort "Qwen3-4B" < "Qwen3-14B" by parameter count, not lexically."""
    match = re.search(r"([0-9.]+)\s*[Bb]\b", model)
    return float(match.group(1)) if match else float("inf")


# --------------------------------------------------------------------------------------
# 2. quality vs effective bits-per-weight
# --------------------------------------------------------------------------------------


def fig_quality_vs_bpw(frame: pd.DataFrame, out_dir: Path, watermark: bool = False) -> FigureResult:
    name = "02-quality-vs-bpw"
    data = (
        frame.dropna(subset=["effective_bpw", "kl_mean"])
        if "effective_bpw" in frame
        else pd.DataFrame()
    )
    if data.empty:
        return _skip(name, "no rows with both effective_bpw and kl_mean")
    data = data.assign(
        family=data["format_variant"].astype(str).str.split(":").str[0],
        estimator=data.get("kl_estimator", pd.Series(index=data.index, dtype=str)).fillna(
            "unknown"
        ),
    )
    colors = _color_map([str(f) for f in data["family"].unique()])

    fig, ax = plt.subplots()
    # One series per (family, estimator): a line must never connect points measured by
    # different KL estimators, or a change of instrument would read as a trend (§6.1).
    for (family, estimator), group in data.groupby(["family", "estimator"]):
        group = group.sort_values("effective_bpw")
        ax.plot(
            group["effective_bpw"],
            group["kl_mean"],
            marker=FORMAT_MARKERS.get(str(family), "o"),
            color=colors[str(family)],
            ls=ESTIMATOR_STYLES.get(str(estimator), ("-", ""))[0],
            label=f"{family} · {ESTIMATOR_STYLES.get(str(estimator), ('', str(estimator)))[1]}",
        )
    ax.set_yscale("log")
    ax.set_xlabel("effective bits per weight (embedding-excluded)")
    ax.set_ylabel("KL divergence vs FP16 (nats/token, log scale)")
    ax.set_title("Quality per bit, by format family")
    ax.legend(title="format · KL estimator", fontsize=8)
    caption(
        fig,
        f"N = {len(data)} configurations. effective_bpw = non-embedding weight bytes x 8 / "
        f"non-embedding parameters. {estimator_note(data)} {hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=len(data))


# --------------------------------------------------------------------------------------
# 3. PPL vs KL disagreement (hypothesis H2)
# --------------------------------------------------------------------------------------


def fig_ppl_vs_kl(frame: pd.DataFrame, out_dir: Path, watermark: bool = False) -> FigureResult:
    name = "03-ppl-vs-kl"
    needed = {"ppl_wikitext2", "kl_mean"}
    if not needed.issubset(frame.columns):
        return _skip(name, "records carry no perplexity or KL columns")
    if "ppl_reference" not in frame.columns:
        return _skip(name, "records carry no same-positions reference perplexity")
    # Each row's delta is against *its own* reference over the identical scored positions:
    # a single global FP16 PPL would mix chunking conventions across engines (§6.1).
    data = frame.dropna(subset=[*needed, "ppl_reference"])
    if data.empty:
        return _skip(name, "no quantized rows with KL and a same-positions reference PPL")
    # percent, not absolute: the three models' reference PPLs differ by ~1.5x
    data = data.assign(
        ppl_delta=100.0 * (data["ppl_wikitext2"] - data["ppl_reference"]) / data["ppl_reference"]
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    ax.axhline(0.0, color="#999999", lw=0.8)
    est = data.get("kl_estimator", pd.Series(index=data.index, dtype=str)).fillna("unknown")
    data = data.assign(estimator=est)
    colors = _color_map([str(e) for e in data["estimator"].unique()])
    for row in data.itertuples():
        ax.scatter(
            _num(row.kl_mean),
            _num(row.ppl_delta),
            color=colors[str(row.estimator)],
            s=45,
            zorder=3,
        )
        size = re.search(r"([0-9.]+[Bb])\b", str(row.model))
        kv = str(getattr(row, "kv_cache_dtype", "") or "")
        ax.annotate(
            f"{size.group(1) if size else str(row.model)} {_variant_label(row.format_variant)}"
            + ("" if kv in stats.DEFAULT_KV_DTYPES or not kv else f" kv={kv}"),
            (_num(row.kl_mean), _num(row.ppl_delta)),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7,
        )
    ax.set_xscale("log")
    ax.set_xlabel("KL divergence vs FP16 (nats/token, log scale)")
    ax.set_ylabel("perplexity change vs FP16 reference, % (same scored positions)")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=c, label=ESTIMATOR_STYLES.get(e, ("", e))[1])
            for e, c in colors.items()
        ],
        title="KL estimator",
        fontsize=8,
    )
    ax.set_title("H2: does perplexity delta track KL divergence?")
    caption(
        fig,
        f"N = {len(data)}. Points far right but near zero on the y axis are quants whose "
        f"perplexity looks harmless while their output distribution has moved. Each delta "
        f"is against that row's own reference over identical positions. "
        f"{estimator_note(data)} {hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=len(data))


# --------------------------------------------------------------------------------------
# 4. VRAM composition
# --------------------------------------------------------------------------------------


def fig_vram_composition(
    frame: pd.DataFrame, out_dir: Path, watermark: bool = False, ceiling_mb: float = VRAM_CEILING_MB
) -> FigureResult:
    name = "04-vram-composition"
    if "vram_weights_mb" not in frame.columns:
        return _skip(name, "records carry no VRAM columns")
    latency = frame[frame["workload_kind"] == "latency"] if "workload_kind" in frame else frame
    latency = _at_batch(latency)
    # each model at its heaviest batch-1 point: the longest prompt it was timed at. One panel
    # per model, every KV variant kept (KV is the point of the comparison), backend sweeps not
    ok = latency[latency["status"] == "ok"].dropna(subset=["vram_weights_mb"])
    if ok.empty:
        return _skip(name, "no rows with measured VRAM")
    longest = ok.groupby("model")["prompt_tokens"].max()
    at_point = latency[latency["prompt_tokens"] == latency["model"].map(longest)]
    if "attention_backend" in at_point.columns:
        backend = at_point["attention_backend"].fillna("auto")
        usual = backend.groupby([at_point["model"], at_point["format_variant"]]).transform(
            lambda b: b.value_counts().index[0]
        )
        at_point = at_point[backend == usual]
    data = at_point[at_point["status"] == "ok"].dropna(subset=["vram_weights_mb"])
    oom = at_point[at_point["status"] == "oom"]
    peak_col = (
        "vram_peak_attributed_mb"
        if "vram_peak_attributed_mb" in data.columns
        else "vram_peak_nvsmi_mb"
    )
    models = sorted(longest.index.astype(str), key=_model_order)
    counts = [max(1, int((data["model"] == m).sum() + (oom["model"] == m).sum())) for m in models]
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(1.6 + 0.55 * sum(counts), 5.2),
        squeeze=False,
        sharey=True,
        gridspec_kw={"width_ratios": counts},
    )
    for ax, model in zip(axes[0], models, strict=True):
        sub = data[data["model"] == model].sort_values(peak_col)
        labels = [
            f"{r.format_variant} ({r.engine})"
            + (
                f"\nkv={r.kv_cache_dtype}"
                if r.kv_cache_dtype not in stats.DEFAULT_KV_DTYPES
                else ""
            )
            for r in sub.itertuples()
        ]
        weights = sub["vram_weights_mb"].fillna(0.0)
        kv = sub.get("vram_kv_mb", pd.Series(0.0, index=sub.index)).fillna(0.0)
        peak = sub[peak_col]
        other = (peak.fillna(weights + kv) - weights - kv).clip(lower=0.0)
        x = list(range(len(sub)))
        ax.bar(x, weights, color=PALETTE[0], label="weights")
        ax.bar(x, kv, bottom=weights, color=PALETTE[1], label="KV cache")
        ax.bar(x, other, bottom=weights + kv, color=PALETTE[2], label="activations + allocator")
        sub_oom = oom[oom["model"] == model]
        for offset, row in enumerate(sub_oom.itertuples()):
            ax.bar(
                len(sub) + offset,
                ceiling_mb,
                color="none",
                edgecolor=PALETTE[5],
                hatch="//",
                label="OOM",
            )
            labels.append(f"{row.format_variant} ({row.engine})\nOOM")
        ax.axhline(ceiling_mb, color="#CC0000", lw=1.0, ls="--")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
        ax.set_title(f"{model}, b1 × {int(longest[model])} tokens", fontsize=9)
    axes[0][0].set_ylabel("VRAM (MiB)")
    axes[0][0].text(
        -0.4,
        ceiling_mb,
        f"{ceiling_mb / 1024:.1f} GiB card",
        color="#CC0000",
        fontsize=7,
        va="bottom",
    )
    _shared_legend(fig, list(axes[0]))
    fig.suptitle("Where the 16 GB goes, at each model's longest batch-1 context", fontweight="bold")
    caption(
        fig,
        f"N = {len(data)} measured configurations plus {len(oom)} recorded OOMs (hatched). "
        "vLLM's bar is its up-front reservation (weights + a KV pool sized to 0.92 of the "
        f"card), not what the request needed. {vram_note(data)} {hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=len(data))


# --------------------------------------------------------------------------------------
# 5-6. scaling
# --------------------------------------------------------------------------------------


def _like_for_like(frame: pd.DataFrame) -> pd.DataFrame:
    """Successful latency rows on each configuration's default KV cache and attention backend.

    The KV and attention-backend sweeps are ablations with their own comparisons; drawn on
    the same line as the main runs they would zigzag between unrelated points. "Default"
    backend = the one most of that configuration's runs used.
    """
    data = frame
    if "status" in data.columns:
        data = data[data["status"] == "ok"]
    if "workload_kind" in data.columns:
        data = data[data["workload_kind"] == "latency"]
    if "kv_cache_dtype" in data.columns:
        data = data[data["kv_cache_dtype"].fillna("f16").isin(stats.DEFAULT_KV_DTYPES)]
    if "attention_backend" in data.columns and not data.empty:
        backend = data["attention_backend"].fillna("auto")
        keys = ["model", "format_variant", "engine"]
        usual = backend.groupby([data[k] for k in keys]).transform(
            lambda b: b.value_counts().index[0]
        )
        data = data[backend == usual]
    return data


def _series_colors(data: pd.DataFrame) -> dict[str, str]:
    return _color_map([f"{r.format_variant} ({r.engine})" for r in data.itertuples()])


def _facet(n: int, width: float = 4.6, height: float = 4.0) -> tuple[Figure, list[Any]]:
    """Up to three panels per row; unused cells of the last row are hidden."""
    ncols = min(n, 3)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows), squeeze=False)
    flat = [ax for row in axes for ax in row]
    for ax in flat[n:]:
        ax.set_visible(False)
    fig.subplots_adjust(top=1 - 0.7 / (height * nrows))  # headroom for the suptitle
    return fig, flat[:n]


def _shared_legend(fig: Figure, axes: list[Any]) -> None:
    """One legend for the whole figure, below the panels, each series listed once."""
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    # anchored under the panels by save(), once their real extents are known
    fig.legend(
        handles, labels, fontsize=7, loc="upper center", ncol=min(len(labels), 4), frameon=False
    )
    fig.subplots_adjust(hspace=0.45)


def fig_throughput_vs_batch(
    frame: pd.DataFrame, out_dir: Path, watermark: bool = False
) -> FigureResult:
    name = "05-throughput-vs-batch"
    col = "throughput_tok_s_total_p50"
    if col not in frame.columns:
        return _skip(name, "no aggregate throughput column")
    data = _like_for_like(frame).dropna(subset=[col, "batch_size", "prompt_tokens"])
    # a panel per (model, prompt length) that was swept over at least two batch sizes
    panels = [
        (model, int(_num(prompt)))
        for (model, prompt), g in data.groupby(["model", "prompt_tokens"])
        if g["batch_size"].nunique() >= 2
    ]
    panels.sort(key=lambda mp: (_model_order(str(mp[0])), mp[1]))
    if not panels:
        return _skip(name, "need at least two batch sizes at one model and prompt length")
    colors = _series_colors(data)
    fig, axes = _facet(len(panels))
    n = 0
    for ax, (model, prompt) in zip(axes, panels, strict=True):
        sub = data[(data["model"] == model) & (data["prompt_tokens"] == prompt)]
        n += len(sub)
        for (variant, engine), group in sub.groupby(["format_variant", "engine"]):
            group = group.sort_values("batch_size")
            label = f"{variant} ({engine})"
            ax.plot(
                group["batch_size"],
                group[col],
                marker=FORMAT_MARKERS.get(str(variant).split(":")[0], "o"),
                color=colors[label],
                label=label,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("batch size (log scale)")
        ax.set_ylabel("aggregate generated tokens/s")
        ax.set_title(f"{model}, {prompt}-token prompt")
    _shared_legend(fig, axes)
    fig.suptitle("Where batched INT4 kernels overtake GGUF (H3)", fontweight="bold")
    queued = ""
    if "kv_max_concurrency" in data.columns:
        q = data[pd.to_numeric(data["kv_max_concurrency"], errors="coerce") < data["batch_size"]]
        if not q.empty:
            shapes = sorted(
                {f"b{int(_num(r.batch_size))}×{int(_num(r.prompt_tokens))}" for r in q.itertuples()}
            )
            queued = (
                f" vLLM at {', '.join(shapes)} ran only part of the batch at once (its KV pool "
                "queued the rest), so those points are not fully concurrent."
            )
    caption(
        fig,
        f"N = {n} runs, default KV cache and attention backend. Generated tokens per second "
        "across the whole batch (median). A configuration absent at a batch size did not fit "
        f"there (OOM ledger in docs/failures.md).{queued} {hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=n)


def fig_ttft_vs_prompt(frame: pd.DataFrame, out_dir: Path, watermark: bool = False) -> FigureResult:
    name = "06-ttft-vs-prompt-length"
    if "ttft_ms_p50" not in frame.columns:
        return _skip(name, "no TTFT column")
    data = _at_batch(_like_for_like(frame).dropna(subset=["ttft_ms_p50", "prompt_tokens"]))
    models = [m for m, g in data.groupby("model") if g["prompt_tokens"].nunique() >= 2]
    models.sort(key=lambda m: _model_order(str(m)))
    if not models:
        return _skip(name, "need at least two prompt lengths at batch 1")
    colors = _series_colors(data)
    fig, axes = _facet(len(models))
    n = 0
    for ax, model in zip(axes, models, strict=True):
        sub = data[data["model"] == model]
        n += len(sub)
        for (variant, engine), group in sub.groupby(["format_variant", "engine"]):
            group = group.sort_values("prompt_tokens")
            label = f"{variant} ({engine})"
            ax.errorbar(
                group["prompt_tokens"],
                group["ttft_ms_p50"],
                yerr=group.get("ttft_ms_iqr", pd.Series(0.0, index=group.index)).fillna(0.0) / 2.0,
                marker=FORMAT_MARKERS.get(str(variant).split(":")[0], "o"),
                capsize=3,
                color=colors[label],
                label=label,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("prompt tokens (log scale)")
        ax.set_title(str(model))
    axes[0].set_ylabel("TTFT (ms, log scale), median with IQR whiskers")
    _shared_legend(fig, axes)
    fig.suptitle("Prefill scaling at batch 1", fontweight="bold")
    caption(fig, f"N = {n} runs. {hardware_note(frame)}.")
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=n)


# --------------------------------------------------------------------------------------
# 7. ITL distribution
# --------------------------------------------------------------------------------------


def fig_itl_distribution(
    frame: pd.DataFrame, out_dir: Path, watermark: bool = False
) -> FigureResult:
    name = "07-itl-distribution"
    cols = ["itl_ms_p50", "itl_ms_p90", "itl_ms_p95", "itl_ms_p99"]
    if not set(cols).issubset(frame.columns):
        return _skip(name, "records carry no ITL percentiles")
    data = _at_batch(_like_for_like(frame)).dropna(subset=cols)
    if data.empty:
        return _skip(name, "no batch-1 runs with ITL percentiles")
    # one prompt length per model (the shortest), so every line in a panel is the same work
    data = data[data["prompt_tokens"] == data.groupby("model")["prompt_tokens"].transform("min")]
    models = sorted(data["model"].astype(str).unique(), key=_model_order)
    quantiles = [50, 90, 95, 99]
    colors = _series_colors(data)
    fig, axes = _facet(len(models))
    for ax, model in zip(axes, models, strict=True):
        sub = data[data["model"].astype(str) == model]
        for row in sub.itertuples():
            label = f"{row.format_variant!s} ({row.engine!s})"
            ax.plot(
                [_num(getattr(row, c)) for c in cols],
                quantiles,
                marker=FORMAT_MARKERS.get(str(row.format_variant).split(":")[0], "o"),
                color=colors[label],
                label=label,
            )
        ax.set_xlabel("inter-token latency (ms)")
        ax.set_yticks(quantiles)
        ax.set_title(f"{model}, {int(sub['prompt_tokens'].iloc[0])}-token prompt")
    axes[0].set_ylabel("percentile")
    _shared_legend(fig, axes)
    fig.suptitle("ITL tail at batch 1 (the mean hides this)", fontweight="bold")
    caption(
        fig,
        f"N = {len(data)} runs. Quantile plot built from recorded p50/p90/p95/p99; the full "
        f"per-token timestamps live in results/raw/. {hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=len(data))


# --------------------------------------------------------------------------------------
# 8-9. context cliff and efficiency
# --------------------------------------------------------------------------------------


def fig_context_cliff(frame: pd.DataFrame, out_dir: Path, watermark: bool = False) -> FigureResult:
    name = "08-context-cliff"
    if "prompt_tokens" not in frame.columns or "status" not in frame.columns:
        return _skip(name, "records lack prompt length or status")
    runs = frame
    if "workload_kind" in runs.columns:
        runs = runs.loc[runs["workload_kind"] == "latency"]  # quality runs say nothing here
    runs = _at_batch(runs)
    runs = runs[runs["status"].isin(["ok", "oom"])]
    if runs.empty or not (runs["status"] == "ok").any():
        return _skip(name, "no successful batch-1 runs")
    keys = ["model", "format_variant", "engine", "kv_cache_dtype"]
    rows = []
    for key, group in runs.groupby(keys, dropna=False):
        fit = group.loc[group["status"] == "ok", "prompt_tokens"]
        if fit.empty:
            continue
        largest = int(fit.max())
        failed = group.loc[(group["status"] == "oom") & (group["prompt_tokens"] > largest)]
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "fit": largest,
                "oom_at": int(failed["prompt_tokens"].min()) if not failed.empty else None,
            }
        )
    table = pd.DataFrame(rows)
    models = sorted(table["model"].astype(str).unique(), key=_model_order)
    heights = [max(1, (table["model"].astype(str) == m).sum()) for m in models]
    fig, axes = plt.subplots(
        len(models),
        1,
        figsize=(8.0, 1.2 + 0.32 * sum(heights)),
        squeeze=False,
        sharex=True,
        gridspec_kw={"height_ratios": heights},
    )
    for ax, model in zip(axes[:, 0], models, strict=True):
        sub = table[table["model"].astype(str) == model].sort_values(["fit", "format_variant"])
        labels = [
            f"{r.format_variant} ({r.engine}), kv={r.kv_cache_dtype}" for r in sub.itertuples()
        ]
        ax.barh(labels, sub["fit"], color=PALETTE[0], label="largest tested context that fit")
        for i, r in enumerate(sub.itertuples()):
            if pd.notna(r.oom_at):
                ax.scatter(r.oom_at, i, marker="x", color=PALETTE[5], s=40, zorder=3)
        ax.set_title(str(model), fontsize=9, loc="left")
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xscale("log", base=2)
    axes[-1, 0].set_xlabel("prompt tokens at batch 1 (log scale)")
    handles = [
        Line2D([], [], color=PALETTE[0], lw=6, label="largest tested context that fit"),
        Line2D([], [], color=PALETTE[5], marker="x", ls="", label="next tested context: OOM"),
    ]
    axes[0, 0].legend(handles=handles, fontsize=7, loc="lower right")
    fig.suptitle(
        "Context cliff at batch 1, with and without KV quantization (H4)", fontweight="bold"
    )
    caption(
        fig,
        f"N = {len(runs)} batch-1 latency runs. A bar without a cross was not tested at a longer "
        "context, so it marks the end of the sweep, not a limit. vLLM's limit is its KV pool "
        "after a fixed 0.92 reservation. "
        f"{hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=len(table))


def fig_efficiency(frame: pd.DataFrame, out_dir: Path, watermark: bool = False) -> FigureResult:
    name = "09-tokens-per-joule"
    if "tokens_per_joule" not in frame.columns:
        return _skip(name, "no power measurements")
    data = frame.dropna(subset=["tokens_per_joule"]).sort_values("tokens_per_joule")
    if data.empty:
        return _skip(name, "no rows with tokens_per_joule")
    labels = [f"{r.format_variant} ({r.engine}) b{r.batch_size}" for r in data.itertuples()]
    fig, ax = plt.subplots(figsize=(8.0, max(4.0, 0.35 * len(data))))
    ax.barh(labels, data["tokens_per_joule"], color=PALETTE[2])
    ax.set_xlabel("tokens per joule (higher is better)")
    ax.set_title("Efficiency ranking")
    caption(
        fig,
        f"N = {len(data)} runs. Energy is trapezoidal integration of NVML power over the "
        f"measured window only (load and warmup excluded). {hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=len(data))


# --------------------------------------------------------------------------------------
# 10-11. accuracy retention and the imatrix ablation
# --------------------------------------------------------------------------------------


def fig_accuracy_retention(
    frame: pd.DataFrame, out_dir: Path, watermark: bool = False, paired: pd.DataFrame | None = None
) -> FigureResult:
    name = "10-accuracy-retention"
    if paired is None or paired.empty:
        return _skip(name, "no paired lm-eval comparisons (run `quantbench analyze`)")
    tasks = [
        t
        for t in ("arc_challenge", "hellaswag", "gsm8k", "mmlu_subset")
        if t in set(paired["task"])
    ]
    data = paired[paired["task"].isin(tasks)]
    cands = sorted(data["candidate"].unique())
    if not tasks or not cands:
        return _skip(name, "no candidate rows")

    fig, ax = plt.subplots(figsize=(max(8.0, 1.6 * len(tasks)), 5.0))
    width = 0.8 / len(cands)
    for i, cand in enumerate(cands):
        sub = data[data["candidate"] == cand].set_index("task").reindex(tasks)
        ret = sub["retention_pct"].astype(float)
        # paired 95% interval of the score, expressed as % of the reference score
        lo = 100.0 * (sub["reference"] + sub["ci_low"]) / sub["reference"]
        hi = 100.0 * (sub["reference"] + sub["ci_high"]) / sub["reference"]
        x = [j + (i - (len(cands) - 1) / 2) * width for j in range(len(tasks))]
        ax.bar(
            x,
            ret,
            width=width * 0.95,
            color=PALETTE[i % len(PALETTE)],
            label=str(cand),
            yerr=[(ret - lo).to_numpy(), (hi - ret).to_numpy()],
            capsize=3,
        )
        for xi, (task_name, row) in zip(x, sub.iterrows(), strict=False):
            if not bool(row["tied"]):
                ax.text(xi, float(hi[task_name]) + 0.3, "*", ha="center", fontsize=12)
    ax.axhline(100.0, color="#999999", lw=0.8, ls="--")
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(tasks)
    lowest = float(
        min(lo.min() for lo in [100.0 * (data["reference"] + data["ci_low"]) / data["reference"]])
    )
    ax.set_ylim(min(90.0, lowest - 1.0), 103.0)
    ax.set_ylabel("score as % of reference (paired 95% interval)")
    ax.set_title("Downstream accuracy retention")
    ax.legend(fontsize=8, loc="lower left")
    n_items = int(data.drop_duplicates("task")["n"].sum())
    caption(
        fig,
        f"{n_items:,} items; every configuration answered the same items with identical "
        f"prompts. Whiskers: paired per-item 95% interval; * = interval excludes 100% "
        f"(a real difference, not noise). GGUF scored dequantized via Transformers in fp16, "
        f"like the reference. {hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=len(data))


def fig_imatrix_ablation(
    frame: pd.DataFrame, out_dir: Path, watermark: bool = False
) -> FigureResult:
    name = "11-imatrix-ablation"
    if "imatrix" not in frame.columns or "kl_mean" not in frame.columns:
        return _skip(name, "no imatrix flag or KL column")
    data = frame.dropna(subset=["kl_mean"])
    # pair on the quant level: the imatrix artifact is its own variant ("Q4_K_M-imat"), and
    # only like-for-like KL (same estimator, default KV cache) is comparable
    data = data.assign(level=data["variant"].astype(str).str.removesuffix("-imat"))
    if "kv_cache_dtype" in data.columns:
        data = data[data["kv_cache_dtype"].fillna("f16").isin(["f16", "fp16", "bf16", "auto"])]
    if "kl_estimator" not in data.columns:
        data = data.assign(kl_estimator="unknown")
    pairs: list[tuple[str, float, float]] = []
    for (model, variant, _est), group in data.groupby(
        ["model", "level", data["kl_estimator"].fillna("unknown")]
    ):
        with_im = group[group["imatrix"].fillna(False).astype(bool)]["kl_mean"]
        without = group[~group["imatrix"].fillna(False).astype(bool)]["kl_mean"]
        if not with_im.empty and not without.empty:
            pairs.append((f"{model} {variant}", float(without.median()), float(with_im.median())))
    if not pairs:
        return _skip(name, "no quant level was measured both with and without an imatrix")

    fig, ax = plt.subplots()
    x = range(len(pairs))
    ax.bar(
        [i - 0.2 for i in x], [p[1] for p in pairs], width=0.4, color=PALETTE[0], label="no imatrix"
    )
    ax.bar(
        [i + 0.2 for i in x],
        [p[2] for p in pairs],
        width=0.4,
        color=PALETTE[1],
        label="with imatrix",
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels([p[0] for p in pairs], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("KL divergence vs FP16 (nats/token)")
    ax.set_title("Isolating the importance-matrix effect")
    ax.legend()
    caption(
        fig,
        f"N = {len(pairs)} paired comparisons at identical quant levels; the only variable "
        f"is imatrix presence. {hardware_note(frame)}.",
    )
    return FigureResult(name=name, paths=save(fig, out_dir, name, watermark), n=len(pairs))


FIGURES = [
    fig_headline_pareto,
    fig_quality_vs_bpw,
    fig_ppl_vs_kl,
    fig_vram_composition,
    fig_throughput_vs_batch,
    fig_ttft_vs_prompt,
    fig_itl_distribution,
    fig_context_cliff,
    fig_efficiency,
    fig_accuracy_retention,
    fig_imatrix_ablation,
]


def generate_all(
    frame: pd.DataFrame,
    out_dir: Path,
    only: list[str] | None = None,
    paired: pd.DataFrame | None = None,
) -> list[FigureResult]:
    """Regenerate every figure. Missing inputs skip a figure; they never fake one."""
    apply_theme()
    watermark = bool(frame.get("synthetic", pd.Series(dtype=bool)).fillna(False).any())
    results: list[FigureResult] = []
    for fn in FIGURES:
        figure_name = fn.__name__.removeprefix("fig_")
        if only and not any(token in figure_name for token in only):
            continue
        try:
            if fn is fig_accuracy_retention:
                results.append(fn(frame, out_dir, watermark, paired=paired))
            else:
                results.append(fn(frame, out_dir, watermark))
        except Exception as exc:
            results.append(FigureResult(name=figure_name, skipped=True, reason=f"error: {exc}"))
    return results


def results_table(results: list[FigureResult]) -> list[dict[str, Any]]:
    return [
        {"figure": r.name, "status": "skipped" if r.skipped else "ok", "n": r.n, "reason": r.reason}
        for r in results
    ]
