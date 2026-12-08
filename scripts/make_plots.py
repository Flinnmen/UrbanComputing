"""Presentation plots for the HiMSNet encoder / pooling ablation runs in scratch/.

Reads every run folder in scratch/ (read-only) and writes PNG figures plus a
summary table to plots/.

Run folder naming:
    [pool_]{baseline_himsnet|bilstm|gru}[_partial]_{N}
    baseline_himsnet -> LSTM, bilstm -> BiLSTM, gru -> GRU
    no "pool_" prefix -> last-step read-out, "pool_" -> mean pooling over time
    "_partial"       -> partial / noisy observations (SimBarcaRandomObservation)
    N                -> repeat 1..3

The name is cross-checked against what the run itself recorded:
    * encoder: the model architecture printed in experiment.log
    * data:    the dataset class in experiment.log (and config.yaml if present)
    * pooling: NOT recorded anywhere by the training code, so it is taken from
               the folder name and reported as unverified.

Per-epoch curves are read from figures/log_<metric>.json; if those are missing
the TensorBoard events file in the run folder is used instead.

Usage:
    venv\\Scripts\\python.exe scripts\\make_plots.py [--scratch scratch] [--out plots]
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# --------------------------------------------------------------------------- #
# Experimental design
# --------------------------------------------------------------------------- #
ENCODERS = ["LSTM", "GRU", "BiLSTM"]  # display order everywhere
POOLINGS = ["last", "mean"]
DATAS = ["clean", "partial"]
SEEDS = [1, 2, 3]
LEVELS = {"segment": "pred_speed", "regional": "pred_speed_regional"}

PREFIX_TO_ENCODER = {"baseline_himsnet": "LSTM", "bilstm": "BiLSTM", "gru": "GRU"}
ENCODER_TO_PREFIX = {v: k for k, v in PREFIX_TO_ENCODER.items()}
DATASET_TO_DATA = {"SimBarcaMSMT": "clean", "SimBarcaRandomObservation": "partial"}

RUN_RE = re.compile(r"^(?P<pool>pool_)?(?P<enc>baseline_himsnet|bilstm|gru)(?P<partial>_partial)?_(?P<seed>\d+)$")

CURVE_KEYS = ["pred_speed_mae_test", "pred_speed_regional_mae_test", "loss", "loss_regional"]

# --------------------------------------------------------------------------- #
# Style (one colour per encoder, used in every figure)
# --------------------------------------------------------------------------- #
ENC_COLOR = {"LSTM": "#257de0", "GRU": "#f47230", "BiLSTM": "#00b894"}
POOL_LABEL = {"last": "last-step", "mean": "mean pooling"}
POOL_LINESTYLE = {"last": "-", "mean": "--"}
POOL_MARKER = {"last": "o", "mean": "s"}
DATA_LABEL = {"clean": "Clean data", "partial": "Partial / noisy data"}
LEVEL_LABEL = {"segment": "Segment level", "regional": "Regional level"}

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

FIGSIZE = (16, 9)  # 16:9
DPI = 150  # -> 2400 x 1350 px

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 18,
        "axes.titlesize": 20,
        "axes.titleweight": "bold",
        "axes.labelsize": 18,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.fontsize": 16,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": INK,
        "hatch.linewidth": 1.5,
    }
)

WARNINGS: list[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"WARNING: {msg}")


def lighten(hex_color: str, amount: float) -> tuple[float, float, float]:
    """Mix a colour with white; amount=0 -> unchanged, 1 -> white."""
    rgb = np.array(matplotlib.colors.to_rgb(hex_color))
    return tuple(rgb + (1.0 - rgb) * amount)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    name: str
    path: Path
    encoder: str
    pooling: str
    data: str
    seed: int
    scores: dict | None = None
    curves: dict[str, np.ndarray] = field(default_factory=dict)  # key -> (epochs, values)
    checks: dict[str, str] = field(default_factory=dict)

    @property
    def config(self) -> tuple[str, str, str]:
        return (self.encoder, self.pooling, self.data)


def expected_name(encoder: str, pooling: str, data: str, seed: int) -> str:
    pool = "pool_" if pooling == "mean" else ""
    part = "_partial" if data == "partial" else ""
    return f"{pool}{ENCODER_TO_PREFIX[encoder]}{part}_{seed}"


def last_training_block(log_text: str) -> tuple[str, int]:
    """Return the text of the last training (not eval-only) session in experiment.log."""
    starts = [m.start() for m in re.finditer(r"Command Line Arguments: Namespace\(", log_text)]
    train_starts = [s for s in starts if "eval_only=False" in log_text[s : s + 400]]
    if not train_starts:
        return log_text, 0
    # eval-only sessions after the last training session belong to the same run, keep them
    return log_text[train_starts[-1] :], len(train_starts)


def verify_run(run: Run) -> None:
    """Compare the folder name with what experiment.log / config.yaml recorded."""
    log_path = run.path / "experiment.log"
    if not log_path.exists():
        warn(f"{run.name}: experiment.log missing, cannot verify encoder/data")
        run.checks = {"encoder": "?", "data": "?", "pooling": "unverified"}
        return
    text = log_path.read_text(encoding="utf-8", errors="replace")
    block, n_train = last_training_block(text)
    if n_train > 1:
        warn(f"{run.name}: experiment.log contains {n_train} training sessions; using the last one")

    # encoder, from the printed model architecture
    rnns = re.findall(r"_temporal\): (LSTM|GRU)\(([^)]*)\)", block)
    if not rnns:
        enc_log = "?"
        warn(f"{run.name}: no RNN found in the printed model, cannot verify encoder")
    else:
        kinds = {("BiLSTM" if (k == "LSTM" and "bidirectional=True" in a) else k) for k, a in rnns}
        enc_log = "/".join(sorted(kinds))
        if kinds != {run.encoder}:
            warn(f"{run.name}: folder says {run.encoder} but experiment.log shows {enc_log}")

    # data, from the dataset class in the logged config
    ds = re.findall(r"skytraffic\.data\.datasets\.(\w+)", block)
    ds_set = {d for d in ds if d in DATASET_TO_DATA}
    data_log = "/".join(sorted(DATASET_TO_DATA[d] for d in ds_set)) or "?"
    if not ds_set:
        warn(f"{run.name}: no dataset class found in experiment.log")
    elif ds_set != {next(k for k, v in DATASET_TO_DATA.items() if v == run.data)}:
        warn(f"{run.name}: folder says {run.data} data but experiment.log uses {sorted(ds_set)}")

    # config.yaml (only some runs have one)
    cfg_path = run.path / "config.yaml"
    if cfg_path.exists():
        cfg_text = cfg_path.read_text(encoding="utf-8", errors="replace")
        cfg_ds = set(re.findall(r"skytraffic\.data\.datasets\.(\w+)", cfg_text))
        if cfg_ds and {DATASET_TO_DATA.get(d, d) for d in cfg_ds} != {run.data}:
            warn(f"{run.name}: config.yaml dataset {sorted(cfg_ds)} does not match folder name ({run.data})")
        m = re.search(r"output_dir:\s*([^\s,}]+)", cfg_text)
        if m and Path(m.group(1)).name != run.name:
            warn(f"{run.name}: config.yaml output_dir is '{m.group(1)}'")
    m =re.search(r"train\.output_dir=([^'\]]+)", block)
    if m and Path(m.group(1)).name != run.name:
        warn(f"{run.name}: was trained with output_dir='{m.group(1)}' (folder renamed afterwards)")

    run.checks = {"encoder": enc_log, "data": data_log, "pooling": "unverified"}


def load_curve_json(run: Run, key: str) -> np.ndarray | None:
    p = run.path / "figures" / f"log_{key}.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
        return np.array([d["epoch"], d["value"]], dtype=float)
    except Exception as e:  # noqa: BLE001
        warn(f"{run.name}: could not read {p.name}: {e}")
        return None


def load_curves_tensorboard(run: Run, keys: list[str]) -> dict[str, np.ndarray]:
    files = sorted(run.path.glob("events.out.tfevents.*"))
    if not files:
        return {}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        warn(f"{run.name}: tensorboard not importable, cannot use the events-file fallback")
        return {}
    out = {}
    ea = EventAccumulator(str(files[-1]), size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))
    for k in keys:
        if k in tags:
            ev = ea.Scalars(k)
            out[k] = np.array([[e.step for e in ev], [e.value for e in ev]], dtype=float)
    return out


def load_run(run: Run) -> None:
    sp = run.path / "evaluation" / "final_evaluation_scores.json"
    if sp.exists():
        try:
            run.scores = json.loads(sp.read_text())
        except Exception as e:  # noqa: BLE001
            warn(f"{run.name}: could not read {sp}: {e}")
    else:
        warn(f"{run.name}: missing evaluation/final_evaluation_scores.json")

    missing = []
    for k in CURVE_KEYS:
        c = load_curve_json(run, k)
        if c is None:
            missing.append(k)
        else:
            run.curves[k] = c
    if missing:
        tb = load_curves_tensorboard(run, missing)
        run.curves.update(tb)
        still = [k for k in missing if k not in tb]
        if tb:
            warn(f"{run.name}: figures/log_*.json missing for {sorted(tb)}; read them from the TensorBoard events file")
        if still:
            warn(f"{run.name}: no per-epoch data for {still}")

    # sanity: final score should equal the last epoch's test value
    if run.scores and "pred_speed_mae_test" in run.curves:
        last = run.curves["pred_speed_mae_test"][1, -1]
        final = run.scores["average"]["pred_speed_mae"]
        if abs(last - final) > 1e-4 * max(1.0, abs(final)):
            warn(f"{run.name}: last-epoch test MAE {last:.4f} != final score {final:.4f}")


def discover(scratch: Path) -> list[Run]:
    runs = []
    if not scratch.is_dir():
        warn(f"scratch folder '{scratch}' not found")
        return runs
    for d in sorted(p for p in scratch.iterdir() if p.is_dir()):
        m = RUN_RE.match(d.name)
        if not m:
            warn(f"skipping '{d.name}': name does not match the run naming scheme")
            continue
        runs.append(
            Run(
                name=d.name,
                path=d,
                encoder=PREFIX_TO_ENCODER[m["enc"]],
                pooling="mean" if m["pool"] else "last",
                data="partial" if m["partial"] else "clean",
                seed=int(m["seed"]),
            )
        )
    found = {r.name for r in runs}
    for e in ENCODERS:
        for p in POOLINGS:
            for dt in DATAS:
                for s in SEEDS:
                    n = expected_name(e, p, dt, s)
                    if n not in found:
                        warn(f"expected run folder '{n}' is missing")
    return runs


# --------------------------------------------------------------------------- #
# Aggregation helpers
# --------------------------------------------------------------------------- #
def score_values(runs: list[Run], cfg: tuple, metric: str, kind: str = "average") -> np.ndarray:
    """Per-seed values for one configuration. kind='average' -> (n,), 'horizon' -> (n, H)."""
    vals = [np.asarray(r.scores[kind][metric], dtype=float) for r in runs if r.config == cfg and r.scores]
    vals = [v for v in vals if v is not None]
    if not vals:
        return np.empty((0,))
    return np.stack(vals)


def mean_std(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if x.shape[axis] == 0:
        return np.nan, np.nan
    m = x.mean(axis=axis)
    s = x.std(axis=axis, ddof=1) if x.shape[axis] > 1 else np.zeros_like(m)
    return m, s


def curves_for(runs: list[Run], cfg: tuple, key: str) -> tuple[np.ndarray, np.ndarray] | None:
    cs = [r.curves[key] for r in runs if r.config == cfg and key in r.curves]
    if not cs:
        return None
    n = min(c.shape[1] for c in cs)
    if any(c.shape[1] != n for c in cs):
        warn(f"{cfg}: runs have different numbers of epochs for {key}; truncating to {n}")
    epochs = cs[0][0, :n]
    vals = np.stack([c[1, :n] for c in cs])
    return epochs, vals


def seed_jitter(n: int, width: float) -> np.ndarray:
    return np.linspace(-width, width, n) if n > 1 else np.zeros(n)


# --------------------------------------------------------------------------- #
# Legends
# --------------------------------------------------------------------------- #
def encoder_handles(kind: str) -> list:
    if kind == "bar":
        return [Patch(facecolor=ENC_COLOR[e], edgecolor=ENC_COLOR[e], label=e) for e in ENCODERS]
    return [Line2D([], [], color=ENC_COLOR[e], lw=3, label=e) for e in ENCODERS]


def pooling_handles(kind: str) -> list:
    if kind == "bar":
        return [
            Patch(facecolor="#8a8a8a", edgecolor="#8a8a8a", label=POOL_LABEL["last"]),
            Patch(facecolor=lighten("#8a8a8a", 0.6), edgecolor="#8a8a8a", hatch="//", label=POOL_LABEL["mean"]),
        ]
    return [
        Line2D([], [], color=INK_2, lw=2.5, ls=POOL_LINESTYLE[p], marker=POOL_MARKER[p], ms=8, label=POOL_LABEL[p])
        for p in POOLINGS
    ]


def seed_handles(kind: str) -> list:
    h = [Line2D([], [], ls="none", marker="o", ms=7, mfc=INK, mec="white", label="individual seed")]
    if kind == "bar":
        h.append(Line2D([], [], color=INK, lw=2, marker="_", ms=14, label="mean ± std (n=3)"))
    else:
        h.append(Patch(facecolor="#bbbbbb", alpha=0.5, label="± std band"))
    return h


def add_figure_legend(fig, kind: str, y: float = 0.915) -> None:
    handles = encoder_handles(kind) + pooling_handles(kind) + seed_handles(kind)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, y),
               handlelength=2.4, columnspacing=1.6)


def finish(fig, out: Path, name: str) -> None:
    path = out / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


# --------------------------------------------------------------------------- #
# Figure 1: grouped bars of final test MAE
# --------------------------------------------------------------------------- #
BAR_W = 0.36
BAR_GAP = 0.02


def draw_bar(ax, x: float, vals: np.ndarray, enc: str, pool: str, fmt: str) -> None:
    if vals.size == 0:
        ax.text(x, 0, "n/a", ha="center", va="bottom", color=INK_2, fontsize=14)
        return
    m, s = mean_std(vals)
    color = ENC_COLOR[enc]
    if pool == "last":
        fc, hatch = color, None
    else:
        fc, hatch = lighten(color, 0.6), "//"
    ax.bar(x, m, width=BAR_W, color=fc, edgecolor=color, hatch=hatch, linewidth=1.5, zorder=2)
    ax.errorbar(x, m, yerr=s, color=INK, capsize=6, lw=2, capthick=2, zorder=3)
    ax.scatter(x + seed_jitter(vals.size, BAR_W * 0.25), vals, s=46, color=INK, edgecolor="white",
               linewidth=1, zorder=4)
    top = max(m + s, vals.max())
    value_label(ax, x, top, fmt.format(m), above=True)


def value_label(ax, x: float, y: float, text: str, above: bool) -> None:
    """Value label just clear of the highest (or lowest) mark, so it never hides a dot or error cap."""
    ax.annotate(text, (x, y), xytext=(0, 9 if above else -9), textcoords="offset points",
                ha="center", va="bottom" if above else "top", fontsize=14, color=INK, zorder=5)


def fig_final_bars(runs: list[Run], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.08, hspace=0.32, wspace=0.18)
    fig.suptitle("Final test MAE by encoder and pooling", fontsize=26, fontweight="bold", y=0.985)
    xs = np.arange(len(ENCODERS))
    for i, (level, prefix) in enumerate(LEVELS.items()):
        ymax = 0
        for j, data in enumerate(DATAS):
            ax = axes[i, j]
            for k, enc in enumerate(ENCODERS):
                for p_i, pool in enumerate(POOLINGS):
                    x = xs[k] + (p_i - 0.5) * (BAR_W + BAR_GAP)
                    vals = score_values(runs, (enc, pool, data), f"{prefix}_mae")
                    draw_bar(ax, x, vals, enc, pool, "{:.3f}")
                    if vals.size:
                        ymax = max(ymax, vals.max(), np.add(*mean_std(vals)))
            ax.set_title(f"{LEVEL_LABEL[level]} · {DATA_LABEL[data]}", loc="left")
            ax.set_xticks(xs, ENCODERS)
            ax.tick_params(axis="x", labelsize=18, colors=INK)
            ax.grid(axis="x", visible=False)
            if j == 0:
                ax.set_ylabel("Test MAE (m/s)")
        for j in range(2):
            axes[i, j].set_ylim(0, ymax * 1.18)
    add_figure_legend(fig, "bar", y=0.925)
    finish(fig, out, "fig1_final_mae_bars.png")


# --------------------------------------------------------------------------- #
# Figure 2: relative degradation clean -> partial/noisy
# --------------------------------------------------------------------------- #
def fig_degradation(runs: list[Run], out: Path) -> pd.DataFrame:
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.14, wspace=0.2)
    fig.suptitle("Degradation from clean to partial / noisy data", fontsize=26, fontweight="bold", y=0.985)
    fig.text(0.5, 0.905,
             "Bar: mean(partial) / mean(clean) − 1.  Error bar: propagated std of both means.  "
             "Dots: each partial seed vs the clean mean.",
             ha="center", fontsize=15, color=INK_2)
    xs = np.arange(len(ENCODERS))
    for i, (level, prefix) in enumerate(LEVELS.items()):
        ax = axes[i]
        lo, hi = 0.0, 0.0
        for k, enc in enumerate(ENCODERS):
            for p_i, pool in enumerate(POOLINGS):
                x = xs[k] + (p_i - 0.5) * (BAR_W + BAR_GAP)
                c = score_values(runs, (enc, pool, "clean"), f"{prefix}_mae")
                p = score_values(runs, (enc, pool, "partial"), f"{prefix}_mae")
                if c.size == 0 or p.size == 0:
                    warn(f"degradation {enc}/{pool}/{level}: missing clean or partial runs")
                    ax.text(x, 0, "n/a", ha="center", va="bottom", color=INK_2, fontsize=14)
                    continue
                mc, sc = mean_std(c)
                mp, sp = mean_std(p)
                rel = mp / mc - 1
                rel_sd = (mp / mc) * np.sqrt((sp / mp) ** 2 + (sc / mc) ** 2)
                dots = (p / mc - 1) * 100
                color = ENC_COLOR[enc]
                fc, hatch = (color, None) if pool == "last" else (lighten(color, 0.6), "//")
                ax.bar(x, rel * 100, width=BAR_W, color=fc, edgecolor=color, hatch=hatch, linewidth=1.5, zorder=2)
                ax.errorbar(x, rel * 100, yerr=rel_sd * 100, color=INK, capsize=6, lw=2, capthick=2, zorder=3)
                ax.scatter(x + seed_jitter(dots.size, BAR_W * 0.25), dots, s=46, color=INK, edgecolor="white",
                           linewidth=1, zorder=4)
                top = max(rel * 100 + rel_sd * 100, dots.max())
                value_label(ax, x, top if rel >= 0 else min(rel * 100 - rel_sd * 100, dots.min()),
                            f"{rel * 100:+.1f}%", above=rel >= 0)
                lo = min(lo, rel * 100 - rel_sd * 100, dots.min())
                hi = max(hi, top)
                rows.append({"level": level, "encoder": enc, "pooling": pool,
                             "clean_mae_mean": mc, "partial_mae_mean": mp,
                             "rel_degradation_pct": rel * 100, "rel_degradation_pct_sd": rel_sd * 100})
        ax.axhline(0, color=AXIS, lw=1.5, zorder=1)
        span = hi - lo
        ax.set_ylim(lo - 0.08 * span if lo < 0 else 0, hi + 0.14 * span)
        ax.set_title(LEVEL_LABEL[level], loc="left")
        ax.set_xticks(xs, ENCODERS)
        ax.tick_params(axis="x", labelsize=18, colors=INK)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%"))
        if i == 0:
            ax.set_ylabel("Increase in test MAE")
    handles = encoder_handles("bar") + pooling_handles("bar") + seed_handles("bar")[:1]
    handles.append(Line2D([], [], color=INK, lw=2, marker="_", ms=14, label="± propagated std"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.875),
               handlelength=2.4, columnspacing=1.6)
    finish(fig, out, "fig2_degradation_clean_to_partial.png")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Line plots (figures 3 and 4)
# --------------------------------------------------------------------------- #
CFG_ORDER = [(e, p) for e in ENCODERS for p in POOLINGS]


def draw_lines(ax, x: np.ndarray, vals: np.ndarray, enc: str, pool: str, idx: int) -> None:
    color = ENC_COLOR[enc]
    m, s = mean_std(vals)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.12, lw=0, zorder=1)
    # seeds: small dots, nudged per configuration so they do not sit on top of each other
    dx = (idx - (len(CFG_ORDER) - 1) / 2) * 0.05
    for v in vals:
        ax.scatter(x + dx, v, s=14, color=color, alpha=0.55, lw=0, zorder=2)
    ax.plot(x, m, color=color, lw=2.5, ls=POOL_LINESTYLE[pool], marker=POOL_MARKER[pool], ms=8,
            mfc=color if pool == "last" else "white", mec=color, mew=2, zorder=3)


def fig_horizon(runs: list[Run], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.09, hspace=0.3, wspace=0.15)
    fig.suptitle("Test MAE vs forecast horizon", fontsize=26, fontweight="bold", y=0.985)
    for i, (level, prefix) in enumerate(LEVELS.items()):
        lo, hi = np.inf, -np.inf
        for j, data in enumerate(DATAS):
            ax = axes[i, j]
            for idx, (enc, pool) in enumerate(CFG_ORDER):
                vals = score_values(runs, (enc, pool, data), f"{prefix}_mae", kind="horizon")
                if vals.size == 0:
                    continue
                x = np.arange(1, vals.shape[1] + 1)
                draw_lines(ax, x, vals, enc, pool, idx)
                lo, hi = min(lo, vals.min()), max(hi, vals.max())
            ax.set_title(f"{LEVEL_LABEL[level]} · {DATA_LABEL[data]}", loc="left")
            ax.set_xticks(range(1, 11))
            if j == 0:
                ax.set_ylabel("Test MAE (m/s)")
            if i == 1:
                ax.set_xlabel("Forecast horizon step (1 step = 3 min)")
        if np.isfinite(lo):
            pad = 0.05 * (hi - lo)
            for j in range(2):
                axes[i, j].set_ylim(lo - pad, hi + pad)
    add_figure_legend(fig, "line", y=0.925)
    finish(fig, out, "fig3_mae_vs_horizon.png")


def fig_training(runs: list[Run], out: Path, level: str) -> None:
    test_key = f"{LEVELS[level]}_mae_test"
    loss_key = "loss" if level == "segment" else "loss_regional"
    rows = [(test_key, "Test MAE (m/s)"), (loss_key, "Train loss")]
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.09, hspace=0.3, wspace=0.15)
    fig.suptitle(f"Training curves · {LEVEL_LABEL[level].lower()}", fontsize=26, fontweight="bold", y=0.985)
    for i, (key, ylabel) in enumerate(rows):
        lo, hi = np.inf, -np.inf
        for j, data in enumerate(DATAS):
            ax = axes[i, j]
            for idx, (enc, pool) in enumerate(CFG_ORDER):
                c = curves_for(runs, (enc, pool, data), key)
                if c is None:
                    warn(f"no '{key}' curves for {enc}/{pool}/{data}")
                    continue
                epochs, vals = c
                draw_lines(ax, epochs, vals, enc, pool, idx)
                lo, hi = min(lo, vals.min()), max(hi, vals.max())
            title = "Test MAE" if i == 0 else f"Train loss ({loss_key})"
            ax.set_title(f"{title} · {DATA_LABEL[data]}", loc="left")
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("Epoch")
        if np.isfinite(lo):
            pad = 0.05 * (hi - lo)
            for j in range(2):
                axes[i, j].set_ylim(lo - pad, hi + pad)
    n_ep = max((int(r.curves[test_key][0].max()) for r in runs if test_key in r.curves), default=20)
    for ax in axes.flat:
        ax.set_xlim(0.5, n_ep + 0.5)
        ax.set_xticks([1] + list(range(5, n_ep + 1, 5)))
    add_figure_legend(fig, "line", y=0.925)
    finish(fig, out, f"fig4{'a' if level == 'segment' else 'b'}_training_curves_{level}.png")


# --------------------------------------------------------------------------- #
# Summary table
# --------------------------------------------------------------------------- #
def summary_table(runs: list[Run]) -> pd.DataFrame:
    rows = []
    for data in DATAS:
        for enc in ENCODERS:
            for pool in POOLINGS:
                cfg = (enc, pool, data)
                seeds = sorted(r.seed for r in runs if r.config == cfg and r.scores)
                row = {"encoder": enc, "pooling": pool, "data": data, "n_seeds": len(seeds),
                       "seeds": " ".join(map(str, seeds))}
                for level, prefix in LEVELS.items():
                    for metric, scale in (("mae", 1), ("mape", 100), ("rmse", 1)):
                        vals = score_values(runs, cfg, f"{prefix}_{metric}") * scale
                        m, s = mean_std(vals)
                        name = f"{level}_{metric}{'_pct' if metric == 'mape' else ''}"
                        row[f"{name}_mean"] = m
                        row[f"{name}_std"] = s
                rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", type=Path, default=root / "scratch")
    ap.add_argument("--out", type=Path, default=root / "plots")
    args = ap.parse_args()

    runs = discover(args.scratch)
    for r in runs:
        verify_run(r)
        load_run(r)

    print("\nRun verification (folder name vs experiment.log):")
    print(f"  {'run':34s} {'encoder':8s} {'log':8s} {'pool':5s} {'data':8s} {'log':8s}")
    for r in runs:
        ok = "" if (r.checks.get("encoder") == r.encoder and r.checks.get("data") == r.data) else "  <-- MISMATCH"
        print(f"  {r.name:34s} {r.encoder:8s} {r.checks.get('encoder', '?'):8s} {r.pooling:5s} "
              f"{r.data:8s} {r.checks.get('data', '?'):8s}{ok}")
    print("  pooling: not stored in config.yaml / experiment.log -> taken from folder name (unverified)\n")

    if not any(r.scores for r in runs):
        warn("no final_evaluation_scores.json found anywhere, nothing to plot")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    plot_steps = [
        ("figure 1", lambda: fig_final_bars(runs, args.out)),
        ("figure 2", lambda: fig_degradation(runs, args.out)),
        ("figure 3", lambda: fig_horizon(runs, args.out)),
        ("figure 4a", lambda: fig_training(runs, args.out, "segment")),
        ("figure 4b", lambda: fig_training(runs, args.out, "regional")),
    ]
    for label, fn in plot_steps:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - one broken figure should not stop the rest
            warn(f"{label} failed: {type(e).__name__}: {e}")

    df = summary_table(runs)
    csv_path = args.out / "summary.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"wrote {csv_path}")

    print(f"\nDone: {len(runs)} runs, {len(WARNINGS)} warning(s).")


if __name__ == "__main__":
    main()
