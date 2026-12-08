"""Paired comparisons against the LSTM last-step baseline (figures 5-7).

Reuses the loading, verification and styling of make_plots.py. Reads scratch/
read-only and writes to plots/:
    fig5_delta_vs_baseline.png      config_k - baseline_k, per level and data condition
    fig6_pooling_effect_paired.png  MAE(mean pooling)_k - MAE(last-step)_k per encoder
    fig7_absolute_partial.png       zoomed dot plot of absolute partial-data MAE
    paired_differences.csv          all paired deltas

Pairing is by run number N (folder suffix _1/_2/_3). Note: the training code sets
no training seed, and every partial run uses the same corruption
(mask_seed=42, noise_seed=114514), so run N of one configuration shares nothing
with run N of another beyond what all runs share. The mean of the paired deltas
equals the difference of the means either way; the std and the sign count
depend on which runs are paired.

Usage:
    venv\\Scripts\\python.exe scripts\\make_plots_delta.py [--scratch scratch] [--out plots]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_plots as mp  # noqa: E402  (also applies the shared matplotlib style)
from make_plots import (  # noqa: E402
    AXIS, BAR_GAP, BAR_W, DATA_LABEL, DATAS, DPI, ENC_COLOR, ENCODERS, FIGSIZE, INK, INK_2, LEVEL_LABEL, LEVELS,
    POOL_LABEL, POOL_MARKER, POOLINGS, encoder_handles, lighten, pooling_handles, seed_jitter, value_label, warn,
)

plt = mp.plt
Line2D = mp.Line2D
Patch = mp.Patch

BASELINE = ("LSTM", "last")


# --------------------------------------------------------------------------- #
# Verification of the folder-name mapping
# --------------------------------------------------------------------------- #
def verify_pooling_and_data_seeds(runs: list[mp.Run]) -> None:
    """Check pooling against config.yaml where one exists, and report the data seeds of partial runs."""
    print("\nPooling check (folder prefix vs config.yaml):")
    n_cfg = 0
    for r in runs:
        cfg = r.path / "config.yaml"
        if not cfg.exists():
            continue
        n_cfg += 1
        text = cfg.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"pooling:\s*['\"]?(\w+)", text)
        if m is None:
            print(f"  {r.name:34s} config.yaml has no 'pooling' field -> cannot verify (folder says {r.pooling})")
        elif m.group(1) != r.pooling:
            warn(f"{r.name}: folder says pooling={r.pooling} but config.yaml says pooling={m.group(1)}")
        else:
            print(f"  {r.name:34s} pooling={m.group(1)} matches")
    print(f"  {n_cfg} of {len(runs)} runs have a config.yaml; for the rest pooling is taken from the folder name.")

    print("\nData-corruption seeds of partial runs (from experiment.log):")
    combos = {}
    for r in runs:
        if r.data != "partial":
            continue
        log = r.path / "experiment.log"
        if not log.exists():
            continue
        block, _ = mp.last_training_block(log.read_text(encoding="utf-8", errors="replace"))
        ms = sorted(set(re.findall(r"mask_seed: (\d+)", block)))
        ns = sorted(set(re.findall(r"noise_seed: (\d+)", block)))
        combos.setdefault((tuple(ms), tuple(ns)), []).append(r.name)
    for (ms, ns), names in combos.items():
        print(f"  mask_seed={','.join(ms) or '?'} noise_seed={','.join(ns) or '?'}: {len(names)} runs")
    if len(combos) == 1:
        print("  -> all partial runs see the same corrupted data; run N is a repeat, not a data seed.")


# --------------------------------------------------------------------------- #
# Paired differences
# --------------------------------------------------------------------------- #
def per_seed(runs: list[mp.Run], cfg: tuple, metric: str) -> dict[int, float]:
    return {r.seed: float(r.scores["average"][metric]) for r in runs if r.config == cfg and r.scores}


def paired(runs, cfg_a: tuple, cfg_b: tuple, metric: str, label: str) -> dict | None:
    """Deltas a_k - b_k over run numbers present in both configurations."""
    a, b = per_seed(runs, cfg_a, metric), per_seed(runs, cfg_b, metric)
    for k in sorted(set(a) ^ set(b)):
        side = "/".join(cfg_a) if k not in a else "/".join(cfg_b)
        warn(f"{label} [{metric}]: run {k} missing for {side}; skipping that pair")
    seeds = sorted(set(a) & set(b))
    if not seeds:
        warn(f"{label} [{metric}]: no complete pairs")
        return None
    d = np.array([a[k] - b[k] for k in seeds])
    mean = d.mean()
    std = d.std(ddof=1) if d.size > 1 else 0.0
    ref = np.mean([b[k] for k in seeds])
    same = int(np.sum(np.sign(d) == np.sign(mean))) if mean != 0 else 0
    return {"seeds": seeds, "deltas": d, "mean": mean, "std": std, "ref_mean": ref,
            "pct": 100 * mean / ref, "n_same_sign": same}


def cfg_name(cfg: tuple) -> str:
    return f"{cfg[0]} {POOL_LABEL[cfg[1]]}"


def collect(runs) -> tuple[dict, dict, pd.DataFrame]:
    vs_base, pool_eff, rows = {}, {}, []

    def add_row(comparison, level, data, res):
        row = {"comparison": comparison, "level": level, "data": data,
               "mean_delta": res["mean"], "std_delta": res["std"],
               "pct_change_vs_reference": res["pct"], "reference_mean": res["ref_mean"]}
        for k in (1, 2, 3):
            row[f"delta_run{k}"] = res["deltas"][res["seeds"].index(k)] if k in res["seeds"] else np.nan
        row["n_pairs"] = len(res["seeds"])
        row["n_same_sign"] = res["n_same_sign"]
        row["same_sign"] = f"{res['n_same_sign']}/{len(res['seeds'])}"
        rows.append(row)

    for level, prefix in LEVELS.items():
        metric = f"{prefix}_mae"
        for data in DATAS:
            for enc in ENCODERS:
                for pool in POOLINGS:
                    if (enc, pool) == BASELINE:
                        continue
                    a, b = (enc, pool, data), (*BASELINE, data)
                    label = f"{cfg_name(a[:2])} - {cfg_name(BASELINE)}"
                    res = paired(runs, a, b, metric, f"{label} ({data})")
                    if res:
                        vs_base[(level, data, enc, pool)] = res
                        add_row(label, level, data, res)
            for enc in ENCODERS:
                a, b = (enc, "mean", data), (enc, "last", data)
                label = f"{enc}: mean pooling - last-step"
                res = paired(runs, a, b, metric, f"{label} ({data})")
                if res:
                    pool_eff[(level, data, enc)] = res
                    add_row(label, level, data, res)
    return vs_base, pool_eff, pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def delta_bar(ax, x: float, res: dict, color: str, hatched: bool, label: str) -> tuple[float, float]:
    fc, hatch = (lighten(color, 0.6), "//") if hatched else (color, None)
    m, s, d = res["mean"], res["std"], res["deltas"]
    ax.bar(x, m, width=BAR_W, color=fc, edgecolor=color, hatch=hatch, linewidth=1.5, zorder=2)
    ax.errorbar(x, m, yerr=s, color=INK, capsize=6, lw=2, capthick=2, zorder=3)
    ax.scatter(x + seed_jitter(d.size, BAR_W * 0.25), d, s=46, color=INK, edgecolor="white", linewidth=1, zorder=4)
    hi, lo = max(m + s, d.max(), 0), min(m - s, d.min(), 0)
    value_label(ax, x, hi if m >= 0 else lo, label, above=m >= 0)
    return lo, hi


def style_delta_axis(ax, lo: float, hi: float, xs, xlabels) -> None:
    ax.axhline(0, color=INK_2, lw=1.5, zorder=1)
    span = max(hi - lo, 1e-9)
    # room for the two-line value labels above positive and below negative bars
    ax.set_ylim(lo - (0.42 if lo < 0 else 0.08) * span, hi + (0.42 if hi > 0 else 0.08) * span)
    ax.set_xticks(xs, xlabels)
    ax.tick_params(axis="x", labelsize=18, colors=INK)
    ax.grid(axis="x", visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)
    print(f"wrote {out / name}")


def pairing_note(fig, y: float) -> None:
    fig.text(0.5, y, "Bar: mean of 3 paired differences (run N vs run N).  Error bar: std of the differences.  "
             "Dots: individual pairs.", ha="center", fontsize=15, color=INK_2)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig5(vs_base: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.06, hspace=0.42, wspace=0.18)
    fig.suptitle("Change in test MAE vs LSTM last-step baseline (negative = better)",
                 fontsize=26, fontweight="bold", y=0.985)
    pairing_note(fig, 0.915)
    xs = np.arange(len(ENCODERS))
    for i, level in enumerate(LEVELS):
        for j, data in enumerate(DATAS):
            ax = axes[i, j]
            lo, hi = 0.0, 0.0
            for k, enc in enumerate(ENCODERS):
                for p_i, pool in enumerate(POOLINGS):
                    x = xs[k] + (p_i - 0.5) * (BAR_W + BAR_GAP)
                    if (enc, pool) == BASELINE:
                        ax.plot([x - BAR_W / 2, x + BAR_W / 2], [0, 0], color=ENC_COLOR[enc], lw=5,
                                solid_capstyle="butt", zorder=3)
                        ax.annotate("baseline", (x, 0), xytext=(0, 9), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=14, color=INK_2)
                        continue
                    res = vs_base.get((level, data, enc, pool))
                    if res is None:
                        ax.annotate("n/a", (x, 0), xytext=(0, 9), textcoords="offset points",
                                    ha="center", fontsize=14, color=INK_2)
                        continue
                    lab = f"{res['mean']:+.3f}\n({res['pct']:+.1f}%)"
                    a, b = delta_bar(ax, x, res, ENC_COLOR[enc], pool == "mean", lab)
                    lo, hi = min(lo, a), max(hi, b)
            style_delta_axis(ax, lo, hi, xs, ENCODERS)
            ax.set_title(f"{LEVEL_LABEL[level]} · {DATA_LABEL[data]}", loc="left", pad=14)
            if j == 0:
                ax.set_ylabel("Δ test MAE (m/s)")
    handles = encoder_handles("bar") + pooling_handles("bar") + [
        Line2D([], [], ls="none", marker="o", ms=7, mfc=INK, mec="white", label="per-run difference"),
        Line2D([], [], color=INK, lw=2, marker="_", ms=14, label="mean ± std"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.885),
               handlelength=2.4, columnspacing=1.4)
    save(fig, out, "fig5_delta_vs_baseline.png")


def fig6(pool_eff: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.06, hspace=0.42, wspace=0.18)
    fig.suptitle("Effect of mean pooling: MAE(mean) − MAE(last-step) (negative = mean pooling helps)",
                 fontsize=24, fontweight="bold", y=0.985)
    pairing_note(fig, 0.915)
    xs = np.arange(len(ENCODERS))
    for i, level in enumerate(LEVELS):
        for j, data in enumerate(DATAS):
            ax = axes[i, j]
            lo, hi = 0.0, 0.0
            for k, enc in enumerate(ENCODERS):
                res = pool_eff.get((level, data, enc))
                if res is None:
                    ax.annotate("n/a", (xs[k], 0), xytext=(0, 9), textcoords="offset points",
                                ha="center", fontsize=14, color=INK_2)
                    continue
                lab = f"{res['mean']:+.3f}\n({res['pct']:+.1f}%)"
                a, b = delta_bar(ax, xs[k], res, ENC_COLOR[enc], True, lab)
                lo, hi = min(lo, a), max(hi, b)
            style_delta_axis(ax, lo, hi, xs, ENCODERS)
            ax.set_xlim(-0.6, len(ENCODERS) - 0.4)
            ax.set_title(f"{LEVEL_LABEL[level]} · {DATA_LABEL[data]}", loc="left", pad=14)
            if j == 0:
                ax.set_ylabel("Δ test MAE (m/s)")
    handles = encoder_handles("bar") + [
        Line2D([], [], ls="none", marker="o", ms=7, mfc=INK, mec="white", label="per-run difference"),
        Line2D([], [], color=INK, lw=2, marker="_", ms=14, label="mean ± std"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.885),
               handlelength=2.4, columnspacing=1.6)
    save(fig, out, "fig6_pooling_effect_paired.png")


def fig7(runs: list[mp.Run], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.12, wspace=0.2)
    fig.suptitle("Absolute test MAE on partial / noisy data (zoomed)", fontsize=26, fontweight="bold", y=0.985)
    fig.text(0.5, 0.905, "Y-axes do not start at zero — read the values, not the heights.  "
             "Large marker: mean ± std over 3 runs.  Small dots: individual runs.",
             ha="center", fontsize=15, color=INK_2)
    configs = [(e, p) for e in ENCODERS for p in POOLINGS]
    xs = np.array([k + (0.0 if p == "last" else 0.42) for k, e in enumerate(ENCODERS) for p in POOLINGS])
    for i, (level, prefix) in enumerate(LEVELS.items()):
        ax = axes[i]
        allv = []
        base_vals = mp.score_values(runs, (*BASELINE, "partial"), f"{prefix}_mae")
        if base_vals.size:
            ax.axhline(base_vals.mean(), color=ENC_COLOR["LSTM"], lw=1.5, ls=":", zorder=1)
        for x, (enc, pool) in zip(xs, configs):
            vals = mp.score_values(runs, (enc, pool, "partial"), f"{prefix}_mae")
            if vals.size == 0:
                warn(f"fig7: no partial runs for {enc}/{pool}")
                continue
            allv.extend(vals.tolist())
            m, s = mp.mean_std(vals)
            color = ENC_COLOR[enc]
            ax.scatter(x - 0.13 + seed_jitter(vals.size, 0.03), vals, s=40, color=color, alpha=0.75,
                       edgecolor="white", linewidth=0.8, zorder=3)
            ax.errorbar(x, m, yerr=s, color=color, capsize=6, lw=2.5, capthick=2.5, zorder=4)
            ax.plot(x, m, marker=POOL_MARKER[pool], ms=14, mec=color, mew=2.5,
                    mfc=color if pool == "last" else "white", ls="none", zorder=5)
            ax.annotate(f"{m:.3f}", (x + 0.07, m), xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=14, color=INK, zorder=6,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
        if allv:
            lo, hi = min(allv), max(allv)
            pad = 0.15 * (hi - lo)
            y0, y1 = lo - pad, hi + pad
            ax.set_ylim(y0, y1)
            ax.set_title(f"{LEVEL_LABEL[level]}  ·  y-axis {y0:.3f}–{y1:.3f} m/s (not from 0)", loc="left",
                         fontsize=19)
        ax.set_xticks(np.arange(len(ENCODERS)) + 0.21, ENCODERS)
        ax.set_xlim(-0.45, len(ENCODERS) - 0.15)
        ax.tick_params(axis="x", labelsize=18, colors=INK, length=0)
        ax.grid(axis="x", visible=False)
        if i == 0:
            ax.set_ylabel("Test MAE (m/s)")
    handles = encoder_handles("line") + [
        Line2D([], [], ls="none", marker=POOL_MARKER["last"], ms=12, mfc=INK_2, mec=INK_2, label=POOL_LABEL["last"]),
        Line2D([], [], ls="none", marker=POOL_MARKER["mean"], ms=12, mfc="white", mec=INK_2, mew=2,
               label=POOL_LABEL["mean"]),
        Line2D([], [], color=ENC_COLOR["LSTM"], lw=1.5, ls=":", label="baseline mean"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.875),
               handlelength=2.4, columnspacing=1.6)
    save(fig, out, "fig7_absolute_partial.png")


# --------------------------------------------------------------------------- #
def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", type=Path, default=root / "scratch")
    ap.add_argument("--out", type=Path, default=root / "plots")
    args = ap.parse_args()

    runs = mp.discover(args.scratch)
    for r in runs:
        mp.verify_run(r)
        mp.load_run(r)
    verify_pooling_and_data_seeds(runs)

    if not any(r.scores for r in runs):
        warn("no final_evaluation_scores.json found, nothing to plot")
        return
    args.out.mkdir(parents=True, exist_ok=True)

    vs_base, pool_eff, df = collect(runs)

    for label, fn in [("figure 5", lambda: fig5(vs_base, args.out)),
                      ("figure 6", lambda: fig6(pool_eff, args.out)),
                      ("figure 7", lambda: fig7(runs, args.out))]:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            warn(f"{label} failed: {type(e).__name__}: {e}")

    csv = args.out / "paired_differences.csv"
    df.to_csv(csv, index=False, float_format="%.5f")
    print(f"wrote {csv}\n")

    show = df[["comparison", "level", "data", "mean_delta", "std_delta", "pct_change_vs_reference",
               "delta_run1", "delta_run2", "delta_run3", "same_sign"]].rename(
        columns={"pct_change_vs_reference": "pct", "delta_run1": "run1", "delta_run2": "run2", "delta_run3": "run3"})
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:+.4f}".format):
        print(show.to_string(index=False, formatters={"std_delta": "{:.4f}".format, "pct": "{:+.2f}%".format}))
    print(f"\nDone. {len(mp.WARNINGS)} warning(s).")


if __name__ == "__main__":
    main()
