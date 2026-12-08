"""Results table for the encoder / pooling ablation runs in scratch/.

Per run (scratch/ is read-only):
    * segment / regional MAE, MAPE (%), RMSE  - evaluation/final_evaluation_scores.json ("average")
    * training time                            - sum of figures/log_epoch_train_time.json (hours) and
                                                 mean seconds per epoch (TensorBoard events file as fallback)
    * parameter count                          - number of elements of every tensor in
                                                 model_final.pth["model"]["model_params"], loaded on CPU.
                                                 The model is NOT instantiated: it contains LazyLinear
                                                 layers that only get their shapes on the first forward pass.

Writes to plots/:
    results_per_run.csv   one row per run
    results_table.csv     one row per configuration (encoder x pooling x data), mean and std over seeds
    results_table.md      the same, formatted, clean and partial tables
    results_table.png     slide-ready rendering; baseline (LSTM, last-step) in bold, best mean per
                          metric column shaded

Usage:
    venv\\Scripts\\python.exe scripts\\make_results_table.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_plots as mp  # noqa: E402  (also applies the shared matplotlib style)
from make_plots import DATA_LABEL, DATAS, ENCODERS, INK, INK_2, LEVELS, POOL_LABEL, POOLINGS, warn  # noqa: E402

plt = mp.plt

BASELINE = ("LSTM", "last")
METRICS = [("mae", "MAE", 1.0, "{:.3f}"), ("mape", "MAPE", 100.0, "{:.1f}%"), ("rmse", "RMSE", 1.0, "{:.3f}")]
LEVEL_SHORT = {"segment": "Seg", "regional": "Reg"}
BEST_FILL = "#cce3fd"  # light step of the blue ramp; marks the best (lowest) mean per metric column
HEADER_FILL = "#f3f3f3"


# --------------------------------------------------------------------------- #
# Per-run collection
# --------------------------------------------------------------------------- #
def check_config_yaml(run: mp.Run) -> None:
    """Warn if a config.yaml states an encoder/pooling that disagrees with the folder name."""
    cfg = run.path / "config.yaml"
    if not cfg.exists():
        return
    text = cfg.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"rnn_type:\s*['\"]?(\w+)", text)
    if m:
        enc = {"lstm": "LSTM", "gru": "GRU", "bilstm": "BiLSTM"}.get(m.group(1).lower(), m.group(1))
        if enc != run.encoder:
            warn(f"{run.name}: folder says {run.encoder} but config.yaml rnn_type={m.group(1)}")
    m = re.search(r"pooling:\s*['\"]?(\w+)", text)
    if m and m.group(1).lower() != run.pooling:
        warn(f"{run.name}: folder says pooling={run.pooling} but config.yaml pooling={m.group(1)}")


def train_times(run: mp.Run) -> np.ndarray | None:
    c = mp.load_curve_json(run, "epoch_train_time")
    if c is None:
        tb = mp.load_curves_tensorboard(run, ["epoch_train_time"])
        c = tb.get("epoch_train_time")
        if c is not None:
            warn(f"{run.name}: log_epoch_train_time.json missing; read epoch times from the TensorBoard events file")
    if c is None:
        warn(f"{run.name}: no per-epoch training times found")
        return None
    return c[1]


def param_count(run: mp.Run) -> tuple[int | None, int | None]:
    """(total elements in model_params, elements in normalisation buffers such as running stats)."""
    path = run.path / "model_final.pth"
    if not path.exists():
        warn(f"{run.name}: model_final.pth missing, no parameter count")
        return None, None
    try:
        import torch
    except ImportError:
        warn("torch is not installed, parameter counts skipped")
        return None, None
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        params = ckpt["model"]["model_params"]
    except Exception as e:  # noqa: BLE001
        warn(f"{run.name}: could not read model_params from model_final.pth: {type(e).__name__}: {e}")
        return None, None
    total = sum(t.numel() for t in params.values() if torch.is_tensor(t))
    buffers = sum(t.numel() for k, t in params.items()
                  if torch.is_tensor(t) and re.search(r"running_(mean|var)|num_batches_tracked", k))
    return int(total), int(buffers)


def collect_runs(scratch: Path) -> pd.DataFrame:
    runs = mp.discover(scratch)
    rows = []
    for r in runs:
        mp.verify_run(r)
        check_config_yaml(r)
        sp = r.path / "evaluation" / "final_evaluation_scores.json"
        if sp.exists():
            try:
                r.scores = json.loads(sp.read_text())
            except Exception as e:  # noqa: BLE001
                warn(f"{r.name}: could not read {sp.name}: {e}")
        else:
            warn(f"{r.name}: missing evaluation/final_evaluation_scores.json")

        row = {"run": r.name, "encoder": r.encoder, "pooling": r.pooling, "data": r.data, "seed": r.seed}
        for level, prefix in LEVELS.items():
            for key, _, scale, _ in METRICS:
                val = np.nan
                if r.scores:
                    v = r.scores.get("average", {}).get(f"{prefix}_{key}")
                    if v is None:
                        warn(f"{r.name}: '{prefix}_{key}' missing from final_evaluation_scores.json")
                    else:
                        val = float(v) * scale
                row[f"{level}_{key}{'_pct' if key == 'mape' else ''}"] = val
        t = train_times(r)
        row["epochs"] = len(t) if t is not None else np.nan
        row["train_hours"] = t.sum() / 3600 if t is not None else np.nan
        row["sec_per_epoch"] = t.mean() if t is not None else np.nan
        if t is not None and len(t) != 20:
            warn(f"{r.name}: {len(t)} training epochs logged (expected 20)")
        row["params"], row["param_buffers"] = param_count(r)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Parameter-count checks
# --------------------------------------------------------------------------- #
def report_params(df: pd.DataFrame) -> None:
    print("\nParameter counts (elements in model_params of model_final.pth):")
    ok = df.dropna(subset=["params"])
    for (enc, pool, data), g in ok.groupby(["encoder", "pooling", "data"], sort=False):
        vals = sorted(set(g["params"].astype(int)))
        if len(vals) > 1:
            warn(f"{enc}/{pool}/{data}: seeds have different parameter counts "
                 + ", ".join(f"{n}={int(p):,}" for n, p in zip(g["run"], g["params"])))
    for enc in ENCODERS:
        g = ok[ok.encoder == enc]
        if g.empty:
            continue
        vals = sorted(set(g["params"].astype(int)))
        buf = sorted(set(g["param_buffers"].astype(int)))
        same = "identical for all its runs" if len(vals) == 1 else "DIFFERS between runs: " + ", ".join(f"{v:,}" for v in vals)
        note = f" (of which {buf[0]:,} in normalisation buffers)" if len(buf) == 1 and buf[0] else ""
        print(f"  {enc:7s} {vals[0]:>10,}{note} - {same}")
    seeds_ok = all(len(set(g["params"])) == 1 for _, g in ok.groupby(["encoder", "pooling", "data"]))
    print(f"  seeds of the same configuration identical: {'yes' if seeds_ok else 'NO (see warnings)'}")


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
METRIC_COLS = [f"{lvl}_{k}{'_pct' if k == 'mape' else ''}" for lvl in LEVELS for k, *_ in METRICS]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for data in DATAS:
        for enc in ENCODERS:
            for pool in POOLINGS:
                g = df[(df.encoder == enc) & (df.pooling == pool) & (df.data == data)]
                row = {"data": data, "encoder": enc, "pooling": pool, "n_seeds": int(g[METRIC_COLS[0]].notna().sum()),
                       "seeds": " ".join(str(s) for s in sorted(g.seed))}
                if g.empty:
                    warn(f"no runs for {enc}/{pool}/{data}")
                for c in METRIC_COLS + ["sec_per_epoch", "train_hours"]:
                    v = g[c].dropna()
                    row[f"{c}_mean"] = v.mean() if len(v) else np.nan
                    row[f"{c}_std"] = v.std(ddof=1) if len(v) > 1 else np.nan
                row["train_hours_total"] = g["train_hours"].sum(min_count=1)
                p = g["params"].dropna()
                row["params"] = int(p.iloc[0]) if len(p) and p.nunique() == 1 else (np.nan if p.empty else -1)
                rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def fmt_pm(mean: float, std: float, fmt: str) -> str:
    if not np.isfinite(mean):
        return "n/a"
    m = fmt.format(mean)
    if not np.isfinite(std):
        return m
    s = fmt.format(std).rstrip("%")
    return f"{m.rstrip('%')} ± {s}{'%' if m.endswith('%') else ''}"


def display_table(agg: pd.DataFrame, data: str) -> tuple[list[str], list[list[str]], list[list[bool]], list[int]]:
    """Header, cell strings, best-mask, and index of the baseline row for one data condition."""
    sub = agg[agg.data == data].reset_index(drop=True)
    header = ["Encoder", "Pooling"]
    for lvl in LEVELS:
        for _, name, _, _ in METRICS:
            header.append(f"{LEVEL_SHORT[lvl]} {name}")
    header += ["Params", "s / epoch*", "Train h (3 runs)*"]

    cells, best = [], []
    metric_specs = [(f"{lvl}_{k}{'_pct' if k == 'mape' else ''}", fmt) for lvl in LEVELS for k, _, _, fmt in METRICS]
    # best = lowest mean as displayed (ties at display precision all count as best)
    best_vals = {}
    for col, fmt in metric_specs:
        shown = sub[f"{col}_mean"].map(lambda v: float(fmt.format(v).rstrip("%")) if np.isfinite(v) else np.inf)
        best_vals[col] = shown.min()
    for _, r in sub.iterrows():
        row = [r.encoder, POOL_LABEL[r.pooling]]
        mask = [False, False]
        for col, fmt in metric_specs:
            row.append(fmt_pm(r[f"{col}_mean"], r[f"{col}_std"], fmt))
            shown = float(fmt.format(r[f"{col}_mean"]).rstrip("%")) if np.isfinite(r[f"{col}_mean"]) else np.inf
            mask.append(shown == best_vals[col])
        row.append(f"{int(r.params):,}" if np.isfinite(r.params) and r.params >= 0 else ("varies" if r.params == -1 else "n/a"))
        row.append(f"{r.sec_per_epoch_mean:.0f}" if np.isfinite(r.sec_per_epoch_mean) else "n/a")
        row.append(f"{r.train_hours_total:.2f}" if np.isfinite(r.train_hours_total) else "n/a")
        mask += [False, False, False]
        cells.append(row)
        best.append(mask)
    baseline = [i for i, r in sub.iterrows() if (r.encoder, r.pooling) == BASELINE]
    return header, cells, best, baseline


def timing_note(per_run: pd.DataFrame) -> str:
    """Footnote when per-epoch times differ so much between runs that they reflect hardware/load, not the model."""
    s = per_run["sec_per_epoch"].dropna()
    if s.empty or s.max() / s.min() < 2:
        return ""
    slow = per_run[per_run.sec_per_epoch > 2 * s.median()]
    return (f"Training times are not comparable between configurations: {len(slow)} runs "
            f"({', '.join(slow.run)}) took {slow.sec_per_epoch.min():.0f}-{slow.sec_per_epoch.max():.0f} s/epoch, "
            f"all others {s[s <= 2 * s.median()].min():.0f}-{s[s <= 2 * s.median()].max():.0f} s/epoch "
            "(different hardware or machine load).")


def write_markdown(agg: pd.DataFrame, path: Path, note: str = "") -> None:
    lines = ["# Results: encoder × pooling ablation", "",
             "Mean ± std over 3 runs. MAE and RMSE in m/s, MAPE in %. **Bold row** = baseline (LSTM, last-step); "
             "**bold value** = best (lowest) mean in its column. Params = elements in the saved `model_params`; "
             "Train h = summed training time of the 3 runs.", ""]
    for data in DATAS:
        header, cells, best, baseline = display_table(agg, data)
        lines += [f"## {DATA_LABEL[data]}", "", "| " + " | ".join(header) + " |",
                  "|" + "|".join([":--", ":--"] + ["--:"] * (len(header) - 2)) + "|"]
        for i, (row, mask) in enumerate(zip(cells, best)):
            out = []
            for j, (c, b) in enumerate(zip(row, mask)):
                bold = b or (i in baseline and j < 2)
                out.append(f"**{c}**" if bold else c)
            lines.append("| " + " | ".join(out) + " |")
        lines.append("")
    if note:
        lines += [f"_Note: {note}_", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")


N_TIME_COLS = 2  # "s / epoch*" and "Train h (3 runs)*", the last columns of display_table


def draw_png(agg: pd.DataFrame, path: Path, note: str = "", drop_time: bool = False) -> None:
    """Slide-ready rendering of the clean and partial tables.

    drop_time=True leaves out the per-epoch and total training-time columns (and their footnote).
    """
    fig = plt.figure(figsize=(16, 9))
    if note and not drop_time:
        short = note.split(":")[0] + " - see results_table.md."
        fig.text(0.02, 0.012, "* " + short, fontsize=12, color=INK_2, ha="left", va="bottom")
    fig.suptitle("Test results by encoder and pooling", fontsize=26, fontweight="bold", y=0.975)
    fig.text(0.5, 0.905, "Mean ± std over 3 runs · MAE / RMSE in m/s · bold = baseline (LSTM, last-step) · "
             "shaded = best (lowest) mean in column", ha="center", fontsize=14, color=INK_2)
    boxes = {"clean": [0.02, 0.48, 0.96, 0.36], "partial": [0.02, 0.06, 0.96, 0.36]}
    col_w = [0.06, 0.085] + [0.079] * 6 + [0.068, 0.07, 0.098]
    if drop_time:
        col_w = col_w[:-N_TIME_COLS]
    for data in DATAS:
        header, cells, best, baseline = display_table(agg, data)
        if drop_time:
            header = header[:-N_TIME_COLS]
            cells = [row[:-N_TIME_COLS] for row in cells]
            best = [mask[:-N_TIME_COLS] for mask in best]
        ax = fig.add_axes(boxes[data])
        ax.axis("off")
        ax.set_title(DATA_LABEL[data], loc="left", fontsize=19, fontweight="bold", pad=6)
        tab = ax.table(cellText=cells, colLabels=header, colWidths=[w / sum(col_w) for w in col_w],
                       cellLoc="center", loc="upper center", bbox=[0, 0, 1, 0.98])
        tab.auto_set_font_size(False)
        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor("#e0e0e0")
            cell.set_linewidth(0.8)
            cell.get_text().set_fontsize(13.5)
            cell.get_text().set_color(INK)
            if r == 0:
                cell.set_facecolor(HEADER_FILL)
                cell.get_text().set_fontweight("bold")
                cell.get_text().set_color(INK_2)
                continue
            if c < 2:
                cell._loc = "left"
                cell.get_text().set_horizontalalignment("left")
                cell.PAD = 0.04
            if best[r - 1][c]:
                cell.set_facecolor(BEST_FILL)
            if (r - 1) in baseline:
                cell.get_text().set_fontweight("bold")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


def draw_png_no_time(agg: pd.DataFrame, path: Path) -> None:
    """Same table as draw_png, without the training-time and time-per-epoch columns."""
    draw_png(agg, path, drop_time=True)


# --------------------------------------------------------------------------- #
def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", type=Path, default=root / "scratch")
    ap.add_argument("--out", type=Path, default=root / "plots")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    per_run = collect_runs(args.scratch)
    if per_run.empty:
        warn("no runs found, nothing to write")
        return
    print("  pooling/encoder: config.yaml exists for "
          f"{sum((args.scratch / r / 'config.yaml').exists() for r in per_run.run)} of {len(per_run)} runs "
          "and does not record them; taken from the folder name.")
    per_run.to_csv(args.out / "results_per_run.csv", index=False, float_format="%.5f")
    print(f"wrote {args.out / 'results_per_run.csv'}")
    report_params(per_run)

    agg = aggregate(per_run)
    agg.to_csv(args.out / "results_table.csv", index=False, float_format="%.5f")
    print(f"wrote {args.out / 'results_table.csv'}")
    note = timing_note(per_run)
    if note:
        warn(note)
    write_markdown(agg, args.out / "results_table.md", note)
    try:
        draw_png(agg, args.out / "results_table.png", note)
    except Exception as e:  # noqa: BLE001
        warn(f"results_table.png failed: {type(e).__name__}: {e}")
    try:
        draw_png_no_time(agg, args.out / "results_table_no_time.png")
    except Exception as e:  # noqa: BLE001
        warn(f"results_table_no_time.png failed: {type(e).__name__}: {e}")

    for data in DATAS:
        header, cells, _, _ = display_table(agg, data)
        print(f"\n{DATA_LABEL[data]}")
        print(pd.DataFrame(cells, columns=header).to_string(index=False))
    print(f"\nDone. {len(mp.WARNINGS)} warning(s).")


if __name__ == "__main__":
    main()
