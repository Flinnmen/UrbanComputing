"""Average per-segment test MAE of one run, drawn on a CARTO Positron map of Barcelona.

Reproduces evaluation/average_mae_example.pdf (SimBarcaEvaluator.plot_MAE_by_location)
on a real basemap. Reads scratch/ read-only; writes only to plots/.

Data
    X, Y : c_x, c_y of datasets/simbarca/metadata/link_bboxes_clustered.csv, sorted by
           section id - exactly what dataset.node_coordinates holds.
    MAE  : nanmean(|pred_speed - label|) over all test samples and horizon steps, as in
           plot_MAE_by_location. Not saved by the training code, so it is recomputed on
           CPU from model_final.pth and cached in plots/map_data_<run>.npz.

Coordinates
    The SimBarca coordinates have UTM-31N-like magnitudes, but the network is rotated
    with respect to UTM (the Eixample grid is axis-aligned in the data, while it runs
    at ~45 degrees in reality). There is no georeference in the metadata, so a
    similarity transform (rotation, uniform scale, shift, optional mirror) from the
    SimBarca frame to EPSG:25831 is FITTED by aligning all link geometries
    (from/to points) with the road network rendered in CARTO tiles. The fitted
    parameters and fit quality are saved to plots/map_transform_simbarca.json.

Tiles
    CARTO raster tiles need an API key, read from the environment variable
    CARTO_API_KEY (never written to disk by this script).

Usage:
    $env:CARTO_API_KEY = "..."
    venv\\Scripts\\python.exe scripts\\make_map_overlay.py [--run baseline_himsnet_1]
        [--rnn-type lstm --pooling last] [--recompute] [--refit]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "datasets" / "simbarca" / "metadata"
CRS = "EPSG:25831"
ATTRIBUTION = "© OpenStreetMap contributors © CARTO"

STATUS: list[tuple[str, str]] = []  # (step, result), printed at the end


def step(name: str, result: str) -> None:
    STATUS.append((name, result))
    print(f"[{name}] {result}")


# --------------------------------------------------------------------------- #
# Tiles
# --------------------------------------------------------------------------- #
def carto_provider(style: str):
    """CARTO raster tiles with the API key from CARTO_API_KEY. style: light_all (Positron), dark_nolabels, ..."""
    from xyzservices import TileProvider

    key = os.environ.get("CARTO_API_KEY", "").strip()
    if not key:
        raise RuntimeError("CARTO_API_KEY is not set; CARTO tiles need an API key")
    return TileProvider(
        name=f"CARTO.{style}",
        url="https://basemaps.cartocdn.com/rastertiles/{style}/{z}/{x}/{y}.png?key={api_key}",
        style=style, api_key=key, attribution=ATTRIBUTION, max_zoom=20,
    )


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_links() -> pd.DataFrame:
    """Link table sorted by id (the node order used by the dataset and the model)."""
    return pd.read_csv(META / "link_bboxes_clustered.csv").sort_values(by=["id"]).reset_index(drop=True)


def compute_mae_with_torch(run_dir: Path, rnn_type: str, pooling: str, out_dir: Path) -> np.ndarray:
    """Re-run only the test-set inference of SimBarcaEvaluator on CPU and return per-section MAE.

    Mirrors scripts/train.py --eval-only, but loads the checkpoint with map_location='cpu',
    writes nothing to the run folder, and passes encoder/pooling explicitly because they
    are not stored in the run's config (the current himsnet.py defaults differ).
    """
    import torch

    sys.path.insert(0, str(ROOT))
    from skytraffic.config import LazyConfig, instantiate
    from skytraffic.evaluation.simbarca_evaluation import SimBarcaEvaluator

    cfg_file = run_dir / "config.yaml"
    if not cfg_file.exists():
        raise FileNotFoundError(f"{cfg_file} not found (needed to rebuild the dataset and model)")
    cfg = LazyConfig.load(str(cfg_file))

    test_set = instantiate(cfg.dataset.test)
    cfg.dataloader.test.dataset = test_set
    cfg.dataloader.test.collate_fn = test_set.collate_fn
    loader = instantiate(cfg.dataloader.test)

    cfg.model.metadata = test_set.metadata
    cfg.model.rnn_type = rnn_type
    cfg.model.pooling = pooling
    model = instantiate(cfg.model).to("cpu")

    ckpt = torch.load(run_dir / "model_final.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])  # HiMSNet's override; its nn.Module call is strict by default

    evaluator = SimBarcaEvaluator(save_dir=str(out_dir))  # only used for collect_predictions
    preds, labels = evaluator.collect_predictions(model, loader, ["pred_speed"], ["pred_speed"])
    mae = torch.nanmean(torch.abs(preds["pred_speed"] - labels["pred_speed"]), dim=(0, 1))
    return mae.numpy()


def get_mae(args, section_ids: np.ndarray, xy: np.ndarray) -> np.ndarray:
    npz = args.out / f"map_data_{args.run}.npz"
    if npz.exists() and not args.recompute:
        d = np.load(npz)
        if not np.array_equal(d["section_id"], section_ids):
            raise ValueError(f"{npz}: section ids differ from the metadata CSV")
        step("MAE", f"loaded from {npz.name}")
        return d["mae"]
    run_dir = args.scratch / args.run
    print(f"computing per-segment MAE for {run_dir.name} on CPU (rnn_type={args.rnn_type}, pooling={args.pooling}) ...")
    mae = compute_mae_with_torch(run_dir, args.rnn_type, args.pooling, args.out)
    if mae.shape[0] != section_ids.shape[0]:
        raise ValueError(f"model returned {mae.shape[0]} sections, metadata has {section_ids.shape[0]}")
    np.savez(npz, mae=mae, x=xy[:, 0], y=xy[:, 1], section_id=section_ids,
             run=args.run, rnn_type=args.rnn_type, pooling=args.pooling, frame="SimBarca (unrotated)")
    step("MAE", f"recomputed on CPU and saved to {npz.name}")
    return mae


# --------------------------------------------------------------------------- #
# Coordinate transform: SimBarca frame -> EPSG:25831
# --------------------------------------------------------------------------- #
def sample_links(links: pd.DataFrame, spacing: float = 8.0) -> np.ndarray:
    """Points every `spacing` metres along each straight from->to link."""
    pts = []
    for fx, fy, tx, ty in links[["from_x", "from_y", "to_x", "to_y"]].to_numpy(float):
        n = max(2, int(np.hypot(tx - fx, ty - fy) / spacing) + 1)
        t = np.linspace(0, 1, n)
        pts.append(np.c_[fx + t * (tx - fx), fy + t * (ty - fy)])
    return np.vstack(pts)


def apply_transform(p: np.ndarray, T: dict) -> np.ndarray:
    """q = s * R(theta) * M * (p - c) + c + t, M = diag(1, -1) if mirrored."""
    c = np.array(T["center"])
    q = p - c
    if T["mirror"]:
        q = q * np.array([1.0, -1.0])
    th = np.radians(T["theta_deg"])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return T["scale"] * q @ R.T + c + np.array([T["tx"], T["ty"]])


def road_distance_map(center: np.ndarray, half_size: float, zoom: int):
    """Distance (m) to the nearest road pixel in a north-up EPSG:25831 raster around `center`.

    Uses CARTO dark_nolabels (light roads on a dark background) warped to EPSG:25831.
    Returns (dist, extent) with extent = (xmin, xmax, ymin, ymax) in EPSG:25831.
    """
    import contextily as cx
    from pyproj import Transformer
    from scipy import ndimage

    x0, y0 = center - half_size
    x1, y1 = center + half_size
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lons, lats = to_ll.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    img, ext = cx.bounds2img(min(lons), min(lats), max(lons), max(lats), zoom=zoom,
                             source=carto_provider("dark_nolabels"), ll=True)
    img, ext = cx.warp_tiles(img, ext, t_crs=CRS)
    rgb = img[..., :3].astype(float)
    lum = rgb.mean(axis=2)
    valid = img[..., 3] > 0 if img.shape[2] == 4 else np.ones(lum.shape, bool)
    # background of dark_nolabels is ~#0e0e0e (lum ~14-20); roads are clearly lighter
    bg = np.median(lum[valid])
    road = (lum > bg + 18) & valid
    road = ndimage.binary_opening(road, iterations=1)
    res = (ext[1] - ext[0]) / img.shape[1]
    dist = ndimage.distance_transform_edt(~road) * res
    return dist, ext, road


def sample_dist(dist: np.ndarray, ext, pts: np.ndarray, cap: float) -> np.ndarray:
    xmin, xmax, ymin, ymax = ext
    H, W = dist.shape
    col = ((pts[:, 0] - xmin) / (xmax - xmin) * W).astype(int)
    row = ((ymax - pts[:, 1]) / (ymax - ymin) * H).astype(int)
    inside = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    d = np.full(len(pts), cap)
    d[inside] = np.minimum(dist[row[inside], col[inside]], cap)
    return d


def fit_transform(links: pd.DataFrame, zoom: int = 15) -> dict:
    """Fit rotation/scale/shift(/mirror) so the SimBarca links lie on CARTO roads."""
    from scipy import optimize, signal

    pts = sample_links(links)
    center = np.median(links[["c_x", "c_y"]].to_numpy(float), axis=0)
    radius = np.max(np.linalg.norm(pts - center, axis=1))
    half = radius + 1500.0  # room for rotation and a shift of up to ~1.5 km
    print(f"  fetching CARTO dark_nolabels tiles (zoom {zoom}) for {2 * half / 1000:.1f} km square ...")
    dist, ext, road = road_distance_map(center, half, zoom)
    res = (ext[1] - ext[0]) / dist.shape[1]
    print(f"  road raster {dist.shape[1]}x{dist.shape[0]} px at {res:.1f} m/px, {road.mean() * 100:.1f}% road pixels")

    def search(cell: float, angles, mirrors, sigma: float):
        """For each angle/mirror: best shift by FFT cross-correlation with a road-proximity map at `cell` m/px."""
        f = max(1, int(round(cell / res)))
        Hc, Wc = dist.shape[0] // f, dist.shape[1] // f
        d_c = dist[: Hc * f, : Wc * f].reshape(Hc, f, Wc, f).min(axis=(1, 3))
        prox = np.exp(-d_c / sigma)
        cres = res * f
        k = int(2 * radius / cres) + 3
        out = []
        for mirror in mirrors:
            for th in angles:
                T = dict(center=center.tolist(), theta_deg=float(th), scale=1.0, mirror=mirror, tx=0.0, ty=0.0)
                kc = (apply_transform(pts, T) - center) / cres
                ci = np.clip((kc[:, 0] + k / 2).astype(int), 0, k - 1)
                ri = np.clip((k / 2 - kc[:, 1]).astype(int), 0, k - 1)
                ker = np.zeros((k, k))
                np.add.at(ker, (ri, ci), 1.0)
                corr = signal.fftconvolve(prox, ker[::-1, ::-1], mode="same")
                r, c = np.unravel_index(np.argmax(corr), corr.shape)
                # kernel centre at pixel (r, c) = where `center` lands after the shift
                out.append((corr[r, c] / len(pts), float(th), mirror,
                            ext[0] + (c + 0.5) * cres - center[0], ext[3] - (r + 0.5) * cres - center[1]))
        return sorted(out, key=lambda b: -b[0])

    best = search(15.0, np.arange(-180, 180, 2.0), (False, True), sigma=15.0)
    score0, th0, mir0, tx0, ty0 = best[0]
    print(f"  stage 1 (15 m/px, 2 deg): theta={th0:.0f} mirror={mir0} shift=({tx0:.0f}, {ty0:.0f}) score={score0:.3f}")
    alt = next((b for b in best[1:] if abs(((b[1] - th0 + 180) % 360) - 180) > 5 or b[2] != mir0), None)
    fine = search(5.0, np.arange(th0 - 3, th0 + 3.01, 0.25), (mir0,), sigma=8.0)
    score0, th0, mir0, tx0, ty0 = fine[0]
    if alt:
        alt = (alt[0] / best[0][0],) + alt[1:]
    print(f"  stage 2 (5 m/px, 0.25 deg): theta={th0:.2f} shift=({tx0:.0f}, {ty0:.0f}) m")
    if alt:
        print(f"  best other orientation: theta={alt[1]:.0f} deg mirror={alt[2]} "
              f"({alt[0] * 100:.0f}% of the best score)")

    # fine fit: minimise truncated mean distance to roads over theta, scale, tx, ty
    cap = 40.0

    def cost(v):
        T = dict(center=center.tolist(), theta_deg=v[0], scale=v[1], mirror=mir0, tx=v[2], ty=v[3])
        return sample_dist(dist, ext, apply_transform(pts, T), cap).mean()

    v0 = np.array([th0, 1.0, tx0, ty0])
    simplex = np.vstack([v0, v0 + np.diag([1.0, 0.01, 15.0, 15.0])])  # 1 deg, 1 % scale, 15 m steps
    r1 = optimize.minimize(cost, v0, method="Nelder-Mead",
                           options=dict(initial_simplex=simplex, xatol=1e-3, fatol=1e-4, maxiter=4000))
    th, s, tx, ty = r1.x
    T = dict(center=center.tolist(), theta_deg=float(th), scale=float(s), mirror=bool(mir0), tx=float(tx), ty=float(ty))

    # quality: distance of link samples to the nearest road, before and after; block-shift ambiguity
    d_fit = sample_dist(dist, ext, apply_transform(pts, T), 1e9)
    d_raw = sample_dist(dist, ext, pts, 1e9)
    shifts = []
    for dx, dy in [(a, b) for a in np.arange(-200, 201, 20) for b in np.arange(-200, 201, 20) if np.hypot(a, b) >= 60]:
        Ts = dict(T, tx=T["tx"] + dx, ty=T["ty"] + dy)
        shifts.append((sample_dist(dist, ext, apply_transform(pts, Ts), cap).mean(), dx, dy))
    shifts.sort()
    T["quality"] = {
        "median_dist_to_road_m": float(np.median(d_fit)),
        "p90_dist_to_road_m": float(np.percentile(d_fit, 90)),
        "share_within_10m": float((d_fit <= 10).mean()),
        "untransformed_median_dist_m": float(np.median(d_raw)),
        "untransformed_share_within_10m": float((d_raw <= 10).mean()),
        "fit_cost": float(r1.fun),
        "best_cost_shifted_ge_60m": float(shifts[0][0]),
        "best_shift_ge_60m": [float(shifts[0][1]), float(shifts[0][2])],
        "coarse_alt_orientation_ratio": float(alt[0]) if alt else None,
        "tile_zoom": zoom, "raster_m_per_px": float(res),
    }
    T["note"] = "q = scale * R(theta) * M * (p - center) + center + (tx, ty); M = diag(1,-1) if mirror; output EPSG:25831"
    return T, (dist, ext, road)


def get_transform(args, links: pd.DataFrame) -> dict:
    path = args.out / "map_transform_simbarca.json"
    if path.exists() and not args.refit:
        T = json.loads(path.read_text())
        step("transform", f"loaded from {path.name}")
        return T
    T, raster = fit_transform(links, zoom=args.fit_zoom)
    path.write_text(json.dumps(T, indent=2))
    q = T["quality"]
    step("transform", f"fitted: rotation {T['theta_deg']:+.2f} deg, scale {T['scale']:.4f}, mirror {T['mirror']}, "
                      f"shift ({T['tx']:+.1f}, {T['ty']:+.1f}) m -> saved {path.name}")
    step("fit quality", f"median link-to-road distance {q['median_dist_to_road_m']:.1f} m "
                        f"(untransformed {q['untransformed_median_dist_m']:.1f} m); "
                        f"{q['share_within_10m'] * 100:.0f}% of link samples within 10 m of a road "
                        f"(untransformed {q['untransformed_share_within_10m'] * 100:.0f}%)")
    step("ambiguity", f"fit cost {q['fit_cost']:.2f} m vs {q['best_cost_shifted_ge_60m']:.2f} m for the best "
                      f"shift >= 60 m {tuple(q['best_shift_ge_60m'])}")
    draw_fit_check(links, T, raster, args.out / "map_fit_check.png")
    return T


def draw_fit_check(links: pd.DataFrame, T: dict, raster, out_path: Path) -> None:
    """Diagnostic: fitted links (red) over the road mask the fit used."""
    dist, ext, road = raster
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(road, extent=ext, cmap="Greys", alpha=0.45, interpolation="nearest")
    for (fx, fy, tx, ty) in links[["from_x", "from_y", "to_x", "to_y"]].to_numpy(float):
        a, b = apply_transform(np.array([[fx, fy], [tx, ty]]), T)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#ec4647", lw=0.8)
    q = apply_transform(links[["c_x", "c_y"]].to_numpy(float), T)
    pad = 300
    ax.set_xlim(q[:, 0].min() - pad, q[:, 0].max() + pad)
    ax.set_ylim(q[:, 1].min() - pad, q[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_title("Fit check: SimBarca links (red) on CARTO road mask (grey), EPSG:25831", fontsize=16, loc="left")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    step("fit check", f"wrote {out_path.relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
# Map
# --------------------------------------------------------------------------- #
def extent_for_axes(xy: np.ndarray, ax_aspect: float, pad: float = 0.04):
    x0, y0 = xy.min(axis=0)
    x1, y1 = xy.max(axis=0)
    w, h = (x1 - x0) * (1 + 2 * pad), (y1 - y0) * (1 + 2 * pad)
    if w / h < ax_aspect:
        w = h * ax_aspect
    else:
        h = w / ax_aspect
    cx_, cy_ = (x0 + x1) / 2, (y0 + y1) / 2
    return cx_ - w / 2, cx_ + w / 2, cy_ - h / 2, cy_ + h / 2


def draw_map(xy: np.ndarray, mae: np.ndarray, out_path: Path, title: str, zoom) -> None:
    import contextily as cx

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0.06, 0.07, 0.78, 0.85])
    fig_w, fig_h = fig.get_size_inches()
    pos = ax.get_position()
    x0, x1, y0, y1 = extent_for_axes(xy, (pos.width * fig_w) / (pos.height * fig_h))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")

    ok = np.isfinite(mae)
    # same mapping as plot_MAE_by_location: default colormap (viridis), autoscaled to the data range
    vmin, vmax = float(np.nanmin(mae)), float(np.nanmax(mae))
    sc = ax.scatter(xy[ok, 0], xy[ok, 1], c=mae[ok], cmap="viridis", vmin=vmin, vmax=vmax,
                    s=16, alpha=0.75, lw=0, zorder=3)
    if (~ok).any():
        print(f"  {int((~ok).sum())} segments have no valid labels (NaN MAE) and are not drawn, as in the original")
    cax = fig.add_axes([0.86, 0.12, 0.016, 0.74])
    cb = fig.colorbar(sc, cax=cax)
    cb.solids.set_alpha(1)
    cb.set_label("MAE (m/s)", fontsize=16)
    cb.ax.tick_params(labelsize=14)

    cx.add_basemap(ax, crs=CRS, source=carto_provider("light_all"), zoom=zoom,
                   attribution=ATTRIBUTION, attribution_size=11)

    ax.set_title(title, fontsize=20, fontweight="bold", loc="left")
    ax.set_xlabel(f"Easting (m, {CRS})", fontsize=13, color="#666666")
    ax.set_ylabel(f"Northing (m, {CRS})", fontsize=13, color="#666666")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=11, colors="#666666")
    ax.grid(False)  # importing skytraffic.evaluation switches on seaborn's darkgrid style
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    step("figure", f"wrote {out_path.relative_to(ROOT)} (colour range {vmin:.3f}-{vmax:.3f} m/s)")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="baseline_himsnet_1")
    ap.add_argument("--scratch", type=Path, default=ROOT / "scratch")
    ap.add_argument("--out", type=Path, default=ROOT / "plots")
    ap.add_argument("--rnn-type", default="lstm", help="encoder of the run (not stored in its config)")
    ap.add_argument("--pooling", default="last", help="pooling of the run (not stored in its config)")
    ap.add_argument("--recompute", action="store_true", help="ignore a cached MAE .npz")
    ap.add_argument("--refit", action="store_true", help="ignore a cached coordinate transform")
    ap.add_argument("--fit-zoom", type=int, default=15)
    ap.add_argument("--zoom", default="auto", help="basemap zoom level (int) or 'auto'")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    zoom = int(args.zoom) if str(args.zoom).isdigit() else "auto"

    links = load_links()
    section_ids, xy = links["id"].to_numpy(), links[["c_x", "c_y"]].to_numpy(float)
    step("coordinates", f"{len(links)} segments from link_bboxes_clustered.csv (c_x, c_y, sorted by id)")

    try:
        mae = get_mae(args, section_ids, xy)
        print(f"  MAE range {np.nanmin(mae):.3f}-{np.nanmax(mae):.3f} m/s, mean {np.nanmean(mae):.3f}")
    except Exception as e:  # noqa: BLE001
        step("MAE", f"FAILED - {type(e).__name__}: {e}")
        mae = None

    try:
        T = get_transform(args, links)
    except Exception as e:  # noqa: BLE001
        step("transform", f"FAILED - {type(e).__name__}: {e}")
        T = None

    if mae is not None and T is not None:
        draw_map(apply_transform(xy, T), mae, args.out / "fig8_map_overlay_baseline1.png",
                 f"Average test MAE per road segment · {args.run} (LSTM, last-step)", zoom)

    print("\nSummary:")
    for name, res in STATUS:
        print(f"  {name:12s} {res}")
    print(f"  assumption   encoder/pooling of {args.run} = {args.rnn_type}/{args.pooling} (folder name + log)")
    print("  assumption   SimBarca -> EPSG:25831 is a similarity transform fitted to CARTO roads (no georeference given)")


if __name__ == "__main__":
    main()
