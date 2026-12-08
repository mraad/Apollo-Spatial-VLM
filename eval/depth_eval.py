"""Metric depth accuracy on DIODE val: DA3METRIC-LARGE (the demo's pipeline) vs MoGe-3.

DIODE's camera has a 60.0° horizontal FOV, the same as the demo's guess, so full frames flatter DA3. Centre crops
narrow the FOV with known ground truth, which is where a FOV guess goes wrong and an estimated FOV should help.

Usage (repo root):
  .venv/bin/python eval/depth_eval.py --model da3            # demo pipeline: 60° FOV guess
  .venv/bin/python eval/depth_eval.py --model da3-gt-focal   # DA3 with the true focal length (what EXIF would give)
  eval/.venv-moge/bin/python eval/depth_eval.py --model moge3-l   # or moge3-g
  eval/.venv-moge/bin/python eval/depth_eval.py --model moge3-l-gt-focal   # MoGe-3 L given the true FOV (fov_x)
  .venv/bin/python eval/depth_eval.py --model da3 --fov-from eval/results/fov-geocalib.json   # DA3, per-frame estimated FOV
  .venv/bin/python eval/depth_eval.py --rescore eval/results/depth-da3.json   # summary from saved rows
"""

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "eval" / "data"
# DIODE devkit intrinsics.txt: [fx, fy, cx, cy] for the 1024x768 frames.
DIODE_FX, DIODE_FY = 886.81, 927.06
# Same patch as the demo's harbour-bridge target (normalized 0-1000 VLM point) on the SOH sample.
SOH_IMAGE = REPO / "Depth-Anything-3" / "assets" / "examples" / "SOH" / "000.png"
SOH_BRIDGE = (780, 420)
FAIL_DELTA1 = 0.5
INTACT_DELTA1 = 0.9


def hfov_deg(fx: float, width: float) -> float:
    return math.degrees(2 * math.atan(width / 2 / fx))


class DA3:
    def __init__(self, gt_focal: bool):
        sys.path.insert(0, str(REPO))
        from demo import DEFAULT_FOV_DEG, DepthAnything3, estimate_focal_px

        self.gt_focal = gt_focal
        self.fov_guess, self.estimate_focal_px = DEFAULT_FOV_DEG, estimate_focal_px
        self.model = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE").to("cuda").eval()

    def __call__(self, rgb: np.ndarray, focal_px: float | None) -> tuple[np.ndarray, float | None]:
        prediction = self.model.inference([rgb], process_res=504, process_res_method="upper_bound_resize")
        raw = prediction.depth[0].astype(np.float32)
        h, w = raw.shape
        if self.gt_focal and focal_px is not None:
            focal = focal_px * w / rgb.shape[1]  # true focal, rescaled to the processed resolution
        else:
            focal = self.estimate_focal_px(w, h, self.fov_guess)  # demo.py
        return raw * (focal / 300.0), None


class MoGe3:
    def __init__(self, size: str, gt_focal: bool = False):
        self.gt_focal = gt_focal
        from huggingface_hub import hf_hub_download
        from moge.model.v3 import MoGeModel

        path = hf_hub_download(f"Ruicheng/moge-3-vit{size}", "model.pt")
        self.model = MoGeModel.from_pretrained(path).to("cuda").eval()

    def __call__(self, rgb: np.ndarray, focal_px: float | None) -> tuple[np.ndarray, float | None]:
        image = torch.tensor(rgb / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
        # True horizontal FOV of this (possibly cropped) frame, as an EXIF focal length would give the demo.
        fov_x = hfov_deg(focal_px, rgb.shape[1]) if self.gt_focal and focal_px is not None else None
        output = self.model.infer(image, fov_x=fov_x)
        depth = output["depth"].float().cpu().numpy()
        fx = float(output["intrinsics"][0, 0])
        # MoGe intrinsics are normalized by image size.
        fov = hfov_deg(fx * rgb.shape[1], rgb.shape[1]) if fx < 10 else hfov_deg(fx, rgb.shape[1])
        return depth, fov


def centre_crop(rgb: np.ndarray, depth: np.ndarray, mask: np.ndarray, frac: float):
    if frac >= 1.0:
        return rgb, depth, mask
    h, w = mask.shape
    ch, cw = int(h * frac), int(w * frac)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return rgb[y0:y0 + ch, x0:x0 + cw], depth[y0:y0 + ch, x0:x0 + cw], mask[y0:y0 + ch, x0:x0 + cw]


def metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict:
    p, g = pred[valid], gt[valid]
    ratio = np.maximum(p / g, g / p)
    aligned = p * (np.median(g) / np.median(p))  # scale-only alignment: shape quality without the metric scale
    ratio_aligned = np.maximum(aligned / g, g / aligned)
    return {
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "delta1": float(np.mean(ratio < 1.25)),
        "scale_ratio": float(np.median(p) / np.median(g)),
        "abs_rel_aligned": float(np.mean(np.abs(aligned - g) / g)),
        "delta1_aligned": float(np.mean(ratio_aligned < 1.25)),
    }


def group_stats(group: list[dict]) -> dict:
    """Mean metrics, plus failure rates split into scale vs structure (arXiv 2611.20518: fail = metric δ1 < 0.5)."""
    stats = {m: round(statistics.mean(r[m] for r in group), 4)
             for m in ("abs_rel", "delta1", "scale_ratio", "abs_rel_aligned", "delta1_aligned")}
    n = len(group)
    fails = [r for r in group if r["delta1"] < FAIL_DELTA1]
    stats["failure_rate"] = round(len(fails) / n, 4)
    # Fails on metric depth but passes once rescaled by the per-frame median ratio (the paper's "no longer fail").
    stats["scale_fixable_failure_rate"] = round(sum(r["delta1_aligned"] >= FAIL_DELTA1 for r in fails) / n, 4)
    # Fails, yet its rescaled shape is good (the paper's "intact structure", wrong only in scale).
    stats["intact_structure_failure_rate"] = round(sum(r["delta1_aligned"] >= INTACT_DELTA1 for r in fails) / n, 4)
    stats["structure_failure_rate"] = round(sum(r["delta1_aligned"] < FAIL_DELTA1 for r in group) / n, 4)
    stats["log_scale_abs_median"] = round(statistics.median(abs(math.log(r["scale_ratio"])) for r in group), 4)
    stats["n"] = n
    stats["gt_hfov"] = round(group[0]["gt_hfov"], 1)
    if "pred_hfov" in group[0]:
        stats["pred_hfov_mean"] = round(statistics.mean(r["pred_hfov"] for r in group), 1)
        stats["hfov_abs_err_mean"] = round(statistics.mean(abs(r["pred_hfov"] - r["gt_hfov"]) for r in group), 1)
    return stats


def summarize(summary: dict, rows: list[dict], crops: list[float]) -> None:
    for frac in crops:
        for scene in ("indoor", "outdoor", "all"):
            group = [r for r in rows if r["crop"] == frac and scene in ("all", r["scene"])]
            if not group:
                continue
            summary[f"crop{frac:g}/{scene}"] = group_stats(group)


def rescore(path: Path) -> None:
    """Recompute summary statistics from a saved result's per-frame rows (no model, no data download)."""
    saved = json.loads(path.read_text())
    crops = sorted({r["crop"] for r in saved["rows"]}, reverse=True)
    summarize(saved["summary"], saved["rows"], crops)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(saved, indent=1))
    tmp.replace(path)  # atomic: a failed write never truncates the saved rows
    print(json.dumps(saved["summary"], indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rescore", type=Path, help="recompute the summary of a saved results JSON and exit")
    parser.add_argument("--model", choices=["da3", "da3-gt-focal", "moge3-l", "moge3-g", "moge3-l-gt-focal"])
    parser.add_argument("--crops", default="1.0,0.5", help="centre-crop fractions; 1.0 = full frame")
    parser.add_argument("--fov-from", type=Path, help="da3 only: per-frame pred_hfov rows of a saved results JSON")
    parser.add_argument("--out", type=Path, help="results path (default eval/results/depth-<model>.json)")
    parser.add_argument("--limit", type=int, default=0, help="first N frames only (smoke test)")
    args = parser.parse_args()
    if args.rescore:
        return rescore(args.rescore)
    if not args.model:
        parser.error("--model is required unless --rescore is given")

    frames = sorted((DATA / "val").glob("*/*/*/*_depth.npy"))
    if not frames:
        sys.exit(f"No DIODE frames under {DATA / 'val'}; download and extract val.tar.gz there (see eval/README.md).")
    if args.limit:
        frames = frames[:: max(1, len(frames) // args.limit)][: args.limit]

    crops = [float(c) for c in args.crops.split(",")]
    fov_from = {}
    if args.fov_from:
        if args.model != "da3":
            parser.error("--fov-from works with --model da3 only")
        fov_from = {(r["frame"], r["crop"]): r["pred_hfov"] for r in json.loads(args.fov_from.read_text())["rows"]}
        # Every frame needs an estimate, or the evaluated population would silently shrink.
        missing = [(f.name, c) for f in frames for c in crops if (f.name, c) not in fov_from]
        if missing:
            parser.error(f"{args.fov_from} lacks pred_hfov for {len(missing)} frame/crop pairs, e.g. {missing[0]}")
    if args.model.startswith("da3"):
        model = DA3(gt_focal=args.model == "da3-gt-focal" or args.fov_from is not None)
    else:
        model = MoGe3(args.model[len("moge3-")], gt_focal=args.model.endswith("-gt-focal"))

    rows, latencies = [], []
    for i, depth_path in enumerate(frames):
        scene = "outdoor" if "/outdoor/" in str(depth_path) else "indoor"
        rgb_full = np.asarray(Image.open(str(depth_path).replace("_depth.npy", ".png")).convert("RGB"))
        gt_full = np.load(depth_path)[..., 0]
        mask_full = np.load(str(depth_path).replace("_depth.npy", "_depth_mask.npy")) > 0
        for frac in crops:
            rgb, gt, mask = centre_crop(rgb_full, gt_full, mask_full, frac)
            torch.cuda.synchronize()
            started = time.perf_counter()
            focal_px = (DIODE_FX + DIODE_FY) / 2
            if args.fov_from:
                fov = fov_from[(depth_path.name, frac)]
                focal_px = rgb.shape[1] / 2 / math.tan(math.radians(fov) / 2)
            pred, fov = model(rgb, focal_px=focal_px)
            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - started)
            if pred.shape != gt.shape:
                pred = np.asarray(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.BILINEAR))
            valid = mask & (gt > 0) & np.isfinite(pred) & (pred > 0)
            if valid.sum() < 100:
                continue
            row = {"frame": depth_path.name, "scene": scene, "crop": frac, **metrics(pred, gt, valid)}
            row["gt_hfov"] = hfov_deg(DIODE_FX, rgb.shape[1])
            if fov is not None or args.fov_from:
                row["pred_hfov"] = fov if fov is not None else fov_from[(depth_path.name, frac)]
            rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"[{i + 1}/{len(frames)}]", flush=True)

    summary = {"model": args.model, **({"fov_from": args.fov_from.name} if args.fov_from else {}), "frames": len(frames), "latency_median_s": round(statistics.median(latencies), 4)}
    summarize(summary, rows, crops)
    soh = np.asarray(Image.open(SOH_IMAGE).convert("RGB"))
    soh_depth, _ = model(soh, focal_px=None)
    h, w = soh_depth.shape
    px, py = int(SOH_BRIDGE[0] / 1000 * w), int(SOH_BRIDGE[1] / 1000 * h)
    patch = soh_depth[max(0, py - 5):py + 6, max(0, px - 5):px + 6]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    # None when the model masks the bridge as invalid (MoGe marks far/sky pixels inf).
    summary["soh_bridge_depth_m"] = round(float(np.median(patch)), 2) if patch.size else None

    name = f"{args.model}-fov-{args.fov_from.stem.removeprefix('fov-').removeprefix('depth-')}" if args.fov_from else args.model
    out = args.out or REPO / "eval" / "results" / f"depth-{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
