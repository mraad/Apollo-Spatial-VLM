"""Single-image horizontal-FOV estimates on DIODE val (to-do L6): GeoCalib and AnyCalib vs MoGe-3's own estimate.

Writes rows {frame, scene, crop, gt_hfov, pred_hfov}, the same fields as depth_eval.py, so
`depth_eval.py --model da3 --fov-from <results>` can rerun DA3 with these per-frame estimates.

Usage (repo root, a venv with torch plus the estimator; see eval/README.md):
  eval/.venv-calib/bin/python eval/fov_eval.py --model geocalib    # or anycalib
  .venv/bin/python eval/fov_eval.py --summarize eval/results/depth-moge3-l.json   # MoGe-3's saved estimates
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_eval import DATA, DIODE_FX, REPO, centre_crop, hfov_deg  # noqa: E402


class GeoCalibFov:
    def __init__(self):
        from geocalib import GeoCalib

        self.model = GeoCalib().to("cuda").eval()

    def __call__(self, image) -> float:
        return float(self.model.calibrate(image)["camera"].hfov.rad2deg())


class AnyCalibFov:
    def __init__(self):
        from anycalib import AnyCalib

        self.model = AnyCalib(model_id="anycalib_pinhole").to("cuda").eval()

    def __call__(self, image) -> float:
        fx = float(self.model.predict(image, cam_id="pinhole")["intrinsics"][0])  # pixels of the input image
        return hfov_deg(fx, image.shape[-1])


def fov_stats(rows: list[dict]) -> dict:
    err = [r["pred_hfov"] - r["gt_hfov"] for r in rows]
    return {
        "n": len(rows),
        "gt_hfov": round(statistics.mean(r["gt_hfov"] for r in rows), 2),
        "pred_hfov_mean": round(statistics.mean(r["pred_hfov"] for r in rows), 2),
        "err_mean_deg": round(statistics.mean(err), 2),
        "abs_err_median_deg": round(statistics.median(abs(e) for e in err), 2),
        "abs_err_p90_deg": round(float(np.percentile(np.abs(err), 90)), 2),
    }


def summarize(rows: list[dict]) -> dict:
    out = {}
    for crop in sorted({r["crop"] for r in rows}, reverse=True):
        for scene in ("all", "indoor", "outdoor"):
            group = [r for r in rows if r["crop"] == crop and scene in ("all", r["scene"]) and "pred_hfov" in r]
            if group:
                out[f"crop{crop:g}/{scene}"] = fov_stats(group)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["geocalib", "anycalib"])
    parser.add_argument("--summarize", type=Path, help="print FOV stats of a saved results JSON and exit")
    parser.add_argument("--crops", default="1.0,0.5")
    parser.add_argument("--limit", type=int, default=0, help="first N frames only (smoke test)")
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(json.loads(args.summarize.read_text())["rows"]), indent=1))
        return
    if not args.model:
        parser.error("--model is required unless --summarize is given")

    import torch
    from PIL import Image

    frames = sorted((DATA / "val").glob("*/*/*/*_depth.npy"))
    if not frames:
        sys.exit(f"No DIODE frames under {DATA / 'val'} (see eval/README.md).")
    if args.limit:
        frames = frames[:: max(1, len(frames) // args.limit)][: args.limit]
    model = GeoCalibFov() if args.model == "geocalib" else AnyCalibFov()

    rows, latencies = [], []
    with torch.inference_mode():
        for i, depth_path in enumerate(frames):
            rgb_full = np.asarray(Image.open(str(depth_path).replace("_depth.npy", ".png")).convert("RGB"))
            for crop in [float(c) for c in args.crops.split(",")]:
                rgb, _, _ = centre_crop(rgb_full, rgb_full[..., 0], rgb_full[..., 0], crop)
                image = torch.tensor(rgb / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
                torch.cuda.synchronize()
                started = time.perf_counter()
                pred = model(image)
                torch.cuda.synchronize()
                latencies.append(time.perf_counter() - started)
                rows.append({
                    "frame": depth_path.name,
                    "scene": "outdoor" if "/outdoor/" in str(depth_path) else "indoor",
                    "crop": crop,
                    "gt_hfov": hfov_deg(DIODE_FX, rgb.shape[1]),
                    "pred_hfov": pred,
                })
            if (i + 1) % 50 == 0:
                print(f"[{i + 1}/{len(frames)}]", flush=True)

    summary = {"model": args.model, "frames": len(frames), "latency_median_s": round(statistics.median(latencies), 4)}
    summary.update(summarize(rows))
    out = REPO / "eval" / "results" / f"fov-{args.model}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
