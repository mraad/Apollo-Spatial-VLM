"""Does the demo's 11x11 patch median read the same depth as the whole object? (to-do L4)

For each saved VLM point that hit its RefCOCO box, compare the demo's patch median (project_target_to_3d) with the
median depth inside the object's COCO mask. The ratio is scale-free, so the model's metric scale doesn't matter.
If big gaps are rare, mask-based depth (SAM 3, to-do L5) isn't worth adding.

Usage (repo root; needs eval/data/refcoco_sample.json and the RefCOCO parquet from prepare_refcoco.py):
  .venv/bin/python eval/target_depth_eval.py --points eval/results/vlm-qwen3.6-27b-fp8-384.json   # DA3 depth
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_eval import DATA, REPO  # noqa: E402

GAPS = (0.05, 0.10, 0.25)


def patch_median(depth: np.ndarray, x: float, y: float) -> float | None:
    """demo.project_target_to_3d's read-out: median of the valid 11x11 patch at a 0-1000 point."""
    h, w = depth.shape
    px, py = int(np.clip(x / 1000 * w, 0, w - 1)), int(np.clip(y / 1000 * h, 0, h - 1))
    patch = depth[max(0, py - 5):py + 6, max(0, px - 5):px + 6]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(valid)) if valid.size else None


def mask_median(depth: np.ndarray, polygons: list[list[float]], width: int, height: int) -> float | None:
    """Median depth inside the COCO polygons, rasterised at the depth resolution."""
    h, w = depth.shape
    mask = Image.new("L", (w, h))
    draw = ImageDraw.Draw(mask)
    for poly in polygons:
        draw.polygon([(px * w / width, py * h / height) for px, py in zip(poly[::2], poly[1::2])], fill=1)
    values = depth[(np.asarray(mask) > 0) & np.isfinite(depth) & (depth > 0)]
    return float(np.median(values)) if values.size >= 20 else None


def gap_stats(ratios: list[float]) -> dict:
    gaps = [abs(r - 1) for r in ratios]
    out = {"n": len(ratios), "gap_median": round(statistics.median(gaps), 4) if gaps else None}
    for g in GAPS:
        out[f"share_gap_over_{g:g}"] = round(sum(x > g for x in gaps) / len(gaps), 4) if gaps else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=Path, required=True, help="saved vlm_eval.py results (records with points)")
    parser.add_argument("--depth", choices=["da3", "moge3-l"], default="da3")
    args = parser.parse_args()

    from depth_eval import DA3, MoGe3

    samples = {s["ref_id"]: s for s in json.loads((DATA / "refcoco_sample.json").read_text())}
    df = pd.read_parquet(next((DATA / "refcoco" / "data").glob("validation-*.parquet")), columns=["ref_id", "raw_anns"])
    polygons = {int(r.ref_id): json.loads(r.raw_anns)["segmentation"] for r in df.itertuples() if int(r.ref_id) in samples}
    model = DA3(gt_focal=False) if args.depth == "da3" else MoGe3("l")

    rows = []
    for rec in json.loads(args.points.read_text())["records"]:
        if not rec["hit"] or rec["point_0_1000"] is None:
            continue
        s = samples[rec["ref_id"]]
        rgb = np.asarray(Image.open(DATA / s["image"]).convert("RGB"))
        depth, _ = model(rgb, focal_px=None)
        x, y = rec["point_0_1000"]
        patch = patch_median(depth, x, y)
        whole = mask_median(depth, polygons[rec["ref_id"]], s["width"], s["height"])
        if patch is None or whole is None:
            continue
        rows.append({"ref_id": rec["ref_id"], "expression": rec["expression"], "patch_m": patch, "mask_m": whole,
                     "ratio": patch / whole})

    summary = {"points": args.points.name, "depth": args.depth, **gap_stats([r["ratio"] for r in rows])}
    out = REPO / "eval" / "results" / f"target-depth-{args.depth}-{args.points.stem.removeprefix('vlm-')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
