# Apollo Spatial VLM: status and to-do (updated 2026-12-08)

The demo: a VLM picks 2D targets, a depth model (DA3 or MoGe-3) gives metric depth, and targets are lifted to 3D in a Three.js viewer. Each item names the PR that holds the evidence. Evals write `eval/README.md` sections and JSON under `eval/results/`.

## Open

VLM:
- [ ] **Q4. Qwen4-35B-A3B-FP8 as the default VLM.** PR #14: RefCOCO 0.900 at 0.32 s per query on gc1, demo request 0.55 s; Molmo2-8B 0.895 at 0.52 s, Qwen3.6-27B-FP8 0.870 at 0.71 s. It ties the best 384 px accuracy and is the fastest model measured.
  - Blocked on a released vLLM that loads `Qwen4MoeForConditionalGeneration` (0.36 per the vLLM recipe; 0.35.0 can't). Then bump `VLLM_VERSION` in `setup-vlm.sh` and retest the demo.
  - spark1: driver 580; the recipe needs 595+ for the vision encoder on GB10. Orin: probably too large next to DA3 (estimate).
  - Optional: repair the `y":` typo in `parse_vlm_targets` (4 of 200 replies, at most +0.02).
- [ ] **Molmo3 (8B/4B).** Not evaluated in this repo. It runs on pinned transformers 5.5.3 (see the sibling `molmo3` project), not vLLM, so it needs its own serving path before `eval/vlm_eval.py` can score it.

Depth and field of view:
- [ ] **L7. Estimated FOV on the DA3 path** when there's no EXIF (`fov_source: "estimated"`). PR #10: AnyCalib cut DA3's DIODE failure rate from 0.95 to 0.34 (full frames) and 0.997 to 0.60 (crops), partly by offsetting DA3's scale bias. Check a second dataset before building it. Cheapest first try: reuse MoGe-3's FOV when MoGe is installed.
- [ ] **L8. More depth models in `depth_eval.py`:** MetricAnything (check code and weight license first) and Depth Pro (probably server-only: ~800 ms on Orin). Add to `DEPTH_MODELS` only if it beats MoGe-3 L on failure rate or scale error, on both full frames and crops.

Features:
- [ ] **7. EXIF geolocation**, steps 2–4 of `docs/exif-geolocation.md` (GPS + heading → WGS84 per point, error model).
- [ ] **9. Per-stage progress in the UI** (server reports depth / VLM stages).

Two-view research (`docs/two-view-localization.md`):
- [ ] **L12 (optional).** Run NVIDIA ESS and Fast-FoundationStereo on the Middlebury pair used by `eval/two_view_localization.py`; compare with the OpenCV baseline (0.74 cm median, 11.90 cm p95).

## Machines

- **gc1** (4 × RTX PRO 6000, x86_64): scratch checkout `/opt/dlami/nvme/apollo-eval` (14 GB, with a vLLM main-branch build in `.venv-vlm`) and Qwen4-35B-A3B-FP8 weights (57 GB) in `/opt/dlami/nvme/hf-hub`. Keep for Q4, or delete. Nothing running. `Linger=no`: hold an SSH session open for tmux jobs. Home disk is 95% full: keep caches and venvs on `/opt/dlami/nvme`. GPU 0 is used by another project.
- **spark1** (DGX Spark GB10, aarch64): checkout `~/GWorkspace/Apollo-Spatial-VLM` on `main`; lingering enabled; user caches `~/.cache/vllm-user` and `~/.cache/hf-modules` work around root-owned defaults. Nothing running.
- **Orin** (JetPack 7): last verified at release 0.2.1; not used in this round.

## Done in this round (2026-12-07 to 2026-12-08)

- Release 0.3.0 (#4); torch pinned `<2.15`, because Triton 3.9 breaks MoGe's FlexGEMM (#6).
- spark1 set up as the third platform: DA3 76 ms, MoGe-3 L 0.48 s warm; unit tests and `tests/smoke.py` pass (S1–S3).
- **L1** MoGe-3 L given the true FOV: helps on crops (failure 0.79 → 0.63), hurts on full frames (0.45 → 0.70) (#7).
- **L2** failure rate and scale error reported separately: a per-frame rescale fixes 81–85% of failures (#5).
- **L3** known-distance scale anchor in the demo (`ref_label`, `ref_distance_m`) (#8).
- **L4** patch median vs whole-object depth: median gap 2–2.5%; gaps over 25% in 0.6% (Molmo2) and 8% (Qwen3.6) of targets (#9).
- **L6** single-image FOV for DA3 (GeoCalib, AnyCalib, MoGe-3) on DIODE (#10).
- **L9** VLMs on spark1: Molmo2-8B 0.89 at 1.87 s; Qwen3.6-35B-A3B-NVFP4 0.80 at 0.69 s; parser accepts bare target lists; FlashInfer uses the system CUDA toolkit (#11).
- Audit fixes: vLLM listens on 127.0.0.1 by default; unused `sky_mask` parameter removed (#12).
- **L11** ESS and the Orin stereo benchmark in the two-view proposal; **UI 8** hint in the empty viewer (#13).
- **Q4 eval** Qwen4-35B-A3B-FP8 on RefCOCO (#14).

Closed by decision:
- **L5** SAM 3 masks: L4 shows large gaps only for Qwen3.6 points on the background. Reopen if a Qwen model becomes the default and its points miss objects.
- **L10** 3D-grounding VLMs: watch only; no released model with weights beats VLM point + geometry.
- **L13** Apple SHARP: would be a third render mode with a new response format; license unchecked.

## Not doing (and why)

- Spark 2.x level of detail: built for 100M+ splat scenes; ours is ~100k.
- Generative worlds (Lyra/Lyra 2.0): generated views aren't geometric evidence.
- TensorRT/CuPy for depth: the VLM call is ~95% of request time.
- DA3 Giant/Nested Gaussian head as default: any-view models are CC BY-NC per secondary sources.

## Sources

- What the Averages Hide: https://arxiv.org/abs/2611.20518
- Jetson Orin depth benchmark: https://arxiv.org/abs/2610.27199
- MoGe-3: https://arxiv.org/abs/2607.17967
- MetricAnything: https://arxiv.org/abs/2601.22054
- Depth Anything 3: https://arxiv.org/abs/2511.10647
- Molmo2: https://arxiv.org/abs/2601.10611
- SAM 3: https://arxiv.org/abs/2511.16719
- AnyCalib: https://arxiv.org/abs/2503.12701
- GeoCalib: https://arxiv.org/abs/2409.06704
- SHARP: https://arxiv.org/abs/2512.10685
- Qwen4-35B-A3B: https://huggingface.co/Qwen/Qwen4-35B-A3B
- vLLM recipe for Qwen 4: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B
