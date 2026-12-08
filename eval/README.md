# Model evaluation (RTX PRO 6000 server, 2026-10-14)

Is there a better depth model than `DA3METRIC-LARGE`, and a better VLM than Qwen3-VL for picking targets? Both were measured against public ground truth on the RTX PRO 6000 server (4 × RTX PRO 6000 Blackwell, 96 GB each): one VLM per GPU on GPUs 0–2, depth models on GPU 3. Raw per-sample results are in `results/`.

## VLM: pointing at a referred object

**Data:** 200 seeded RefCOCO val referring expressions (`jxu124/refcoco` annotations, COCO train2014 images).

**Score:** a hit means the model's point falls inside the ground-truth box. *Parsed accuracy* counts only answers the parser could read, so it separates pointing skill from format failures.

**Setup:**
- Images go at the demo's 384 px, and also at 1024 px.
- Every model ran on vLLM 0.31 in eager mode, BF16, with one request at a time; latency is the median per request.
- Qwen3.6 ran with thinking off.
- Two prompt styles were tested:
  - **demo:** the demo's own JSON point format (`custom_prompt_template` and `parse_vlm_targets`), scoring the highest-confidence target.
  - **native:** the model's own grounding output. For Qwen that's a JSON box, scored at its centre; Molmo2 is always asked "Point to …".

| Model | Prompt | Acc. 384 px | Acc. 1024 px | Unparsed answers (384 / 1024) | Parsed acc. (384 / 1024) | Latency at 384 px |
|---|---|---|---|---|---|---|
| Qwen3-VL-32B-Instruct (current) | demo | 0.760 | 0.630 | 31 / 62 | 0.899 / 0.913 | 1.39 s |
| Qwen3-VL-32B-Instruct | native | 0.865 | **0.905** | 4 / 1 | 0.883 / 0.910 | 1.62 s |
| Qwen3.6-27B | demo | 0.860 | **0.905** | 8 / 2 | 0.896 / 0.914 | 1.55 s |
| Qwen3.6-27B | native | **0.905** | 0.875 | 1 / 0 | 0.910 / 0.875 | 2.35 s |
| Molmo2-8B | native | **0.895** | 0.875 | 4 / 4 | 0.913 / 0.893 | **0.52 s** |

Findings:
- **Pointing skill is the same across models.** Once an answer parses, every model lands at 0.88–0.91, within the ±4% margin (95%) that 200 samples allow.
- **The demo's prompt format is the bottleneck.** Qwen3-VL-32B wants to answer with a box. Forced into the demo's single x/y format, it writes invalid JSON such as `"x":150,820,"y":900` in 15% of answers at 384 px and 31% at 1024 px. Asking for its native box raises it from 0.76 to 0.865 (384 px) and from 0.63 to 0.905 (1024 px).
- **Qwen3.6-27B follows the demo's format far better** (8 unparsed answers vs 31 at 384 px), so it would be a drop-in upgrade. The demo would need to send `chat_template_kwargs: {"enable_thinking": false}`, because thinking is on by default.
- **Molmo2-8B matches the best accuracy at 2.7× the speed** with a quarter of the parameters. It needs its own prompt and parser in the demo (`<points coords="1 1 x y">`, also on the 0–1000 grid). Its card notes training data meant for research use only.
- **Larger images don't help consistently**, so the demo's 384 px is fine.
- **Demo bug found and fixed in `demo.py`:** malformed VLM JSON made `parse_vlm_targets` raise, turning the request into a 500 error. It now counts as "no targets", with a unit test.

## Depth: metric depth against laser ground truth

**Data:** all 771 DIODE val frames (325 indoor, 446 outdoor, 1024×768).

**Metrics:** AbsRel (lower is better) and δ1 (the share of pixels within ×1.25 of the truth, higher is better), on raw metric output. "Scale" is the median of predicted ÷ true depth (1.00 is right). The *aligned* columns rescale each prediction by its median first, which measures shape regardless of overall scale.

**Field of view:** DIODE's camera has a 60.0° horizontal field of view, exactly the demo's assumption, so full frames flatter DA3. Centre crops (half width and height, a 32.2° view) test a wrong guess against known ground truth. Three variants were compared:
- `da3`: the demo's pipeline with the 60° guess.
- `da3 + true focal`: the real focal length, as EXIF would supply.
- MoGe-3: estimates the field of view itself.

**Full frames (60° view):**

| Model | AbsRel | δ1 | Scale | Aligned AbsRel | Aligned δ1 | Outdoor δ1 | Latency |
|---|---|---|---|---|---|---|---|
| DA3METRIC-LARGE (60° guess, current) | 0.488 | 0.117 | 0.72 | 0.303 | 0.786 | 0.130 | **22 ms** |
| DA3METRIC-LARGE + true focal | 0.480 | 0.136 | 0.73 | 0.303 | 0.786 | 0.145 | 22 ms |
| MoGe-3 ViT-L | **0.332** | **0.529** | **0.91** | **0.216** | 0.819 | **0.598** | 161 ms |
| MoGe-3 ViT-G | 0.347 | 0.510 | 0.91 | 0.217 | **0.824** | 0.578 | 356 ms |

**Centre crops (32.2° view):**

| Model | AbsRel | δ1 | Scale | Predicted FOV (indoor / outdoor) |
|---|---|---|---|---|
| DA3METRIC-LARGE (60° guess, current) | 0.651 | 0.027 | 0.39 | (assumes 60°) |
| DA3METRIC-LARGE + true focal | **0.428** | **0.305** | **0.80** | (given) |
| MoGe-3 ViT-L | 0.454 | 0.247 | 0.75 | 47.3° / 35.2° |
| MoGe-3 ViT-G | 0.465 | 0.261 | 0.76 | 47.6° / 35.8° |

Findings:
- **MoGe-3 ViT-L is the stronger metric depth model.** On full frames it gets δ1 0.53 vs 0.12 for DA3 and nearly correct scale (0.91, and 1.00 outdoors). It also has the better shape (aligned AbsRel 0.216 vs 0.303), mostly outdoors. DA3METRIC underestimates distance by about 28% even when the field of view is right.
- **Knowing the true focal length matters most.** With the 60° guess on a 32° view, DA3 collapses (δ1 0.03, depths at 0.39×). Given the true focal length it recovers to δ1 0.31, on par with MoGe-3. This supports the EXIF idea in `docs/exif-geolocation.md`.
- **MoGe-3's field-of-view estimate is good outdoors but weak indoors on crops** (47° predicted for a true 32°). Passing the true field of view (`fov_x`) fixes crops but hurts full frames; see [MoGe-3 L given the true field of view](#moge-3-l-given-the-true-field-of-view-2026-12-07-spark1).
- **ViT-G adds nothing over ViT-L** and is 2.2× slower.
- **Harbour bridge (SOH sample):** DA3 puts it at 18.48 m with either focal length. MoGe-3 marks it invalid (no depth) rather than guessing.

## Scale vs structure failures (2026-12-07)

Re-scored from the saved per-frame rows above (`depth_eval.py --rescore`), with no new model runs. The definitions follow [arXiv 2611.20518](https://arxiv.org/abs/2611.20518):
- A frame **fails** when its metric δ1 is below 0.5.
- **Fixable by rescale:** a failed frame that passes (aligned δ1 ≥ 0.5) once rescaled by its own ground-truth scale. The paper reports 98.3% of failures pass after its scale correction.
- **Intact structure:** a failed frame whose rescaled shape is good (aligned δ1 ≥ 0.9). The paper reports 78.8%.
- **Structure failure:** aligned δ1 < 0.5, whether or not the metric depth passed.
- **Median \|log s\|:** the median absolute log of the scale ratio (0 = exact scale).

The rescale uses ground truth, so these figures measure recovery under a per-frame scale correction, not what a deployed method achieves. Our correction is the ratio of medians, median(gt) / median(pred); the paper uses the median of per-pixel ratios. Their numbers are close but not identical.

| Model | View | Fail | Fixable by rescale (share of failures) | Intact structure (share of failures) | Structure failure | Median \|log s\| |
|---|---|---|---|---|---|---|
| DA3METRIC-LARGE (60° guess) | full 60° | 0.951 | 0.787 (83%) | 0.494 (52%) | 0.172 | 0.386 |
| DA3METRIC-LARGE + true focal | full 60° | 0.942 | 0.779 (83%) | 0.486 (52%) | 0.172 | 0.367 |
| MoGe-3 ViT-L | full 60° | **0.453** | 0.373 (83%) | 0.250 (55%) | **0.126** | **0.177** |
| MoGe-3 ViT-G | full 60° | 0.490 | 0.409 (83%) | 0.283 (58%) | 0.127 | 0.188 |
| DA3METRIC-LARGE (60° guess) | crop 32° | 0.997 | 0.846 (85%) | 0.530 (53%) | 0.152 | 0.991 |
| DA3METRIC-LARGE + true focal | crop 32° | **0.751** | 0.608 (81%) | 0.355 (47%) | 0.152 | **0.295** |
| MoGe-3 ViT-L | crop 32° | 0.792 | 0.677 (85%) | 0.370 (47%) | 0.128 | 0.396 |
| MoGe-3 ViT-G | crop 32° | 0.774 | 0.650 (84%) | 0.376 (49%) | 0.132 | 0.388 |

Findings:
- **Scale is the largest error, but less dominant on DIODE than in the paper.** A per-frame scale fix recovers 81–85% of failures (paper: 98.3%). Only 47–58% of failures have intact structure (paper: 78.8%); the rest pass after rescaling but with mediocre shape.
- **Indoors it is almost only scale:** structure failures are 0.6–0.9% indoors for all models (full frames), while 56–92% of indoor frames fail on metric depth. Outdoors, 21–29% of frames also fail on structure.
- **The true focal length fixes DA3 on crops** (failures 0.997 → 0.751; median |log s| 0.99 → 0.30). On full frames, where the 60° guess was already right, DA3 still fails 94% of frames. Its scale ratio averages 0.73 (a ~27% underestimate), but not every failure is underestimation: of the 726 true-focal failures, 125 still fail after rescaling and 46 have a scale ratio ≥ 1.
- A known-length anchor (to-do L3) would address the scale part; the outdoor structure failures need a better model or a second view. MoGe-3 with the true field of view is measured in the next section: it helps on crops and hurts on full frames.

## MoGe-3 L given the true field of view (2026-12-07, spark1)

To-do L1: does passing the field of view to MoGe-3 (`fov_x`, which the demo does when an upload has EXIF) fix its scale? Run: `depth_eval.py --model moge3-l-gt-focal` on all 771 DIODE val frames, on spark1 (DGX Spark, GB10). The "true" FOV comes from the mean of DIODE's fx and fy, the same focal length as `da3-gt-focal`. That is 58.9° horizontal on full frames (fx alone gives 60.0°) and 31.5° on the centre crops (32.2°).

**Platform check:** spark1 reran the plain `moge3-l` baseline ([`depth-moge3-l-spark1.json`](results/depth-moge3-l-spark1.json)). Against gc1's saved rows, the per-frame scale ratio differs by a median of 0.015% (99th percentile 0.15%). Every failure and intact-structure rate matches exactly; 13 other summary values differ by at most 0.0004 (full-frame median \|log s\| is 0.1762 on spark1, 0.1766 on gc1). MoGe-3 L in fp32 took 0.75 s per frame on GB10 vs 0.16 s on the RTX PRO 6000.

| Model | View | AbsRel | δ1 | Scale | Fail | Fixable by rescale | Intact structure | Median \|log s\| | FOV used |
|---|---|---|---|---|---|---|---|---|---|
| MoGe-3 L, own FOV | full 60° | **0.332** | **0.529** | **0.911** | **0.453** | 0.373 | 0.250 | **0.177** | 53.9° (estimated) |
| MoGe-3 L + true FOV | full 60° | 0.349 | 0.351 | 0.837 | 0.697 | 0.599 | 0.355 | 0.247 | 58.9° (given) |
| DA3 + true focal | full 60° | 0.480 | 0.136 | 0.735 | 0.942 | 0.779 | 0.486 | 0.367 | 58.9° (given) |
| MoGe-3 L, own FOV | crop 32° | 0.454 | 0.247 | 0.748 | 0.792 | 0.677 | 0.370 | 0.396 | 40.3° (estimated) |
| MoGe-3 L + true FOV | crop 32° | **0.396** | **0.405** | **0.915** | **0.629** | 0.524 | 0.302 | **0.256** | 31.5° (given) |
| DA3 + true focal | crop 32° | 0.428 | 0.305 | 0.800 | 0.751 | 0.608 | 0.355 | 0.295 | 31.5° (given) |

Indoors on crops, the true FOV cuts MoGe-3 failures from 0.908 to 0.566 (δ1 0.108 → 0.432); outdoors only from 0.709 to 0.675.

Findings:
- **The true FOV helps when MoGe's own estimate is wrong.** On crops, MoGe guessed 40.3° for a 32.2° view (47° indoors). Given the right FOV, it becomes the best model on crops: scale 0.75 → 0.92, failures 0.79 → 0.63.
- **On full frames it hurts.** MoGe's own estimate (53.9°) is narrower than the truth, which lengthens its depths and hides a scale bias. Given ~59°, its scale falls from 0.91 to 0.84 and failures rise from 0.45 to 0.70. Passing fx's exact 60.0° would widen the FOV slightly more, so it would likely not help.
- **This contradicts the paper's everyday-scene result** (intrinsics cut MoGe-3 failures from 23.8% to 7.7%). DIODE is one dataset, with a camera whose fx and fy differ by 4.5%; the full-frame effect may be specific to it.
- **Scale bias remains either way:** even with the right FOV, MoGe-3 reads 8–16% short on DIODE. A known-length anchor (to-do L3) corrects that regardless of where the FOV comes from.
- **Demo behaviour is unchanged.** The demo keeps passing an EXIF FOV to MoGe: phone photos with EXIF are usually full frames, where this test saw a loss, but the evidence is one dataset against the paper's seven. Revisit if a second dataset agrees.

## VLMs on the DGX Spark (2026-12-08, spark1)

To-do L9. Same RefCOCO sample and demo prompt at 384 px as above, served by vLLM 0.31 on spark1 (GB10, 121 GB unified memory, `--gpu-memory-utilization` 0.4–0.5).

| Model | Acc. 384 px | Unparsed | Parsed acc. | Latency (median) | Demo request, DA3 + 3 targets |
|---|---|---|---|---|---|
| Molmo2-8B (bf16) | 0.890 | 4 | 0.908 | 1.87 s | 2.0 s (1 target) |
| `nvidia/Qwen3.6-35B-A3B-NVFP4` | 0.800 | 27 | **0.925** | **0.69 s** | **1.25–1.65 s** |

- **Molmo2-8B matches its gc1 result** (0.890 vs 0.895; 107 of 200 points identical). It is 3.6× slower than on the RTX PRO 6000 (0.52 s): a dense 8B bf16 model is limited by GB10's memory bandwidth.
- **Qwen3.6-35B-A3B-NVFP4 is the fastest model measured here.** It is a mixture-of-experts model with ~3B active parameters, in NVFP4, which GB10 runs natively. When it answers in a usable form it is the most accurate (0.925 parsed).
- **Format costs it more accuracy than grounding.** It often answers with a bare list `[{"label", "x", "y"}]` instead of `{"targets": [...]}`; `parse_vlm_targets` now accepts that (accuracy 0.35 → 0.80). Of the remaining 40 misses, 27 are still unparsed (x/y given as ranges, empty or nested `targets`, broken JSON) and 13 are parsed points outside the object's box.
- For spark1: Qwen3.6-35B-A3B-NVFP4 for speed, Molmo2-8B for accuracy (`VLM_MODELS` offers both in the dropdown).

Setup notes for spark1:
- FlashInfer JIT-compiles the NVFP4/FP8 GEMMs and the sampler. It needs a full CUDA toolkit: with the venv's pip nvcc wheels (13.5, newer than torch's 13.2 headers, and with no `lib64/libcudart.so`) every build failed. `eval/serve.sh` and `run-vlm.sh` now default `CUDA_HOME` to `/usr/local/cuda` when it exists (CUDA 13.0 on spark1).
- Molmo2 needs `--max-num-batched-tokens 16384`, as on Orin.

## Qwen 4 (2026-12-08, gc1)

`Qwen/Qwen4-35B-A3B-FP8` (Apache 2.0, released 2026-12-03; a mixture-of-experts model with 3B active parameters, 57B weights in total including a 20B n-gram embedding). Same RefCOCO sample, demo prompt and parser at 384 px, `--no-think`, one RTX PRO 6000 on gc1. vLLM 0.35.0 does not load it: it needs a main-branch build (here the wheel of commit `3a1f132`, `0.35.0rc1.dev570`; the recipe says 0.36). MTP speculative decoding and the NVFP4 KV cache from the vLLM recipe were left off, so the numbers compare with the runs above.

| Model (RTX PRO 6000) | Acc. 384 px | Unparsed | Parsed acc. | Latency (median / p90) | Demo request, DA3 + 3 targets |
|---|---|---|---|---|---|
| **`Qwen/Qwen4-35B-A3B-FP8`** | **0.900** | 5 | **0.923** | **0.32 / 0.39 s** | **0.55 s** |
| Molmo2-8B | 0.895 | 4 | 0.913 | 0.52 / 0.60 s | |
| `Qwen/Qwen3.6-27B-FP8` | 0.870 | 6 | 0.897 | 0.71 / 0.96 s | 1.73 s |

- **Ties the best accuracy at 384 px and is the fastest model measured here.** 0.900 vs Molmo2's 0.895 is one query in 200; the best rows overall are 0.905 (Qwen3.6-27B at 1024 px, or in its native box format). On the same GPU model it is ~1.6× faster than Molmo2. `parse_vlm_targets` got a point from 195 of 200 replies, all on the 0–1000 grid and with no thinking text (one of them, ref 42547, is a valid object followed by junk, which `raw_decode` ignores): the demo's `enable_thinking: false` turns thinking off. 190 replies used `{"targets": [...]}` and 10 a bare list (some inside a code fence); `parse_vlm_targets` already accepts both.
- **The Qwen3.6 format problem is gone.** Qwen3.6-35B-A3B (same size class, NVFP4 on spark1) lost 27 replies to format; Qwen 4 loses 5: four drop the opening quote of `"y"` (`y": 667`, invalid JSON) and one returns an empty list. 15 misses are parsed points outside the box.
- **End to end:** `tests/smoke.py` passed against it, and the Sydney request (opera house, harbour bridge, red buoy) placed all three targets in 3D in 0.55 s.
- Latencies are on the same GPU model but with a newer vLLM than the earlier gc1 rows (0.31), so the speed gap is partly the server version; the accuracy comparison is like for like.
- Memory: 36.5 GiB of weights on the GPU (measured); the vLLM recipe adds ~20 GB of host RAM for the n-gram table. Not run on spark1: per the recipe, GB10 needs driver 595+ for the vision encoder and an `fp8` KV cache, and spark1 has 580. Probably too large for the Orin's 61 GB next to DA3 (estimate, not tried).
- Not changed in the demo: `setup-vlm.sh` still pins vLLM 0.31.0. Making Qwen 4 the default needs a released vLLM that loads it, plus a retest on spark1.

## Target depth: patch median vs whole object (2026-12-08, spark1)

To-do L4: the demo reads a target's depth as the median of an 11×11 patch at the VLM point (`project_target_to_3d`). Near an edge, or on a thin object, the patch can pick up background depth. Test: `eval/target_depth_eval.py` on the saved RefCOCO points that hit their box (the 384 px demo runs). It compares the patch median with the median DA3 depth inside the object's COCO mask, both read through the demo's own depth path (`DemoRuntime.predict_depth`, sky masked; patch cut-off 0.15 m). The ratio is scale-free.

| VLM points | Hits scored | Median gap | Gap > 5% | Gap > 10% | Gap > 25% |
|---|---|---|---|---|---|
| Molmo2-8B | 179 | 2.5% | 20% | 8.9% | **0.6%** (1) |
| Qwen3.6-27B-FP8 | 174 | 2.0% | 26% | 14% | **8.0%** (14) |

Findings:
- **The typical target is fine:** half of all read-outs are within 2–2.5% of the whole-object median, well under the 8–30% model scale error.
- **Large gaps come from Qwen points that miss the object inside its box.** Examples: "person on left" reads 6.1× the object depth, "left kid" 6.8×, "hand closest" 2.4×; the point is on the background. Molmo2 had one such case (1.28×).
- **The mask median is not ground truth either:** for a large object (couch, car) the depth really varies across it, and gaps of 5–10% there are expected.
- **Decision for to-do L5 (SAM 3 masks):** worth it only to catch the Qwen misses. A point prompt on a background pixel would segment the background, so it would need a text prompt (the label). Not started; Molmo2 already avoids most of these cases.

## Field of view from the image, for DA3 (2026-12-08, spark1)

To-do L6: without EXIF, the demo gives DA3 a fixed 60° FOV, and DA3's metric depth scales with the focal length. Can a single-image calibration model do better? `eval/fov_eval.py` runs GeoCalib (code Apache-2.0, weights CC BY 4.0) and AnyCalib (`anycalib_pinhole`, Apache-2.0) on all 771 DIODE val frames, full and 32° centre crops. `depth_eval.py --model da3 --fov-from <results>` then reruns DA3 with each per-frame estimate. MoGe-3 L's own saved FOV estimates are the third source.

FOV error (true: 60.0° full, 32.2° crop):

| Estimator | Time per image | Full: mean predicted HFOV / median abs error | Crop: mean predicted HFOV / median abs error |
|---|---|---|---|
| GeoCalib | 0.10 s | 45.5° / 15.3° | 34.8° / 5.8° |
| AnyCalib | 0.06 s | 44.3° / 16.5° | 28.7° / 5.6° |
| MoGe-3 L | (with its depth) | 53.9° / 6.6° | 40.3° / 8.5° |

DA3 depth with each FOV source (all frames):

| DA3 FOV source | Full: fail / scale / median \|log s\| | Crop: fail / scale / median \|log s\| |
|---|---|---|
| 60° guess (demo today) | 0.951 / 0.72 / 0.386 | 0.997 / 0.39 / 0.991 |
| True focal | 0.942 / 0.73 / 0.367 | 0.751 / 0.80 / 0.296 |
| MoGe-3 L estimate | 0.745 / 0.82 / 0.273 | 0.896 / 0.64 / 0.509 |
| GeoCalib | 0.431 / 1.02 / 0.178 | 0.769 / 0.77 / 0.389 |
| **AnyCalib** | **0.337 / 1.03 / 0.144** | **0.602 / 0.90 / 0.248** |
| *MoGe-3 L depth, own FOV (for reference)* | *0.453 / 0.91 / 0.177* | *0.792 / 0.75 / 0.396* |

Findings:
- **All three estimators read DIODE's full frames as narrower than 60°.** On crops, GeoCalib and AnyCalib are within ~6° (median), better than MoGe-3 (8.5°, 47° indoors).
- **DA3 + AnyCalib has the lowest failure rate of every setup tested here**, below MoGe-3 L on both views and below DA3 with the true focal length.
- **Part of that is two errors cancelling.** DA3 reads ~27% short even with the true focal length; a narrower FOV means a longer focal length and longer depths. On full frames AnyCalib's 16° underestimate offsets DA3's bias. On crops the estimate is closer to the truth (median error 5.6°), and most of the gain over the 60° guess (failures 0.997 → 0.602) comes from that. But AnyCalib also beats the true focal length there (0.602 vs 0.751), which is only possible through the same cancellation: its mean estimate (28.7°) is narrower than the true 32.2°.
- **One dataset.** DIODE's camera and DA3's bias may not match everyday photos. Before switching the demo (to-do L7), check a second dataset; AnyCalib would be a new optional dependency (git install, like MoGe).

## CUDA graphs (2026-10-14)

`run-vlm.sh` used to pass `--enforce-eager`. With CUDA graphs on the RTX PRO 6000 server, Qwen3.6-27B (demo prompt, 384 px) kept its accuracy and got faster:

| Mode | Accuracy | Unparsed answers | Median latency |
|---|---|---|---|
| Eager (`vlm-qwen3.6-27b-384.json`) | 0.860 | 8 | 1.55 s |
| CUDA graphs (`vlm-qwen3.6-27b-graphs-384.json`) | 0.860 | 6 | **1.13 s** |

The full demo request (three targets, 77 output tokens) went from 3.85 to 2.85 s. vLLM's first start compiles kernels (166 s vs 55 s eager), and later starts take ~65 s. On a Jetson AGX Orin the gain was only 7.35 → 7.17 s per request, while startup doubled (110 → 221 s), so Orin keeps eager mode.

## FP8 weights (2026-10-14)

`Qwen/Qwen3.6-27B-FP8` on the RTX PRO 6000 server (CUDA graphs; vLLM picked native `CutlassFp8BlockScaledMMKernel`), demo prompt, 384 px:

| Weights | Accuracy | Unparsed answers | Median latency | Demo request (3 targets) |
|---|---|---|---|---|
| BF16 (`vlm-qwen3.6-27b-graphs-384.json`) | 0.860 | 6 | 1.13 s | 2.85 s |
| FP8 (`vlm-qwen3.6-27b-fp8-384.json`) | 0.870 | 6 | **0.72 s** | **1.73 s** |

No accuracy cost at this sample size (±4%), 31 GB of weights instead of 56 GB. On a Jetson AGX Orin (no native FP8) vLLM falls back to Marlin weight-only FP8: ~16 s per demo request, so Molmo2-8B is the better VLM there.

## Model choices in the current demo

1. **VLM:** Qwen3.6-27B follows the demo format more reliably; the demo already sends `enable_thinking: false`. FP8 is faster on Blackwell. Molmo2-8B has a dedicated prompt/parser path and is the tested choice on Orin. Configure endpoints explicitly; the setup default remains Qwen3-VL-8B.
2. **Depth:** MoGe-3 ViT-L is available on Linux/CUDA with `WITH_MOGE=1 ./setup.sh`; select it in the page or set `DEPTH_MODEL=moge3-l`. DA3 remains the default and the macOS path. ViT-G is also available but did not improve these aggregate accuracy scores.
3. **Field of view:** the demo uses EXIF focal length when available for either depth model. Passing the true FOV into MoGe helped on crops and hurt on full frames (DIODE only); see the section above. Without EXIF, DA3 gets 60°; AnyCalib's per-image estimate cut DA3's DIODE failures from 95% to 34% (full) and 99.7% to 60% (crops), partly by offsetting DA3's scale bias (section above).

## Caveats

- One depth dataset (DIODE), 200 RefCOCO samples, one run each. vLLM isn't fully deterministic even at temperature 0.
- RefCOCO asks for one referred object; the demo usually asks for several targets per prompt.
- The baseline tables use eager mode, one request at a time, on Blackwell GPUs. The CUDA-graph and FP8 sections state their different settings; current launch scripts default to CUDA graphs unless `ENFORCE_EAGER=1`.
- The native Qwen runs were re-scored from their stored raw answers after the parser learned the `"bbox"` key Qwen3-VL-32B uses. This is identical to re-running with the fixed parser.

## Reproduce (RTX PRO 6000 server)

Cache the model weights before using `eval/serve.sh` (it runs offline). These commands reproduce the eager baseline; omit `ENFORCE_EAGER=1` for the CUDA-graph comparison.

```bash
uv run eval/prepare_refcoco.py                    # 200 RefCOCO refs + their COCO images -> eval/data/
curl -O http://diode-dataset.s3.amazonaws.com/val.tar.gz && tar xzf val.tar.gz -C eval/data   # DIODE val
ENFORCE_EAGER=1 eval/serve.sh 0 8012 qwen3-vl-32b Qwen/Qwen3-VL-32B-Instruct
ENFORCE_EAGER=1 eval/serve.sh 1 8014 qwen3.6-27b Qwen/Qwen3.6-27B
ENFORCE_EAGER=1 eval/serve.sh 2 8013 molmo2-8b allenai/Molmo2-8B --max-num-batched-tokens 16384
.venv/bin/python eval/vlm_eval.py --url http://127.0.0.1:8014/v1 --model qwen3.6-27b --name qwen3.6-27b --no-think  # optionally add --prompt native and/or --max-dim 1024
.venv/bin/python eval/vlm_eval.py --url http://127.0.0.1:8013/v1 --model molmo2-8b --name molmo2-8b --kind molmo
eval/serve.sh 0 8014 qwen3.6-35b-a3b-nvfp4 nvidia/Qwen3.6-35B-A3B-NVFP4 --gpu-memory-utilization 0.5   # spark1
.venv/bin/python eval/vlm_eval.py --url http://127.0.0.1:8014/v1 --model qwen3.6-35b-a3b-nvfp4 --name qwen3.6-35b-a3b-nvfp4-spark1 --no-think
CUDA_VISIBLE_DEVICES=3 .venv/bin/python eval/depth_eval.py --model da3        # or da3-gt-focal
eval/serve.sh 1 8015 qwen4-35b-a3b-fp8 Qwen/Qwen4-35B-A3B-FP8   # gc1; .venv-vlm needs a vLLM main build (see the Qwen 4 section)
.venv/bin/python eval/vlm_eval.py --url http://127.0.0.1:8015/v1 --model qwen4-35b-a3b-fp8 --name qwen4-35b-a3b-fp8 --no-think
.venv/bin/python eval/target_depth_eval.py --points eval/results/vlm-molmo2-8b-384.json   # to-do L4, needs the RefCOCO sample
uv venv --python 3.12 eval/.venv-calib && uv pip install --python eval/.venv-calib --torch-backend auto "torch<2.15" torchvision huggingface_hub git+https://github.com/cvg/GeoCalib git+https://github.com/javrtg/AnyCalib
eval/.venv-calib/bin/python eval/fov_eval.py --model anycalib   # or geocalib; writes eval/results/fov-<model>.json
.venv/bin/python eval/depth_eval.py --model da3 --fov-from eval/results/fov-anycalib.json   # or a depth-moge3-l.json
.venv/bin/python eval/depth_eval.py --rescore eval/results/depth-da3.json   # recompute a saved summary, no GPU
uv venv --python 3.12 eval/.venv-moge && uv pip install --python eval/.venv-moge --torch-backend auto torch torchvision git+https://github.com/microsoft/MoGe.git
CUDA_VISIBLE_DEVICES=3 eval/.venv-moge/bin/python eval/depth_eval.py --model moge3-l   # or moge3-g
CUDA_VISIBLE_DEVICES=3 eval/.venv-moge/bin/python eval/depth_eval.py --model moge3-l-gt-focal   # MoGe-3 L given the true FOV
```

## Release 0.2.1 validation (2026-10-15)

Both gc1 (RTX PRO 6000 Blackwell) and Jetson AGX Orin 64 GB passed **16 unit tests**, **six API inference cases** and **three invalid requests**. The API run covered DA3, MoGe-3 L and G, each with and without the single-target prompt `locate the Sydney Opera House`. gc1 used Qwen3-VL-32B; Orin used Molmo2-8B with the [tested launch settings](../README.md#jetson-agx-orin-64-gb).

The smoke test verifies the advertised version/models, decoded image dimensions, a finite nonnegative float16 depth grid with valid pixels, the presence of prompted 2D/3D targets, finite 3D coordinates and 400 responses for invalid model names/image data. Run it against an already running demo and VLM:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/smoke.py --url http://127.0.0.1:8080
```

Orin's latest individual request times (the first MoGe calls include lazy model loading; DA3 loads at server startup):

| Depth model | No prompt, first call | Single-target prompt, warm model |
|---|---|---|
| DA3 | 1.331 s | 3.343 s |
| MoGe-3 L | 14.390 s | 4.249 s |
| MoGe-3 G | 42.724 s | 4.486 s |

These are single smoke measurements, not benchmark medians, and use a different prompt/configuration from the historical three-target timings in the root README. This release did not rerun the RefCOCO or DIODE accuracy benchmarks. A separate WebGL check confirmed that labels draw after Gaussian splats and remain visible from front and side views.

The committed [gc1 0.2.0](results/smoke-gc1-0.2.0.json) and [Orin 0.2.0](results/smoke-orin-0.2.0.json) records remain historical. The gc1 record also measures the grayscale preview optimization: median preview encoding fell from 10.334 to 7.527 ms and the PNG from 25,182 to 17,111 bytes, with identical valid-pixel values. Warm depth-only latency changed from 57.0 to 53.4 ms; prompted latency was effectively unchanged (1.5581 to 1.5531 s).

## Two-view localization and Gaussian fusion research (2026-10-15)

The [proposal](../docs/two-view-localization.md) combines calibrated two-view measurement with a required final output of **one fused Gaussian-splat scene**. It covers camera/GPS observability, height references, model choices, the bundled DA3 two-pose alignment failure, surface fusion, and the separate role of generative diffusion.

The [CPU experiment](two_view_localization.py) ran 150,000 synthetic trials and a calibrated Middlebury `Motorcycle-perfect` stereo pair. Its [saved results](results/two-view-localization.json) include parameters, input hashes and software versions. On the public pair, 75.34% of GT-valid pixels were accepted; accepted-point median 3D error was 0.74 cm and the 95th percentile was 11.90 cm. Thus the baseline misses the proposed 95% within 10 cm criterion. The scene's depth 5th–95th percentile was 2.22–4.66 m, so it also does not validate the requested 5–20 m range.

Run synthetic geometry without downloading data or starting services:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_two_view_localization.py' -v
.venv/bin/python eval/two_view_localization.py --output /tmp/two-view-synthetic.json
```

For the public pair, follow the proposal's [reproduction instructions](../docs/two-view-localization.md#reproduce). All 10 geometry tests passed and an independent rerun reproduced the combined JSON exactly.

Gaussian fusion, learned multi-view/stereo inference, generative completion and surveyed GPS/AGL accuracy have **not** been evaluated. Future fusion evaluation must report both metric error before/after splat refinement and rendering quality, including held-out views where available. Splat shape covariance and opacity must not be reported as position uncertainty or confidence; generated observations must retain synthetic provenance.
