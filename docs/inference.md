# Inference guide

[Back to Auto-6DPose](../README.md)

## Choosing a mode

Use **Standard** for per-camera estimates, camera registration and pose refinement. Choose **Fast** for lower latency on a single image or a calibrated rig of 2–8 cameras.

| Mode | Python | Command line | Result |
|---|---|---|---|
| Standard | `model.predict(obs)` | No mode flag | `mode="standard"` with `frames` and `components` |
| Fast | `model.predict(obs, fast=True)` | `--fast` | `mode="fast"` with top-level poses |

Both `python -m auto6d` and `python -m auto6d.batch` use Standard by default. Only Standard accepts the scene options `--calibration`, `--no-recheck` and `--no-polish`. The [shell launcher](../run.sh) accepts the same arguments as the single-process CLI. Both modes report `poses` and `score_order`. If the result contains no poses, `score_order` is empty.

Standard and the [BOP runner](../bop/README.md) share the [per-camera and static-scene solver](../auto6d/precision/solver.py) and the [rig solver](../auto6d/precision/rig) for known extrinsics. The optional benchmark adapter supplies prepared observations and handles task export. The SDK works independently of the `bop/` directory.

## Pose crop size

The pose network takes a square crop for each instance in each view. Choose **256, 384 (default), 512, 768 or 1024** pixels per side. Set a default when loading the model or override it for one prediction. Both modes report the effective value in `result["trace"]["crop_size"]`.

```python
from auto6d import Auto6DPose

model = Auto6DPose("model.pt", crop_size=512)
result = model.predict("demo/rgbd-2.json")                         # 512
large = model.predict("demo/rgbd-2.json", crop_size=768)
fast = model.predict("demo/rgb-1.json", fast=True, crop_size=256)
```

Both CLIs accept `--crop-size`. The batch runner recomputes cached predictions when the crop size changes.

```bash
python -m auto6d --crop-size 512 --input demo/rgbd-2.json --output poses-512.json
python -m auto6d --fast --crop-size 256 --input demo/rgb-1.json --output fast-256.json
python -m auto6d.batch --crop-size 512 --manifest observations.txt --output results-512.jsonl
```

Supply the original image, mask, depth and intrinsics. The loader uses the same crop window at every resolution and adjusts the intrinsics. Larger inputs use more GPU memory and compute, especially across multiple views. They can preserve detail when the source region has enough pixels. The CAD template size and internal refinement grids have their own settings.

## Fast for calibrated inputs

Each request in Fast runs the same 128-slot network once. For mask projection and reranking it keeps up to four candidates from one orientation. Fast limits **external** refinement to at most two candidates. If one candidate clearly leads in a single camera, the solver can refine it alone. The network's internal updates and acceptance test remain unchanged. For single-camera RGB, the optional DA3 correction is available through `rgb_weights`.

Inspect `trace.directions`, `trace.shortlisted` and `trace.refinement_limit` for the configured Fast limits. `trace.group_network_calls` counts actual pose-network requests across masks and associated groups. An image with several detections can require multiple requests.

For multiple views, supply the transform from each subsequent camera into camera 0. Read the top-level `poses` in `score_order`. Use Standard to estimate missing camera transforms or inspect independent per-view candidates. Both modes support the same crop sizes and coordinate units.

## Standard and camera registration

Run these commands with the checkpoint in the project directory. A C++17 compiler (`c++` or `CXX`) is used on first multi-camera edge refinement. Each input file is an independent scene. The example includes the same three cameras with and without extrinsics.

```bash
python examples/make_scene.py scene-demo
python -m auto6d --input scene-demo/unregistered.json --check --output scene-check.json
python -m auto6d --input scene-demo/scene.json scene-demo/unregistered.json --output scenes.jsonl
```

```python
from auto6d import Auto6DPose

model = Auto6DPose("model.pt", "cuda:0")
result = model.predict("scene-demo/unregistered.json", calibration="auto")
for component in result["components"]:
    print(component["reference"], component["views"], len(component["poses"]))
```

Use the observation JSON schema below. All views need intrinsics and must show one static arrangement. Keep the scene ID constant. In `auto` mode supply every non-reference `view_to_ref`, or omit all of them. Use `calibration="provided"` to require calibration, or `"estimate"` to recover motion from independent object estimates. For in-memory `Observation` inputs, all identity matrices mean unknown calibration in auto mode. Use provided mode for explicitly colocated cameras. The CLI equivalent is `--calibration`.

- `trace.kernel` identifies the solver for this call. Look under `frames[i].trace` for each independent camera. No detection yields an empty list. Scores are uncalibrated and can exceed one.
- A single RGB-D mask runs three image orientations at the requested crop size. Multiple independent mask streams are grouped by first appearance. Keep the primary stream first. Input groups supply independent votes under one verification and scoring policy. The solver can recover alternative pose modes on weak masks. A single mask returns its top pose in `poses`. All candidates stay in `frames[0].poses`.
- Single-camera RGB uses contour and texture checks. Supply `rgb_weights` in Python or `--rgb-weights` on the command line for the DA3METRIC-LARGE range estimator used by Classic RGB evaluation. The SDK also runs without DA3. Check `frames[i].trace.da3` and `range_estimator` for the active settings. The CAD scale prior uses matching synthetic trials when present. Explicit instance IDs constrain identity. Pass the original JSON path for access to unused catalog entries during CAD review. `recheck=False` or `--no-recheck` keeps the given labels.
- Calibrated rigs use physical camera transforms, candidate association, a joint network pass and verification from available depth and silhouettes. Each processing window includes the reference and up to seven additional views. A single object with two masks needs calibrated cameras for reliable joint inference.
- Static scenes without supplied extrinsics use independent estimates for registration. Consistent groups of at least three views can use global refinement. `polish=False` or `--no-polish` skips optional scene refinement. Incompatible or disconnected views stay in separate components when registration fails.
- Top-level `poses` are in camera 0. Components each have their own reference. Read `score_order` for ranking. The candidate array preserves the solver's native order. `trace.unregistered` lists unmatched views. `frames[i].poses` holds the independent estimates in camera i and optional `scene_poses` carries fused estimates there. `frames[i].view_to_ref` maps into the component reference. `--check` validates inputs without running inference.

## Input and output

A single input writes a JSON object. Multiple inputs write JSON Lines in input order and reuse the loaded network. Choose a new output file for each run.

A detection accepts a binary mask or a label image with `mask_id`. Use an uncompressed COCO RLE in `segmentation` instead of a file if the mask already lives in memory. The optional `instance` string denotes one physical copy, so use distinct strings for different copies of the same CAD. For in-memory inputs use `auto6d.Observation`, `View` and `Detection` from the [schema](../auto6d/schema.py).

The `models` field can also name a BOP model directory with `models_info.json` and `obj_XXXXXX.ply` meshes. Use the nominal CAD geometry. Distances in metadata and camera translations are in millimetres. Supply BOP discrete or continuous symmetries when available.

Paths are relative to the observation JSON. See the [example generator](../examples/make_example.py) for calibrated stereo data.

```json
{
  "models": {"0": {"mesh": "part.ply", "mesh_scale_mm": 1.0}},
  "views": [{
    "rgb": "image.png",
    "K": [[540, 0, 159.5], [0, 540, 119.5], [0, 0, 1]],
    "detections": [{"obj_id": 0, "mask": "mask.png", "score": 0.9}]
  }]
}
```

- Use undistorted images and matching intrinsics. Optional `depth` is optical-axis Z registered to RGB. Multiply by `depth_scale` to obtain millimetres.
- For calibrated observations, every subsequent view needs a 4×4 `view_to_ref` transform into the first camera, with translation in mm. For an unregistered scene, pass the JSON path directly to Standard. The `auto6d.load()` helper expects calibrated observations. Optional `instance` strings identify the same physical object across cameras. Otherwise the engine matches masks with the same candidate CAD ID. It filters depth outliers, backprojects valid mask pixels and shifts the observed surface toward the object center along the viewing ray, adding 13% of the CAD diameter to optical Z. It combines centers in the reference frame using depth confidence and checks reprojection in each view. A single reliable view can anchor the group. Conflicting centers are rejected. If no depth estimate is reliable, the engine triangulates the viewing rays.
- Each pose maps CAD points to the first camera via `X_ref = R @ X_cad + t`. Reshape the nine row-major values into a 3×3 rotation. Both points and translation use mm. Scores rank hypotheses and are uncalibrated. Several hypotheses may describe one instance.

## Batch inference

For independent observations or scenes, put one JSON path per line in `observations.txt`. Paths are relative to that file. Use a dedicated working directory and run the same command to resume interrupted work.

```bash
python -m auto6d.batch --devices 0,1 --manifest observations.txt --work-dir pose-parts --output batch.jsonl
python -m auto6d.batch --fast --devices 0,1 --manifest calibrated.txt --work-dir fast-parts --output fast.jsonl
```

Each input is a separate scene. Changing the mode, crop size, graph settings, registration settings or refinement settings invalidates cached batch predictions. To register multiple views together, list them under `views` in a single JSON file.

## Implementation

Both modes load the [same model weights](../README.md#weights) with 853,505,529 parameters. [Engine](../auto6d/engine.py) handles association, inference and scene selection. [Network construction](../auto6d/model.py) binds the inference checkpoint to the shared modules. [Matching](../pose6d/matching.py), [pose generation](../tools/pose_proposals.py), [ranking](../tools/pose_ranker.py) and [precision updates](../tools/precision_refinement.py) form a single network pass. Each pass has 128 slots. The engine can run multiple passes and return a variable number of poses. Optional DA3 monocular enhancement requires separate weights and dependencies and is disabled by default.

This model uses Meta's DINOv3. The bundled DINOv3 source and associated materials are covered by the [DINOv3 License](../.deps_dino/LICENSE.md). Acknowledge DINOv3 in research publications.

### Adaptive CUDA replay

Standard and Fast enable CUDA graph replay by default for the pose network on RGB and RGB-D inputs at **256, 384, 512, 768 and 1024**. The default crop size is 384.

Both modes can replay single-camera network requests and joint network requests from calibrated rigs. Standard can also replay the independent camera passes it uses to register a static scene. The number and layout of cameras can produce different graph signatures. Association, registration, geometric verification and postprocessing remain separate steps. End-to-end speedup depends on their share of the work.

Reuse one model instance for a sequence of inputs. The SDK can begin preparing graphs once it has seen four mask requests. Each new input signature needs its own warm-up and capture. Capture costs time and GPU memory, so an isolated call may see no speedup. The first capture compares the network tensors with an ordinary FP32 pass and returns that reference. The internal runner repeats the check every 64 replays and falls back to ordinary inference if a comparison fails.

Each model instance keeps up to **12 signatures** by default. Shapes, strides, data types and devices contribute to the cache key. One crop size can need several entries, for example when a rotated crop has different strides. Entries are created on demand. Switching back to an evicted signature requires another capture. The least recently used entry is evicted first. A larger cache can reduce rebuilds when switching sizes and consumes more memory as it fills.

```python
from pathlib import Path
from auto6d import Auto6DPose

model = Auto6DPose("model.pt", graph_cache_size=12)
last_replays = 0
for path in Path("observations.txt").read_text().splitlines():
    if not path.strip():
        continue
    result = model.predict(path.strip(), fast=True, crop_size=768)
    trace = result["trace"]
    replays = trace.get("graph_totals", {}).get("replays", 0)
    print(path, replays - last_replays)
    last_replays = replays
model.clear_cache()
```

The example uses a manifest of single images or calibrated observations. In both modes, `trace.graph_enabled` describes the graph runner. Check the change in `trace.graph_totals.replays` across successive calls on the same instance to count actual replays. Counters are cumulative and may be absent before warm-up. `trace.graph_cache_entries` gives the number of cached signatures, and `trace.graph_cache_size` gives the limit.

Use a positive integer for `graph_cache_size`. This limit counts graph signatures per worker. The separate `cache_mib` option limits retained CAD storage in MiB. `model.clear_cache()` releases both caches and resets graph warm-up. Set `precision_graph=False` to disable SDK graph replay alone, or `optimize=False` to disable both. An external runtime installed by a benchmark takes precedence over the SDK's private runner.

Both commands accept the same graph settings. Each batch worker has its own model and caches.

```bash
python -m auto6d --fast --crop-size 768 --graph-cache-size 8 --input demo/rgbd-1.json --output fast-768.json
python -m auto6d.batch --no-precision-graph --manifest observations.txt --output without-graphs.jsonl
```

`--no-precision-graph` keeps the CAD cache available. `--no-optimize` disables both. The batch runner recomputes predictions after a graph setting changes, even when the decoded observations are identical.

For one-camera passes with 128 hypotheses, the refinement and verification blocks select a CUDA graph from a fixed set of capacities using the visible surface rows. All attention keys, scores, ranks, three refinement rounds and crop orientations are retained. Each smaller layout checks its first output against the original FP32 computation and returns the reference on that call. A mismatch disables the layout.
