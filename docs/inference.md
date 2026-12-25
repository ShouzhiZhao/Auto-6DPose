# Inference guide

[Back to Auto-6DPose](../README.md)

## High-precision mode

![Standard and high-precision paths through the shared pose network](../assets/inference_modes.png)

Use `model.predict_high_precision(observation)` or `--high-precision` for extra refinement. Both modes accept the same calibrated observation. Standard mode uses `model.predict(observation)` or the CLI without a mode flag. For a static scene, high-precision mode can also recover missing camera transforms. The output includes `mode="high_precision"`.

Run these commands with the checkpoint in the project directory. A C++17 compiler (`c++` or `CXX`) is used on first multi-camera edge refinement. Each input file is an independent scene. The example includes the same three cameras with and without extrinsics.

```bash
python examples/make_scene.py scene-demo
python -m auto6d --high-precision --input scene-demo/unregistered.json --check --output scene-check.json
python -m auto6d --high-precision --input scene-demo/scene.json scene-demo/unregistered.json --output scenes.jsonl
```

```python
from auto6d import Auto6DPose

model = Auto6DPose("model.pt", "cuda:0")
result = model.predict_high_precision("scene-demo/unregistered.json", calibration="auto")
for component in result["components"]:
    print(component["reference"], component["views"], len(component["poses"]))
```

Use the observation JSON schema below. All views need intrinsics and must show one static arrangement. Keep the scene ID constant. In `auto` mode supply every non-reference `view_to_ref`, or omit all of them. Use `calibration="provided"` to require calibration, or `"estimate"` to recover motion from independent object estimates. For in-memory `Observation` inputs, all identity matrices mean unknown calibration in auto mode. Use provided mode for explicitly colocated cameras. The CLI equivalent is `--calibration`.

* When compatible synthetic CAD trials are available, the scene processor applies a catalog scale correction. Scene processing fits RGB contours, checks available CAD texture, and re-runs the pose network for promising alternate labels on uncertain single-source masks. It loads the provided candidate catalog. Use `recheck=False` or `--no-recheck` to preserve labels. Explicit instance IDs are preserved during label checks. Pass the JSON path directly to keep unused candidate models available.
* Camera registration needs multiple consistent landmarks. Connected RGB groups of at least three equal-resolution views with sufficient tracks can use joint silhouette fitting, scale correction and symmetry-aware voting. Estimated rigs can also use SIFT correspondences. Known camera transforms stay fixed. Joint network calls use the reference and up to seven additional views per window. Use `polish=False` or `--no-polish` to skip the extra multi-view fitting.
* Top-level `poses` are in camera 0. Each entry of `components` has a separate reference camera and a ranked pose list. Never combine independent components without an additional transform. `trace.unregistered` lists views left in single-camera coordinates. `frames[i].poses` are independent estimates in camera i. Optional `scene_poses` are the fused estimates in that same camera. `frames[i].view_to_ref` maps into its component reference. `--check` validates inputs without running registration.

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
- For `predict()`, every subsequent view needs a 4×4 `view_to_ref` transform into the first camera, with translation in mm. Optional `instance` strings identify the same physical object across cameras. Otherwise the engine attempts association.
- Each pose maps CAD points to the first camera via `X_ref = R @ X_cad + t`. Reshape the nine row-major values into a 3×3 rotation. Both points and translation use mm. Scores rank hypotheses and are uncalibrated. Several hypotheses may describe one instance.

## Batch inference

For independent calibrated observations, put one JSON path per line in `observations.txt`. Paths are relative to that file. Use a dedicated working directory and run the same command to resume interrupted work.

```bash
python -m auto6d.batch --devices 0,1 --manifest observations.txt --work-dir pose-parts --output batch.jsonl
```

The high-precision CLI treats each input as a separate static scene. To register multiple views together, list them under `views` in a single JSON file.

## Implementation

The release uses V11Xtra step 70,200 with 853,505,529 parameters. [Engine](../auto6d/engine.py) handles association, inference and scene selection. [Network construction](../infer_pose.py) binds the inference checkpoint to the shared modules. [Matching](../pose6d/v11f_match.py), [pose generation](../tools/v11f_dual128_pose.py), [ranking](../tools/v11s_neural.py) and [precision updates](../tools/v11t_precision.py) implement the diagram. Each pass has 128 slots. The engine can run multiple passes and return a variable number of poses. Optional DA3 monocular enhancement requires separate weights and dependencies and is disabled by default.

This model uses Meta's DINOv3. The bundled DINOv3 source and associated materials are covered by the [DINOv3 License](../.deps_dino/LICENSE.md). Acknowledge DINOv3 in research publications.
