<p align="center">
  <a href="#teaser"><img src="assets/banner.svg" width="100%" alt="Dexmal × Guanghua School of Management, Peking University — LINEMOD drill projected into three camera frames"></a>
</p>

<h1 align="center">Auto-6DPose</h1>

<h3 align="center">Zero-Shot Object Pose Estimation across Views and Modalities</h3>

<p align="center">Shouzhi Zhao &nbsp;·&nbsp; Cong Wang &nbsp;·&nbsp; Haoqiang Fan</p>

<p align="center">
  An industry–academic collaboration between <a href="https://www.dexmal.com/"><strong>Dexmal</strong></a> and <a href="https://www.gsm.pku.edu.cn/"><strong>Peking University’s Guanghua School of Management</strong></a>.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.43193"><img src="assets/paper-link.svg" width="88" alt="Read the paper on arXiv"></a>
  <a href="https://huggingface.co/zhaoshouzhi/Auto-6DPose"><img src="assets/weights-link.svg" width="101" alt="Model weights on Hugging Face"></a>
  <a href="#architecture"><img src="assets/architecture-link.svg" width="126" alt="Architecture"></a>
  <a href="#bop-results"><img src="assets/results-link.svg" width="120" alt="BOP results"></a>
  <a href="#quick-start"><img src="assets/start-link.svg" width="114" alt="Quick start"></a>
</p>

**Auto-6DPose** estimates where an object is and how it is oriented, given its CAD model, camera intrinsics and a visible instance mask. A single checkpoint works with **RGB, grayscale and RGB-D**. For a new object, supply its mesh and a candidate ID without training a new model.

<a name="teaser"></a>

https://github.com/user-attachments/assets/043f0352-6d95-4cc5-b190-5e91c100e382

**Standard runs by default.** Use **Fast** for lower latency on single images or calibrated camera rigs. Both modes use the same weights. The [inference guide](docs/inference.md) covers inputs, outputs and acceleration. The SDK also works without the optional `bop/` directory.

<a name="capabilities"></a>
<h2><img src="assets/capabilities.svg" width="32" alt="">Capabilities</h2>

| Input | Standard · `model.predict(obs)` | Fast · `model.predict(obs, fast=True)` |
| :--- | :--- | :--- |
| Single image | Searches three crop orientations for RGB-D. Refines RGB-only poses using contours and available texture. | Uses one crop orientation for RGB or RGB-D. |
| Calibrated cameras | Produces independent estimates and verifies joint proposals with fixed extrinsics. | Associates masks across 2–8 cameras and returns poses in camera 0. |
| Static scene without extrinsics | Estimates camera motion from shared objects and keeps unregistered views in separate coordinate frames. | Requires supplied camera transforms for multiple views. |

For calibrated cameras, [mask association](auto6d/association.py) uses registered depth to estimate 3D object centers in the reference camera. It triangulates mask rays only when no view in a candidate group has reliable depth.

Both modes require **upstream masks and candidate CAD IDs**. Automatic registration needs multiple consistent landmarks. A single isolated object is insufficient.

<img src="assets/showcase.jpg" width="100%" alt="Auto-6DPose predictions on ten BOP datasets">

<a name="architecture"></a>
<h2><img src="assets/architecture.svg" width="32" alt="">Architecture</h2>

<img src="assets/architecture.png" width="100%" alt="Auto-6DPose network architecture and Standard and Fast inference on a calibrated camera rig">

Both modes use the same four stages for each network pass.

1. **Encode.** A shared DINOv3 ViT-L/16 processes the masked image and twelve CAD renders. Template features augment 4,096 sampled surface points.
2. **Match.** Four rounds of [bidirectional attention](pose6d/matching.py) connect 512 surface anchors to image features. Each anchor retains up to eight candidate locations per view.
3. **Propose.** The [pose solver](tools/pose_proposals.py) combines 64 learned queries with 64 geometric groups. These 128 slots represent alternative poses for one object.
4. **Refine and select.** After three render-and-refine iterations, the network ranks valid hypotheses. Up to four undergo six weighted updates. A [per-pose acceptance test](tools/precision_refinement.py) keeps the previous pose when the update lacks support.

For a calibrated rig, **Standard** estimates each camera’s poses independently and verifies joint hypotheses with the [rig solver](auto6d/precision/rig). **Fast** associates masks first and uses one crop orientation per mask or associated group. Both modes return poses in camera 0. See [Choosing a mode](docs/inference.md#choosing-a-mode).

<a name="bop-results"></a>
<h2><img src="assets/results.svg" width="32" alt="">BOP leaderboards</h2>

On **BOP-Classic-Core**, our [multi-view RGB-D submission](https://bop.felk.cvut.cz/method_info/2116/) with multiple 2D detectors achieved **92.2% detection AP** and **89.4% localization AR** across seven datasets. [Reproduce the results](#reproducing-bop-results).

<img src="assets/leaderboards.svg" width="100%" alt="Top five methods by AP for four Classic-Core configurations and RGB-D Industrial detection. Auto-6DPose ranks second with 81.4% mean AP across three Industrial submissions.">

[Classic-Core detection](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/) &nbsp;·&nbsp; [Classic-Core localization](https://bop.felk.cvut.cz/leaderboards/pose-estimation-unseen-bop23/bop-classic-core/) &nbsp;·&nbsp; [Industrial detection](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/)

These comparisons combine [Auto-6DPose submissions](https://bop.felk.cvut.cz/profile/1819/) with public BOP results as of 27 December 2026. **Default** and **Multi 2D** describe our detection inputs. Each Classic-Core table includes only the Auto-6DPose runs for the stated detector setting. We compare against methods using the same input modality. For Default RGB-D, we also require those methods to report default detections explicitly.

<details>
<summary><strong>Per-dataset scores and method links</strong></summary>

SV denotes single-view and MV denotes multi-view. Ranks use detection AP, with ties at three decimal places. AR measures localization recall for the same method on Classic-Core. Dataset columns show AP. Classic-Core scores follow the official BOP leaderboards. For Industrial, we report **81.4% AP**, the mean of our [IPD](https://bop.felk.cvut.cz/sub_info/57574/), [XYZ-IBD](https://bop.felk.cvut.cz/sub_info/57576/) and [ITODD-MV](https://bop.felk.cvut.cz/sub_info/57575/) submissions. The [BOP Industrial leaderboard](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/) shows **83.2% AP** because it lists 0.879 for ITODD-MV, matching our Classic-Core ITODD score. The ITODD-MV submission reports 0.826. Both calculations place Auto-6DPose second among RGB-D methods.

#### BOP-Classic-Core · Default RGB

| Rank | Method | AP | AR | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **[Auto-6DPose (MV)](https://bop.felk.cvut.cz/method_info/2122/)** | **0.726** | **0.724** | **0.719** | **0.869** | **0.721** | **0.565** | **0.480** | **0.916** | **0.811** |
| 2 | [Metric6D (SV)](https://bop.felk.cvut.cz/method_info/2077/) | 0.722 | 0.722 | 0.731 | 0.739 | 0.851 | 0.612 | 0.575 | 0.840 | 0.704 |
| 3 | [3PTv2](https://bop.felk.cvut.cz/method_info/1778/) | 0.702 | — | 0.664 | 0.684 | 0.780 | 0.493 | 0.860 | 0.772 | 0.661 |
| 4 | [3PT-Pose](https://bop.felk.cvut.cz/method_info/1229/) | 0.689 | — | 0.642 | 0.775 | 0.718 | 0.371 | 0.844 | 0.796 | 0.675 |
| 5 | [Co-op (F3DT2D, 5 Hypo)](https://bop.felk.cvut.cz/method_info/773/) | 0.606 | 0.682 | 0.637 | 0.616 | 0.658 | 0.467 | 0.504 | 0.732 | 0.626 |

#### BOP-Classic-Core · Default RGB-D

| Rank | Method | AP | AR | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **[Auto-6DPose (MV)](https://bop.felk.cvut.cz/method_info/2121/)** | **0.885** | **0.864** | **0.842** | **0.913** | **0.946** | **0.822** | **0.731** | **0.973** | **0.970** |
| 2 | [FRTPose-WAPR.v2](https://bop.felk.cvut.cz/method_info/1155/) | 0.849 | 0.837 | 0.807 | 0.830 | 0.978 | 0.733 | 0.790 | 0.889 | 0.918 |
| 3 | [FRTPose-WAPR](https://bop.felk.cvut.cz/method_info/1055/) | 0.843 | 0.834 | 0.797 | 0.826 | 0.978 | 0.721 | 0.782 | 0.883 | 0.918 |
| 4 | [WAPR.v2](https://bop.felk.cvut.cz/method_info/1204/) | 0.833 | 0.824 | 0.788 | 0.829 | 0.957 | 0.709 | 0.776 | 0.863 | 0.911 |
| 5 | [FRTPose.v1](https://bop.felk.cvut.cz/method_info/793/) | 0.818 | 0.818 | 0.793 | 0.769 | 0.946 | 0.712 | 0.770 | 0.875 | 0.861 |

#### BOP-Classic-Core · Multi 2D RGB

| Rank | Method | AP | AR | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **[Auto-6DPose (MV)](https://bop.felk.cvut.cz/method_info/2117/)** | **0.801** | **0.781** | **0.771** | **0.938** | **0.801** | **0.726** | **0.618** | **0.928** | **0.828** |
| 2 | **[Auto-6DPose (SV)](https://bop.felk.cvut.cz/method_info/2119/)** | **0.723** | **0.711** | **0.689** | **0.821** | **0.802** | **0.519** | **0.617** | **0.813** | **0.801** |
| 3 | [Metric6D (SV)](https://bop.felk.cvut.cz/method_info/2077/) | 0.722 | 0.722 | 0.731 | 0.739 | 0.851 | 0.612 | 0.575 | 0.840 | 0.704 |
| 4 | [3PTv2](https://bop.felk.cvut.cz/method_info/1778/) | 0.702 | — | 0.664 | 0.684 | 0.780 | 0.493 | 0.860 | 0.772 | 0.661 |
| 5 | [3PT-Pose](https://bop.felk.cvut.cz/method_info/1229/) | 0.689 | — | 0.642 | 0.775 | 0.718 | 0.371 | 0.844 | 0.796 | 0.675 |

#### BOP-Classic-Core · Multi 2D RGB-D

| Rank | Method | AP | AR | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **[Auto-6DPose (MV)](https://bop.felk.cvut.cz/method_info/2116/)** | **0.922** | **0.894** | **0.861** | **0.935** | **0.988** | **0.848** | **0.879** | **0.975** | **0.972** |
| 2 | [PoseLoop-Zero-MV](https://bop.felk.cvut.cz/method_info/2115/) | 0.910 | 0.883 | 0.841 | 0.962 | 0.982 | 0.848 | 0.802 | 0.983 | 0.950 |
| 3 | **[Auto-6DPose (SV)](https://bop.felk.cvut.cz/method_info/2113/)** | **0.872** | **0.855** | **0.824** | **0.862** | **0.988** | **0.741** | **0.872** | **0.891** | **0.925** |
| 4 | [CIPE-6D++](https://bop.felk.cvut.cz/method_info/1974/) | 0.860 | 0.852 | 0.809 | 0.837 | 0.982 | 0.765 | 0.823 | 0.894 | 0.908 |
| 5 | [FRTPose-WAPR.v2](https://bop.felk.cvut.cz/method_info/1164/) | 0.856 | 0.844 | 0.820 | 0.831 | 0.978 | 0.759 | 0.790 | 0.896 | 0.918 |

#### BOP-Industrial · RGB-D detection

| Rank | Method | AP | IPD | XYZ-IBD | ITODD-MV |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | [FRTPose-WAPR.v2 (MV)](https://bop.felk.cvut.cz/method_info/1157/) | 0.834 | 0.926 | 0.744 | 0.831 |
| 2 | **[Auto-6DPose (MV)](https://bop.felk.cvut.cz/method_info/2116/)** | **0.814** | **0.893** | **0.724** | **0.826** |
| 3 | [FRTPose-WAPR (MV)](https://bop.felk.cvut.cz/method_info/1062/) | 0.792 | 0.918 | 0.678 | 0.782 |
| 4 | [FRTPose-WAPR.v2 (Default, SV)](https://bop.felk.cvut.cz/method_info/1155/) | 0.714 | 0.608 | 0.744 | 0.790 |
| 5 | [FRTPose-WAPR (Default, SV)](https://bop.felk.cvut.cz/method_info/1055/) | 0.680 | 0.583 | 0.674 | 0.782 |

</details>

### Reproducing BOP results

The [BOP reproduction guide](bop/README.md) covers all reported configurations. For a single-dataset check, [rescore the published LM-O predictions](bop/README.md#published-predictions) or [prepare the inputs](bop/README.md#setup) and run multi-view RGB-D inference from fixed 2D detections.

```bash
export RUN="$PWD/lmo-run"
python -m bop --root "$DATA" --detectors "$INPUTS" --weights model.pt \
    --datasets lmo --views multi --source multi --mode rgbd --task both \
    --recovery off --work "$CACHE" --output "$RUN"
```

[Score both tasks](bop/README.md#scoring-lm-o) from `lmo-run/`. Five Classic datasets have public test labels. The [seven-dataset average](bop/README.md#classic-core-averages) includes HB and ITODD, which require server evaluation.

<a name="quick-start"></a>
<h2><img src="assets/start.svg" width="32" alt="">Quick start</h2>

Use Linux, Python 3.10–3.12, CUDA-enabled PyTorch, matching Triton and a CUDA toolkit with `nvcc` on `PATH`. Multi-camera edge refinement also uses a C++17 compiler. Run the commands from the SDK directory.

<a name="weights"></a>

### Model weights

[Download `model.pt` (3.41 GB)](https://huggingface.co/zhaoshouzhi/Auto-6DPose/resolve/main/model.pt?download=true) from Hugging Face and place it next to [MODEL.json](MODEL.json) in the SDK root. The full ZIP already includes this file. Keep the bundled `.deps_dino` directory in place. Standard and Fast use the same checkpoint.

Verify the model file against the SHA-256 digest in the SDK manifest.

```bash
python -c 'import json; print(json.load(open("MODEL.json"))["sha256"], " model.pt")' | sha256sum -c -
```

### Run inference

Run the stereo example in Standard and Fast modes.

```bash
python -m pip install -r requirements.txt
python examples/make_scene.py demo
python -m auto6d --input demo/rgbd-2.json --output poses.json
python -m auto6d --fast --input demo/rgbd-2.json --output fast.json
```

The [run.sh](run.sh) launcher sets up the SDK environment and accepts the same arguments. For example, run `bash run.sh --fast --input demo/rgb-1.json --output fast-rgb.json`.

Set the [pose crop size](docs/inference.md#pose-crop-size) with `--crop-size 512` or `model.predict(observation, crop_size=512)`. Both modes support 256, 384 (default), 512, 768 and 1024 pixels per side.

Standard and Fast enable [CUDA graph replay](docs/inference.md#adaptive-cuda-replay) by default at all five sizes for RGB and RGB-D pose inference. Reuse one model instance for repeated requests. Each instance retains up to 12 graph signatures shared by single-camera and calibrated multi-camera network requests. Set `--graph-cache-size N` to adjust this limit, or `--no-precision-graph` to disable graph replay while keeping the CAD cache.

The first command that runs inference compiles the CUDA rasterizer. The example generator creates both a stereo pair and a three-camera scene. Use a fresh output filename on each run.

<details>
<summary><strong>Compare both modes on the same input</strong></summary>

```python
from auto6d import Auto6DPose

model = Auto6DPose("model.pt", "cuda:0")
result = model.predict("demo/rgbd-2.json")
for i in result["score_order"]:
    pose = result["poses"][i]
    print(pose["obj_id"], pose["score"], pose["R"], pose["t"])

fast = model.predict("demo/rgbd-2.json", fast=True)
print(result["mode"], fast["mode"])

# Estimate missing camera transforms for a static scene.
scene = model.predict("demo/unregistered.json")
for group in scene["components"]:
    print(group["reference"], group["views"], len(group["poses"]))
```

Each pose maps CAD points into the reference camera via `X_ref = R @ X_cad + t`. Reshape `R` into a 3 × 3 row-major matrix. Coordinates and translations use millimetres. Scores order the hypotheses and are uncalibrated.

</details>

<details>
<summary><strong>Bring your own CAD, image and mask</strong></summary>

Paths are relative to the observation JSON. Use an undistorted image, its matching intrinsics and a mask in the same pixel grid.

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

For RGB-D, add `depth` and `depth_scale` to the view. For a calibrated rig, include a 4 × 4 `view_to_ref` matrix for each camera after the first. For automatic registration, omit the extrinsics and pass the scene to `predict()`.

</details>

<h2><img src="assets/guide.svg" width="32" alt="">Guides</h2>

- [Input format and coordinate conventions](docs/inference.md#input-and-output)
- [Localization from sealed Detection tables](bop/README.md#localization-from-sealed-detection-tables)
- [Choosing Standard or Fast](docs/inference.md#choosing-a-mode) · [Camera registration](docs/inference.md#standard-and-camera-registration)
- [Multi-GPU batch inference](docs/inference.md#batch-inference)
- [Checkpoint metadata](MODEL.json) and [network construction](auto6d/model.py)

<a name="citation"></a>
<h2><img src="assets/cite.svg" width="32" alt="">Citation</h2>

```bibtex
@misc{zhao2026auto6dpose,
  title         = {{Auto-6DPose}: Zero-Shot Object Pose Estimation across Views and Modalities},
  author        = {Zhao, Shouzhi and Wang, Cong and Fan, Haoqiang},
  year          = {2026},
  eprint        = {2612.43193},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.43193}
}
```

## License

This repository is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Bundled DINOv3 materials remain subject to the [DINOv3 License](.deps_dino/LICENSE.md).

## Acknowledgments

The banner uses [LINEMOD](https://bop.felk.cvut.cz/datasets/) data from Hinterstoisser et al., ACCV 2012. The model uses Meta’s DINOv3.

<p align="center">
  <a href="https://arxiv.org/abs/2612.43193">Paper</a> &nbsp;·&nbsp;
  <a href="#capabilities">Capabilities</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#bop-results">BOP</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#citation">Cite</a>
</p>
