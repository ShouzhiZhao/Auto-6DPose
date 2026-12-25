<p align="center">
  <a href="#teaser"><img src="assets/banner.svg" width="100%" alt="Dexmal × Guanghua School of Management, Peking University — LINEMOD drill projected into three camera frames"></a>
</p>

<h1 align="center">Auto-6DPose</h1>
<h3 align="center">Zero-Shot 6D Object Pose Estimation</h3>

<p align="center">Shouzhi Zhao &nbsp;·&nbsp; Cong Wang &nbsp;·&nbsp; Haoqiang Fan</p>

<p align="center">
  An industry–academic collaboration between <a href="https://www.dexmal.com/"><strong>Dexmal</strong></a> and <a href="https://www.gsm.pku.edu.cn/"><strong>Peking University’s Guanghua School of Management</strong></a>.
</p>

<p align="center">
  <a href="#teaser"><img src="assets/video-link.svg" width="82" alt="Video"></a>
  <a href="https://huggingface.co/zhaoshouzhi/Auto-6DPose/resolve/main/model.pt?download=true"><img src="assets/weights-link.svg" width="101" alt="Download weights from Hugging Face"></a>
  <a href="#architecture"><img src="assets/architecture-link.svg" width="126" alt="Architecture"></a>
  <a href="#bop-results"><img src="assets/results-link.svg" width="120" alt="BOP results"></a>
  <a href="#quick-start"><img src="assets/start-link.svg" width="114" alt="Quick start"></a>
</p>

**Auto-6DPose** estimates where an object is and how it is oriented, given its CAD model, camera intrinsics and a visible instance mask. A single checkpoint works with **RGB, grayscale and RGB-D**. For a new object, supply its mesh and a candidate ID without training a new model.

<a name="teaser"></a>

https://github.com/user-attachments/assets/b6672fc9-f197-4374-80ca-04228bcc28d1







Choose **standard** or **high-precision** inference for the same image or calibrated rig. Both modes use the same weights. High-precision mode spends more time checking candidate identities and refining poses. The gain depends on the available image and geometric evidence.

<a name="capabilities"></a>
<h2><img src="assets/capabilities.svg" width="32" alt="">Capabilities</h2>

| Input | Standard · `predict()` | High precision · `predict_high_precision()` |
| :--- | :--- | :--- |
| Single image | Estimates and ranks poses from RGB or RGB-D. | Checks weak CAD labels and refines RGB-only poses using contours and available texture. |
| Calibrated cameras | Associates masks and jointly estimates poses in 2–8 views. | Combines per-view estimates with joint predictions, keeps extrinsics fixed and checks contours across views. |
| Static scene without extrinsics | Requires supplied camera transforms for multiple views. | Estimates camera motion from shared objects and keeps unregistered views in separate coordinate frames. |

Both modes require **upstream masks and candidate CAD IDs**. Automatic registration needs multiple consistent landmarks. A single isolated object is insufficient.

<img src="assets/showcase.jpg" width="100%" alt="Auto-6DPose predictions on ten BOP datasets">

<a name="architecture"></a>
<h2><img src="assets/architecture.svg" width="32" alt="">How it works</h2>

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Shared DINOv3 encoding, bidirectional image and CAD matching, two pose proposal branches, verification, gated refinement and the standard and high-precision inference paths">
</p>

Panels (a)–(d) follow one forward pass on the [LINEMOD](https://bop.felk.cvut.cz/datasets/) drill. The colored lines connect CAD surface points to predicted image locations. The first candidate passed the final refinement check. The other three kept their pre-update poses. The green box shows the top-ranked pose projected into the camera.

1. **Encode.** A shared DINOv3 ViT-L/16 processes the masked image and twelve CAD renders. Template features augment 4,096 sampled surface points.
2. **Match.** Four rounds of [bidirectional attention](pose6d/v11f_match.py) connect 512 surface anchors to image features. Each anchor retains up to eight candidate locations per view.
3. **Propose.** The [pose solver](tools/v11f_dual128_pose.py) combines 64 learned queries with 64 geometric groups. These 128 slots represent alternative poses for one object.
4. **Refine and select.** After three render-and-refine iterations, the network ranks valid hypotheses. Up to four undergo six weighted updates. A [per-pose acceptance test](tools/v11t_precision.py) keeps the previous pose when the update lacks support.

**Panel (e) compares both modes on the same three calibrated RGB views.** Standard mode matches masks across cameras and runs joint inference. The [high-precision solver](auto6d/scene/__init__.py) also estimates poses independently in each image. It combines those estimates with the joint predictions and fits CAD contours across views. The right column shows both outputs in camera 0. The synthetic example illustrates the two workflows.

<a name="bop-results"></a>
<h2><img src="assets/results.svg" width="32" alt="">BOP leaderboards</h2>

On **BOP-Classic-Core**, multi-view Auto-6DPose with RGB-D and multiple 2D detectors achieves **92.3% detection AP** and **89.4% localization AR** across seven datasets.

<img src="assets/leaderboards.svg" width="100%" alt="Top five methods by AP for four Classic-Core configurations and RGB-D Industrial detection. Auto-6DPose achieves 82.3% AP on Industrial.">

[Classic-Core detection](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/) &nbsp;·&nbsp; [Classic-Core localization](https://bop.felk.cvut.cz/leaderboards/pose-estimation-unseen-bop23/bop-classic-core/) &nbsp;·&nbsp; [Industrial detection](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/)

These comparisons combine [Auto-6DPose submissions](https://bop.felk.cvut.cz/profile/1819/) with public BOP results as of 25 December 2026. **Default** and **Multi 2D** describe our detection inputs. Only the Default RGB-D comparison requires other methods to explicitly report default detections. The other comparisons allow any detector with the same input modality.

<details>
<summary><strong>Per-dataset scores and method links</strong></summary>

SV denotes single-view and MV denotes multi-view. Ranks use detection AP, with ties at three decimal places. AR measures localization recall for the same method on Classic-Core. Dataset columns show AP. Our aggregate scores are unweighted means of the displayed BOP dataset scores.

#### BOP-Classic-Core · Default RGB

| Rank | Method | AP | AR | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **Auto-6DPose (MV)** | **0.722** | **0.724** | **0.719** | **0.864** | **0.723** | **0.542** | **0.481** | **0.917** | **0.811** |
| 1 | [Metric6D (SV)](https://bop.felk.cvut.cz/method_info/2077/) | 0.722 | 0.722 | 0.731 | 0.739 | 0.851 | 0.612 | 0.575 | 0.840 | 0.704 |
| 3 | [3PTv2](https://bop.felk.cvut.cz/method_info/1778/) | 0.702 | — | 0.664 | 0.684 | 0.780 | 0.493 | 0.860 | 0.772 | 0.661 |
| 4 | [3PT-Pose](https://bop.felk.cvut.cz/method_info/1229/) | 0.689 | — | 0.642 | 0.775 | 0.718 | 0.371 | 0.844 | 0.796 | 0.675 |
| 5 | [Co-op (F3DT2D, 5 Hypo)](https://bop.felk.cvut.cz/method_info/773/) | 0.606 | 0.682 | 0.637 | 0.616 | 0.658 | 0.467 | 0.504 | 0.732 | 0.626 |

#### BOP-Classic-Core · Default RGB-D

| Rank | Method | AP | AR | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **Auto-6DPose (MV)** | **0.885** | **0.865** | **0.841** | **0.910** | **0.948** | **0.803** | **0.750** | **0.973** | **0.972** |
| 2 | [FRTPose-WAPR.v2](https://bop.felk.cvut.cz/method_info/1155/) | 0.849 | 0.837 | 0.807 | 0.830 | 0.978 | 0.733 | 0.790 | 0.889 | 0.918 |
| 3 | [FRTPose-WAPR](https://bop.felk.cvut.cz/method_info/1055/) | 0.843 | 0.834 | 0.797 | 0.826 | 0.978 | 0.721 | 0.782 | 0.883 | 0.918 |
| 4 | [WAPR.v2](https://bop.felk.cvut.cz/method_info/1204/) | 0.833 | 0.824 | 0.788 | 0.829 | 0.957 | 0.709 | 0.776 | 0.863 | 0.911 |
| 5 | [FRTPose.v1](https://bop.felk.cvut.cz/method_info/793/) | 0.818 | 0.818 | 0.793 | 0.769 | 0.946 | 0.712 | 0.770 | 0.875 | 0.861 |

#### BOP-Classic-Core · Multi 2D RGB

| Rank | Method | AP | AR | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **Auto-6DPose (MV)** | **0.800** | **0.779** | **0.757** | **0.938** | **0.802** | **0.729** | **0.618** | **0.928** | **0.827** |
| 2 | **Auto-6DPose (SV)** | **0.723** | **0.711** | **0.689** | **0.820** | **0.803** | **0.517** | **0.617** | **0.813** | **0.801** |
| 3 | [Metric6D (SV)](https://bop.felk.cvut.cz/method_info/2077/) | 0.722 | 0.722 | 0.731 | 0.739 | 0.851 | 0.612 | 0.575 | 0.840 | 0.704 |
| 4 | [3PTv2](https://bop.felk.cvut.cz/method_info/1778/) | 0.702 | — | 0.664 | 0.684 | 0.780 | 0.493 | 0.860 | 0.772 | 0.661 |
| 5 | [3PT-Pose](https://bop.felk.cvut.cz/method_info/1229/) | 0.689 | — | 0.642 | 0.775 | 0.718 | 0.371 | 0.844 | 0.796 | 0.675 |

#### BOP-Classic-Core · Multi 2D RGB-D

| Rank | Method | AP | AR | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **Auto-6DPose (MV)** | **0.923** | **0.894** | **0.861** | **0.935** | **0.988** | **0.848** | **0.879** | **0.975** | **0.972** |
| 2 | [PoseLoop-Zero-MV](https://bop.felk.cvut.cz/method_info/2115/) | 0.910 | 0.883 | 0.841 | 0.962 | 0.982 | 0.848 | 0.802 | 0.983 | 0.950 |
| 3 | **Auto-6DPose (SV)** | **0.872** | **0.855** | **0.824** | **0.862** | **0.988** | **0.741** | **0.872** | **0.891** | **0.925** |
| 4 | [CIPE-6D++](https://bop.felk.cvut.cz/method_info/1974/) | 0.860 | 0.852 | 0.809 | 0.837 | 0.982 | 0.765 | 0.823 | 0.894 | 0.908 |
| 5 | [FRTPose-WAPR.v2](https://bop.felk.cvut.cz/method_info/1164/) | 0.856 | 0.844 | 0.820 | 0.831 | 0.978 | 0.759 | 0.790 | 0.896 | 0.918 |

#### BOP-Industrial · RGB-D detection

| Rank | Method | AP | IPD | XYZ-IBD | ITODD-MV |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | [FRTPose-WAPR.v2 (MV)](https://bop.felk.cvut.cz/method_info/1157/) | 0.834 | 0.926 | 0.744 | 0.831 |
| 2 | **Auto-6DPose (MV)** | **0.823** | **0.909** | **0.731** | **0.829** |
| 3 | [FRTPose-WAPR (MV)](https://bop.felk.cvut.cz/method_info/1062/) | 0.792 | 0.918 | 0.678 | 0.782 |
| 4 | [FRTPose-WAPR.v2 (Default, SV)](https://bop.felk.cvut.cz/method_info/1155/) | 0.714 | 0.608 | 0.744 | 0.790 |
| 5 | [FRTPose-WAPR (Default, SV)](https://bop.felk.cvut.cz/method_info/1055/) | 0.680 | 0.583 | 0.674 | 0.782 |

</details>

<a name="quick-start"></a>
<h2><img src="assets/start.svg" width="32" alt="">Quick start</h2>

Use Linux, Python 3.10–3.12, CUDA-enabled PyTorch, matching Triton and a CUDA toolkit with `nvcc` on `PATH`. Multi-camera edge refinement also uses a C++17 compiler. Run the commands from the SDK directory.

[Download model.pt (3.41 GB)](https://huggingface.co/zhaoshouzhi/Auto-6DPose/resolve/main/model.pt?download=true) from [Hugging Face](https://huggingface.co/zhaoshouzhi/Auto-6DPose) and save it in the repository root. The full archive already includes the checkpoint. Both inference modes use this file and the bundled `.deps_dino` directory.

To download from the command line and verify the checkpoint against [MODEL.json](MODEL.json), run the following in the repository root.

```bash
curl -fL -C - -o model.pt 'https://huggingface.co/zhaoshouzhi/Auto-6DPose/resolve/main/model.pt?download=true'
python -c 'import json; print(json.load(open("MODEL.json"))["sha256"], " model.pt")' | sha256sum -c -
```

Run the stereo example in both modes.

```bash
python -m pip install -r requirements.txt
python examples/make_scene.py demo
python -m auto6d --input demo/rgbd-2.json --output poses.json
python -m auto6d --high-precision --input demo/rgbd-2.json --output refined.json
```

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

refined = model.predict_high_precision("demo/rgbd-2.json")

# Estimate missing camera transforms for a static scene.
scene = model.predict_high_precision("demo/unregistered.json")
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

For RGB-D, add `depth` and `depth_scale` to the view. For a calibrated rig, include a 4 × 4 `view_to_ref` matrix for each camera after the first. For automatic registration, omit the extrinsics and pass the scene to `predict_high_precision()`.

</details>

<h2><img src="assets/guide.svg" width="32" alt="">Guides</h2>

- [Input format and coordinate conventions](docs/inference.md#input-and-output)
- [High-precision mode, camera registration and fallback](docs/inference.md#high-precision-mode)
- [Multi-GPU batch inference](docs/inference.md#batch-inference)
- [Checkpoint metadata](MODEL.json) and [network construction](infer_pose.py)

## License

This repository is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Bundled DINOv3 materials remain subject to the [DINOv3 License](.deps_dino/LICENSE.md).

## Acknowledgments

The banner and architecture example use [LINEMOD](https://bop.felk.cvut.cz/datasets/) data from Hinterstoisser et al., ACCV 2012. The model uses Meta’s DINOv3. The bundled DINOv3 materials are subject to the [DINOv3 License](.deps_dino/LICENSE.md).

<p align="center">
  <a href="#teaser">Video</a> &nbsp;·&nbsp;
  <a href="#capabilities">Capabilities</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#bop-results">BOP</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a>
</p>
