# Reproducing the BOP results

[SDK](../README.md) · [Parallel workers](unified/README.md) · [Industrial Detection](#industrial-detection) · [Scoring details](evaluation/README.md)

Run the commands from the SDK root. The examples use the [multi-view Multi2D RGB-D submission](https://bop.felk.cvut.cz/method_info/2116/) reported in the [README](../README.md#bop-results).

| Goal | Start here | Required inputs |
| --- | --- | --- |
| Recalculate the seven-dataset AP and AR | [Classic-Core averages](#classic-core-averages) | Python and the bundled leaderboard snapshot |
| Re-evaluate the original LM-O submission | [Published predictions](#published-predictions) | Two CSVs, public test labels, evaluation meshes and a CUDA GPU |
| Generate new predictions with the Standard solver | [Setup](#setup) | SDK weights, original sensor data, CADs and fixed 2D detections |

## Classic-Core averages

Each dataset contributes equally. Use the eight-decimal scores in the [leaderboard snapshot](evaluation/leaderboards.json) to avoid rounding individual entries before averaging. This calculation runs offline with the Python standard library.

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import mean

boards = json.loads(Path("bop/evaluation/leaderboards.json").read_text())
for task, label in [("detection", "AP"), ("localization", "AR")]:
    rows = boards[task]["visible_rows"]
    row = next(r for r in rows if r["configuration"] == "Classic-Multi-Multi2D-RGBD")
    scores = row["datasets"]
    print(f"{label} ({len(scores)} datasets) = {mean(scores.values()):.8f}")
PY
```

The seven scores average to **0.92249536 AP** and **0.89377153 AR**. The [submission manifest](evaluation/submissions.json) links each dataset to its BOP page and includes checksums for [verifying the original CSVs](evaluation/README.md#check-public-submissions).

## Published predictions

Download the LM-O result CSVs from [Detection submission 57616](https://bop.felk.cvut.cz/sub_info/57616/) and [Localization submission 57625](https://bop.felk.cvut.cz/sub_info/57625/). Save them under the names below. Keep the contents unchanged, including the time column. The scorer identifies the dataset by the `_lmo-test.csv` suffix.

```text
published/
├── detection/Auto6DPose_lmo-test.csv
└── localization/Auto6DPose_lmo-test.csv
```

```bash
export RUN="$PWD/published"
for task in detection localization
do
    python -m bop.evaluation.verify --config Classic-Multi-Multi2D-RGBD \
        --task "$task" --sets lmo --results "$RUN/$task"
done
```

Both records should report `"byte_identical": true`. Continue to [Scoring LM-O](#scoring-lm-o) with this `RUN`. Scoring existing predictions requires neither `model.pt` nor the 2D input package.

## Setup

For a new inference run, install the [SDK dependencies and matching model](../README.md#quick-start). Keep `bop/` in the SDK. The benchmark adapter calls the [Standard solver](../auto6d/precision/solver.py). Here `--mode` selects the sensor input.

1. Extract the [BOP datasets](https://bop.felk.cvut.cz/datasets/) under `DATA`. For LM-O, prepare `lmo/models/`, `lmo/test/` and `lmo/test_targets_bop19.json`. Include nominal meshes, textures where available, camera files, color and depth images. Localization reads the target IDs and counts. Pose labels and evaluation meshes are only needed for scoring.
2. For the other Classic datasets, keep T-LESS meshes in `models_cad/`, T-LESS and HB frames in `test_primesense/` and ITODD grayscale images in `gray/`.
3. Extract the separate `Auto-6DPose-bop-inputs.zip` beside the SDK. Leave the inner ZIPs intact. The package contains upstream masks, scores, reference boxes and timings. Follow the original data providers' redistribution terms.

```bash
export DATA=/path/to/bop/datasets
export INPUTS="$PWD/../bop-inputs"
export CACHE="$PWD/bop-cache"
(cd "$INPUTS" && sha256sum -c SHA256SUMS)
```

<details>
<summary><strong>Prepare LM-O from the original detector files without the input package</strong></summary>

Set `DATA`, `INPUTS` and `CACHE` as above and skip the package checksum command. Print the seven source links from [classic.json](classic.json).

```bash
python - <<'PY'
import json
from pathlib import Path
sources = json.loads(Path("bop/classic.json").read_text())["lmo"]["detectors"]
for name, record in sources.items():
    print(name + ".json", record["url"])
PY
```

Download the original JSONs to `lmo-2d/` using the printed names. Preserve their bytes. The adapter checks each JSON against its recorded SHA-256 digest. Store the files at the root of the ZIP.

```bash
mkdir -p "$INPUTS"
(cd lmo-2d && python -m zipfile -c "$INPUTS/lmo-2d.zip" \
    spot.json sam6d.json cnos.json muse.json nids.json noctis.json clon.json)
```

For another Classic dataset, replace `lmo` with its dataset key in the commands above.

</details>

## LM-O inference

For a quick installation check, run one single-view frame. This subset only tests the pipeline.

```bash
printf '[[2,64]]\n' > frames.json
python -m bop --root "$DATA" --detectors "$INPUTS" --weights model.pt \
    --datasets lmo --views single --frames frames.json --work "$CACHE" --output smoke
```

For a score, process all 200 LM-O target frames. Use `--recovery off` to match the published multi-view RGB-D Localization selection procedure. The current default, `--recovery fill`, can append poses to unfilled slots after selection. It leaves Detection unchanged.

```bash
export RUN="$PWD/lmo-run"
python -m bop --root "$DATA" --detectors "$INPUTS" --weights model.pt \
    --datasets lmo --views multi --source multi --mode rgbd --task both \
    --recovery off --work "$CACHE" --output "$RUN"
```

The run writes `detection/Auto6DPose_lmo-test.csv`, `localization/Auto6DPose_lmo-test.csv` and `complete.json` under `$RUN`. Choose a fresh output directory each time. Resume interrupted work with the same cache, inputs and code.

## Scoring LM-O

Use the SDK's [CUDA environment](../README.md#quick-start). Download [LM-O](https://bop.felk.cvut.cz/datasets/) with `lmo/models_eval/`, `lmo/test_targets_bop19.json` and the test split including camera parameters, depth, ground-truth poses and visibility. Set `DATA` to the parent of `lmo/`. Use `RUN="$PWD/published"` for the original CSVs or `RUN="$PWD/lmo-run"` for new predictions.

The scorer loads [BOP Toolkit](https://github.com/thodan/bop_toolkit/tree/de5451f78c675ac0aaaf4e9e3852e479aa0963fc) directly from source. Use the same revision as the reference evaluation.

```bash
export DATA=/path/to/bop/datasets
export TOOLKIT="$PWD/../bop_toolkit"
git clone https://github.com/thodan/bop_toolkit.git "$TOOLKIT"
git -C "$TOOLKIT" checkout --detach de5451f78c675ac0aaaf4e9e3852e479aa0963fc
python -m pip install -r requirements.txt imageio pypng
```

Run once per task on a CUDA GPU. Use fresh JSON output paths on subsequent runs.

```bash
python -m bop.evaluation --toolkit "$TOOLKIT" --datasets "$DATA" --sets lmo \
    --task detection --results "$RUN/detection" --output "$RUN/ap.json"
python -m bop.evaluation --toolkit "$TOOLKIT" --datasets "$DATA" --sets lmo \
    --task localization --renderer cuda --results "$RUN/localization" --output "$RUN/ar.json"
```

| Task | Report field | Published CSVs scored locally |
| --- | --- | ---: |
| Detection | `ap.json` → `mean.bop24_mAP` | 0.860949 |
| Localization | `ar.json` → `mean.bop19_average_recall` | 0.814078 |

These values describe the original submission. Report new SDK results separately. The [CUDA VSD renderer](evaluation/README.md#public-classic-labels) can give slightly different recall from the BOP server. For a strict comparison of new predictions to the original CSVs, repeat the [verification commands](#published-predictions) with the new `RUN` and `--ignore-time`. That check still requires identical scores, poses and row order.

## Classic

To run all seven datasets, omit `--datasets lmo`. The following command exports `classic/detection.zip` and `classic/localization.zip`. A subset produces per-dataset CSVs only.

```bash
python -m bop --root "$DATA" --detectors "$INPUTS" --weights model.pt \
    --views multi --source multi --mode rgbd --task both --recovery off \
    --work "$CACHE" --output classic
```

| README configuration | Views | Detections | Sensor |
| --- | --- | --- | --- |
| Multi 2D RGB-D | `--views multi` or `--views single` | `--source multi` | `--mode rgbd` |
| Multi 2D RGB | `--views multi` or `--views single` | `--source multi` | `--mode rgb --rgb-weights "$DA3"` |
| Default RGB-D | `--views multi` | `--source default` | `--mode rgbd` |
| Default RGB | `--views multi` | `--source default` | `--mode rgb --rgb-weights "$DA3"` |

For RGB, install Depth Anything 3 and safetensors and set `DA3` to the DA3METRIC-LARGE weights checked by [the SDK](../auto6d/metric.py). Use `--task detection` to skip Localization. The optional `--single` argument accepts the original single-view Multi2D RGB-D Detection ZIP to replay only the multi-view stage of that configuration. Use a separate cache for replay. For multiple GPUs, follow the [worker guide](unified/README.md).

To score the five public sets, use `RUN="$PWD/classic"` and omit `--sets lmo` from both scoring commands. Compare against the [public five reference scores](evaluation/README.md#archived-multi-view-rgb-d-results). For official seven-set results, submit the two task archives to BOP for their respective tasks. HB and ITODD have hidden test labels.

## Industrial Detection

The [Industrial runner](unified/industrial.md) uses calibrated camera groups. Set `INDUSTRIAL` to the directory containing `archives/` and use the separate input package with its three mask ZIPs and `detections/`. The [Industrial row](../README.md#bop-results) averages the server AP values for IPD, XYZ-IBD and ITODD-MV. All three require server scoring.

```bash
python -m bop.unified.industrial --root "$INDUSTRIAL" --inputs "$INPUTS" \
    --weights model.pt --work "$CACHE/industrial" --output industrial \
    --views multi --source multi --mode rgbd --packed
```

## Localization from sealed Detection tables

`python -m bop --task both` and `python -m bop.unified.finalize` default to `--recovery fill`. The [SDK verifier](../auto6d/precision/recovery.py) can append estimates to unfilled inventory slots only. All existing poses, ranks and scores stay locked. The inputs are the requested CAD counts, original observations and nominal models. RGB verification uses DA3. Run with `--recovery off` for a paired control. `--task detection` skips the inventory entirely.

Reuse matching prepared observations with an existing CSV, directory or ZIP. Provide the original single-view Detection archive from the same configuration for multi-view support. For single-view runs pass the single-view archive as `--detection` and omit `--support-detection`.

```bash
python -m bop.inputs --root "$DATA" --dataset lmo --detectors "$INPUTS/lmo-2d.zip" \
    --output observations
python -m bop.recover --dataset lmo --root "$DATA" --inputs observations \
    --mode rgbd --source multi --weights model.pt \
    --detection mv/detection.zip --support-detection sv/detection.zip \
    --output recovered-lmo
```

Use `--source default` for the default mask stream. For RGB prepare the inputs with `--rgb`, then pass `--mode rgb --rgb-weights "$DA3"`. The adapter writes a fresh Localization CSV and a verification log. Use `--subset` for a partial replay. Detection and Industrial archives remain untouched. A frame with no usable requested class can be absent from the Localization CSV and still counts in the evaluation denominator. When packing sparse results retain the corresponding Detection tables, or specify them with `bop.pack --detection` and, for multiple views, `--single-detection`.
