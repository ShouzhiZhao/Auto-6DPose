# BOP scoring and submission checks

Run commands from the SDK root. The input is either an individual **task** ZIP, a directory containing one BOP CSV per dataset, or a single CSV with `--sets`. Use the original files for a submission audit. Use newly generated files to test inference parity. The scorer reads the supplied files and never runs the network.

## Public Classic labels

Follow the [scoring setup](../README.md#scoring-lm-o) to install the dependencies and set `TOOLKIT` and `DATA`. Point `DETECTION` and `LOCALIZATION` to the respective task archives. The toolkit writes intermediate error tables to a temporary directory.

```bash
python -m bop.evaluation --toolkit "$TOOLKIT" --datasets "$DATA" \
  --task detection --results "$DETECTION" --output detection-scores.json

python -m bop.evaluation --toolkit "$TOOLKIT" --datasets "$DATA" \
  --task localization --renderer cuda --results "$LOCALIZATION" --output localization-scores.json
```

- The default set is LM-O, IC-BIN, T-LESS, TUD-L and YCB-V. Add `--sets lmo` to run one dataset. Each dataset needs its original `test_targets_bop19.json`, evaluation meshes and the test split with ground-truth poses, visibility, intrinsics and registered depth. Keep T-LESS in `test_primesense`.
- Detection calls the toolkit's `eval_bop24_pose.py --use_gpu`. The JSON contains `bop24_mAP`, `bop24_mAP_mssd_mm` and the original component metrics. Localization uses separate CSVs selected for the supplied object counts. The default localization backend calls `eval_bop19_pose.py --use_gpu` with VisPy. This requires a working VisPy/OpenGL context for VSD. `--renderer cpp` uses the toolkit's C++ backend.
- The local AR values below use `--renderer cuda`, which computes VSD with the SDK rasterizer and toolkit symmetries. Renderer differences can change recall near evaluation thresholds. Include the renderer when reporting AR.
- Output values are fractions. The summary averages the requested datasets equally. Choose a new JSON output path for each run. The score report records the SHA-256 digests of predictions and full target lists. The separate verification command checks row order. A missing prediction stays missing. A frame outside the official evaluation roster is rejected.
- HB, ITODD and the three Industrial test sets require server scoring. This local command rejects those test sets. It never estimates a seven-set score from the five public sets.

## Check public submissions

[The publisher's BOP profile](https://bop.felk.cvut.cz/profile/1819/) links to [multi-view RGB-D with multiple 2D detectors](https://bop.felk.cvut.cz/method_info/2116/). The linked submission pages and CSV digests are listed in [submissions.json](submissions.json). The manifest contains published metric fields, dataset identifiers and checksums. It carries no predicted poses.

```bash
python -m bop.evaluation.verify --config Classic-Multi-Multi2D-RGBD --task detection --results "$DETECTION"
python -m bop.evaluation.verify --config Classic-Multi-Multi2D-RGBD --task localization --results "$LOCALIZATION"
python -m bop.evaluation.verify --config Classic-Multi-Multi2D-RGBD --task detection --sets lmo --online
```

The manifest covers 87 CSVs across seven configurations.

| Configuration | Tasks | Files |
|---|---|---:|
| `Classic-Multi-Multi2D-RGBD` | detection, localization | 14 |
| `Classic-Multi-Multi2D-RGB` | detection, localization | 14 |
| `Classic-Multi-Default-RGBD` | detection, localization | 14 |
| `Classic-Multi-Default-RGB` | detection, localization | 14 |
| `Classic-Single-Multi2D-RGBD` | detection, localization | 14 |
| `Classic-Single-Multi2D-RGB` | detection, localization | 14 |
| `Industrial-Multi-Multi2D-RGBD` | detection | 3 |

The [Classic leaderboard snapshot](leaderboards.json) records the eight-decimal sorting fields for six published configurations, separately for detection and localization. Each seven-dataset mean was recomputed from the seven entries and compared with the board, and all per-dataset scores were checked against the corresponding submission pages at display precision. The manifest only covers publicly verifiable submissions.

The default comparison requires byte-for-byte equality, including execution times. Use `--ignore-time` to compare image IDs, object IDs, scores, rotations and translations numerically in file order after parsing each field. The canonical checksum is SHA-256 over a big-endian `>3q13d` record per CSV row. A difference causes a nonzero exit. `--online` checks the original public submission page, the owning account, method, task, dataset, displayed values and raw CSV checksum. It streams the publisher's public CSV into a digest and uses no authentication. Without `--online` the comparison runs locally.

## Archived multi-view RGB-D results

The following values come from rescoring archived Multi2D CSVs with the two commands above. All ten public-set CSVs match their BOP downloads byte for byte. The archived HB and ITODD CSVs also match, as do the Industrial detection CSVs for [IPD](https://bop.felk.cvut.cz/sub_info/57574/), [ITODD-MV](https://bop.felk.cvut.cz/sub_info/57575/) and [XYZ-IBD](https://bop.felk.cvut.cz/sub_info/57576/).

| Classic | Detection AP | MSSD mm AP | Localization AR | Published AP | Published AR |
|---|---:|---:|---:|---:|---:|
| LM-O | 0.860949 | 0.405402 | 0.814078 | [0.861](https://bop.felk.cvut.cz/sub_info/57616/) | [0.814](https://bop.felk.cvut.cz/sub_info/57625/) |
| IC-BIN | 0.847676 | 0.404547 | 0.819795 | [0.848](https://bop.felk.cvut.cz/sub_info/57614/) | [0.820](https://bop.felk.cvut.cz/sub_info/57623/) |
| T-LESS | 0.934879 | 0.795476 | 0.895943 | [0.935](https://bop.felk.cvut.cz/sub_info/57618/) | [0.896](https://bop.felk.cvut.cz/sub_info/57627/) |
| TUD-L | 0.988202 | 0.611975 | 0.964739 | [0.988](https://bop.felk.cvut.cz/sub_info/57619/) | [0.965](https://bop.felk.cvut.cz/sub_info/57628/) |
| YCB-V | 0.972181 | 0.836507 | 0.959699 | [0.972](https://bop.felk.cvut.cz/sub_info/57621/) | [0.959](https://bop.felk.cvut.cz/sub_info/57629/) |
| Public five | 0.920777 | 0.610781 | 0.890851 | — | — |
| HB | — | — | — | [0.975](https://bop.felk.cvut.cz/sub_info/57613/) | [0.972](https://bop.felk.cvut.cz/sub_info/57622/) |
| ITODD | — | — | — | [0.879](https://bop.felk.cvut.cz/sub_info/57615/) | [0.830](https://bop.felk.cvut.cz/sub_info/57624/) |

The [official seven-set AP](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/) was 0.92249536 and the [seven-set AR](https://bop.felk.cvut.cz/leaderboards/pose-estimation-unseen-bop23/bop-classic-core/) was 0.89377153 in this snapshot. The public five alone averaged 0.920777386 AP and 0.890854586 AR on the server. Local AP agrees within display precision. Local CUDA AR differs by at most 0.0383 percentage points per dataset, with the largest absolute difference on IC-BIN. Only the YCB-V AR difference changes a displayed three-decimal value. The cause of those small differences is unresolved. These checks establish archive identity and frozen-file scoring. Testing a new SDK run also requires matching the complete input and selection procedure and comparing its output separately.
