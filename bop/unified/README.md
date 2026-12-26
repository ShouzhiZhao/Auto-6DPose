# Source-independent BOP inference

[BOP reproduction guide](../README.md) · [Industrial Detection](industrial.md)

Both `python -m bop` and `python -m bop.unified` use the [Standard SDK solver](../../auto6d/precision/solver.py). This directory handles detector inputs, distributed work, caching, task-specific tables and comparison. A single command is available in the [setup guide](../README.md). The commands below split work across GPUs.

## Shared logic

* [Input conversion](observations.py) retains valid masks, calibrated sensor observations and per-mask scores. Logical group order is preserved. Input timings are accounted for separately.
* [RGB-D voting](../../auto6d/precision/votes.py), [color refinement](../../auto6d/precision/color.py), [scene fusion](../../auto6d/precision/multiview) and [calibrated rigs](../../auto6d/precision/rig) are owned by the SDK. Both detector configurations run with the same solver settings for each observation type.
* [Task exports](finalize.py) preserve independent detection rows and run Localization separately. Only Localization uses the requested object counts. [Industrial](industrial.md) accepts calibrated camera groups.

## Classic

Install the dependencies and obtain the original images, nominal meshes and input ZIPs as in [the setup guide](../README.md#setup). Set `DATA` to the BOP dataset root, `INPUTS` to the extracted bop-inputs folder and `DA3` to the reviewed RGB prior weights. Use a local drive or shared filesystem with POSIX locks and hard links for `WORK`. Run from the SDK root.

```bash
export WORK="$PWD/unified-run"
export OBS="$WORK/observations"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for ds in icbin lmo tudl tless ycbv hb itodd
do
    python -m bop.inputs --dataset "$ds" --detectors "$INPUTS/$ds-2d.zip" \
        --root "$DATA" --output "$OBS"
done
args=(--inputs "$OBS" --root "$DATA" --work "$WORK" --weights model.pt --rgb-weights "$DA3")
CUDA_VISIBLE_DEVICES=0 python -m bop.unified "${args[@]}"
CUDA_VISIBLE_DEVICES=0 python -m bop.unified.finalize "${args[@]}"
```

For a smaller check add `--datasets icbin --mode rgbd` to both invocations. RGB-D alone needs no DA3 weights. Inputs above prepare all streams once. For RGB only, prepare with `bop.inputs --rgb` and request `--mode rgb`. Place one worker per visible device with the same arguments and paths for parallel execution. A shared work directory permits any worker to claim an unfinished block. The queue prioritizes Multi2D RGB-D, followed by Multi2D RGB and both Default settings. For filesystem aliases use the physical SDK root. The dispatcher records intermediate results after every image. Retain the work directory and repeat the commands after interruption. An existing `PAUSE` file in the work directory stops the workers at a block boundary. A new experiment needs a separate work directory.

Run the finalizer once or give it `--watch` on another GPU to consume each dataset when all of its frame blocks are committed. A completed full run contains 16 task ZIPs and 112 tables under `$WORK/results`. Single-view and multi-view outputs share newly inferred per-frame estimates.

## Paired evaluation

Set `TOOLKIT` to your BOP Toolkit checkout and `BASELINE` to a results directory with the same layout as `$WORK/results`. The [comparison tool](evaluate.py) also accepts a task archive directory containing `manifest.json` or the path to the manifest itself. Use `--ready --resume` to evaluate available pairs incrementally.

```bash
python -m bop.unified.evaluate --toolkit "$TOOLKIT" --datasets "$DATA" \
    --baseline "$BASELINE" --results "$WORK/results" --output "$WORK/comparison.json"
```

Report AP, MSSD millimetre AP and AR only for sets with matching labels. Local comparisons for HB, ITODD and the Industrial test splits describe the predictions and coverage. Accuracy on the hidden sets requires official scoring.

The finalizer uses [append-only Localization recovery](../README.md#localization-from-sealed-detection-tables) by default. To disable it, pass `--recovery off` to the finalizer only. A workspace pins the export policy. To compare both policies against the same Detection results, run `bop.recover` with a new output directory.
