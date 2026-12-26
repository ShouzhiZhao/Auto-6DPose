# Unified Industrial Detection

Run from the extracted Auto-6DPose directory. Prepare the official Industrial camera and model archives and the separate mask package as described in the [input guide](../README.md#industrial-detection).

## Run

Set `INDUSTRIAL` to the directory holding `archives`. Set `INPUTS` to the extracted `bop-inputs` folder containing the mask ZIPs and `detections`.

```bash
python -m bop.unified.industrial --root "$INDUSTRIAL" --inputs "$INPUTS" \
    --weights model.pt --work cache/industrial --output results/industrial --packed
```

The command covers all three datasets by default, using RGB and RGB-D, single and multiple views, and both input sources. It creates one task ZIP for each configuration, three CSVs inside each ZIP, and a `complete.json` index. The output names use CNOSPrompt for the default reference prompts and Multi2D for the combined observations. All configurations use the same calibrated rig solver.

For one camera group, omit `--output` and add `--datasets itoddmv --index 164`. To limit the run further use `--views multi`, `--mode rgbd` or `--source multi`. The alternatives are `--views single`, `--mode rgb` and `--source default`.

The benchmark uses 384-pixel network crops with contour polishing enabled. The calibrated SDK uses the same kernel. SDK callers may also pass physical instance IDs. Such IDs must be consistent across cameras and appear at most once per camera. The solver checks geometric consistency before linking named masks. A single CAD with one mask in every view returns at most one pose.

## Parallel workers

```bash
set -e
args=(--root "$INDUSTRIAL" --inputs "$INPUTS" --weights model.pt
      --work cache/industrial --shards 8 --packed)
workers=()
for i in {0..7}
do
    CUDA_VISIBLE_DEVICES="$i" python -m bop.unified.industrial "${args[@]}" --shard "$i" &
    workers+=("$!")
done
for pid in "${workers[@]}"
do
    wait "$pid"
done
python -m bop.unified.industrial "${args[@]}" --merge-only --output results/industrial
```

Use one worker per shard. Each has a separate SQLite file. Run the same command to resume after interruption. A `PAUSE` file inside the work directory requests a stop between configurations. Remove it before resuming. A new checkpoint, edited implementation, different sensor archive, or changed graph mode requires a new work directory.

## Inference contract

The [adapter](industrial.py) prepares the reference prompts and any available independent masks, auxiliary camera regions and depth proposals. It drops detector metadata and instance labels. The [shared SDK solver](../../auto6d/precision/rig/__init__.py) sorts these records by observed score, CAD and mask content. It receives the images, camera calibration, optional depth, nominal CADs and plain mask proposals. It uses the same decision rules for both input sources. No detector count, detector tag, benchmark ID or image ID reaches the scoring policy.

Calibrated rays provide joint hypotheses and residual associations. Measured depth, when available, supplies a separate pose fit and consistency test. Cameras with no reference transformation are omitted as a group, retaining the reference observation. The official input for ITODD-MV scene 1, image 776 requires this fallback. Monocular and calibrated multi-camera requests share the confidence and suppression rules.

The per-group cache only shares neural shortlists when the model, CAD and ordered measurements agree. The key includes crop size and every requested image, mask, intrinsic matrix, transform, depth and augmentation. Each configuration still computes its own association, candidate verification, refinement and ranking. The cache is discarded before the next group. CSV timing includes upstream detector time and the measured cost of shared forwards attributed to that run. `--packed` enables checked graph replay with an eager fallback.
