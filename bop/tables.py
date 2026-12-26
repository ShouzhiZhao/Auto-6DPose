"""BOP files for the second inference stage. Units are millimetres throughout."""

import json
from pathlib import Path

import numpy as np

from auto6d.inputs import classic


def read_models(root, dataset):
    base = Path(root) / dataset
    folder = base / ("models_cad" if (base / "models_cad/models_info.json").is_file() else "models")
    catalog = json.loads((folder / "models_info.json").read_bytes())
    return {
        int(k): classic.load_cad(folder / f"obj_{int(k):06d}.ply", v) for k, v in catalog.items()
    }


def write_scene(writer, rows, times, extra):
    for key, predictions in sorted(rows.items()):
        for oid, score, R, t in predictions:
            if not np.isfinite([score, *R, *t]).all() or t[-1] <= 0 or score < 0:
                raise ValueError(f"Invalid output for {key}")
            writer.writerow(
                [
                    *key,
                    int(oid),
                    float(score),
                    " ".join(map(str, R)),
                    " ".join(map(str, t)),
                    times[key] + extra,
                ]
            )
