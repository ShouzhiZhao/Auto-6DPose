"""Shared BOP CSV and filesystem contracts."""

import csv
import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLASSIC = ("lmo", "icbin", "tudl", "ycbv", "tless", "hb", "itodd")
INDUSTRIAL = ("ipd", "itoddmv", "xyzibd")
HEADER = "scene_id im_id obj_id score R t time".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 22), b""):
            h.update(part)
    return h.hexdigest()


def inference_digest(*adapters, mode=None):
    """Bind resumable work to the SDK, its model manifests and selected BOP adapters."""
    root = HERE.parent
    files = {root / "MODEL.json", root / "DINOv3.json", HERE / "common.py"}
    inputs = [root / name for name in ("auto6d", "pose6d", "tools", ".deps_dino")]
    inputs.extend(HERE / name for name in adapters)
    for path in inputs:
        if path.is_dir():
            files.update(
                p for p in path.rglob("*") if p.suffix in {".py", ".cu", ".cpp", ".h", ".json"}
            )
        else:
            files.add(path)
    require((root / "auto6d/model.py") in files, "Missing SDK model loader")
    inventory = [(p.relative_to(root).as_posix(), hash_file(p)) for p in sorted(files)]
    return digest(encode([mode, inventory]))


def write(path, data):
    """Atomic, non-overwriting publish. Allow identical output on a resumed job."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            require(not path.is_symlink() and path.read_bytes() == data, f"Output conflict: {path}")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def member(source, ds):
    source = Path(source)
    if source.is_dir():
        choices = list(source.glob(f"*_{ds}-test.csv"))
        require(len(choices) == 1, f"Expected one {ds} CSV in {source}")
        source = choices[0]
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as z:
            members = [p for p in z.namelist() if p.endswith(f"_{ds}-test.csv")]
            require(len(members) == 1, f"Expected a single task archive with {ds} predictions")
            return z.read(members[0])
    return source.read_bytes()


def csv_rows(blob):
    reader = csv.reader(io.StringIO(blob.decode("utf-8-sig")))
    require(next(reader, []) == HEADER, "Invalid BOP header")
    clocks = {}
    for row in reader:
        require(
            len(row) == 7 and len(row[4].split()) == 9 and len(row[5].split()) == 3, "Malformed pose row"
        )
        key = tuple(map(int, row[:2]))
        t = float(row[6])
        require(
            t == clocks.setdefault(key, t) and np.isfinite(t) and t > 0, f"Inconsistent image time {key}"
        )
        yield row


def pose_fields(pose):
    oid = int(pose["obj_id"])
    score = float(pose["score"])
    R = np.array(pose["R"], dtype=float).reshape(3, 3)
    t = np.array(pose["t"], dtype=float).reshape(3)
    require(
        oid >= 0
        and np.isfinite(score)
        and score >= 0
        and np.isfinite(t).all()
        and t[2] > 0
        and abs(np.linalg.det(R) - 1) < 0.003
        and np.max(abs(R @ R.T - np.eye(3))) < 0.003,
        "Invalid predicted pose",
    )
    return oid, score, " ".join(map(str, R.ravel())), " ".join(map(str, t))
