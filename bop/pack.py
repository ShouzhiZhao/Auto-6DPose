"""Validate Classic coverage and per-object limits before publishing a task ZIP."""

import argparse
from collections import Counter
import io
from pathlib import Path
import zipfile

from .common import CLASSIC, HERE, read, member, csv_rows, require, pose_fields, write


def _counts(raw, catalog):
    counts = Counter()
    for s, i, o, q, r, t, _ in csv_rows(raw):
        require(o in catalog, "Unknown object")
        pose_fields(dict(obj_id=o, score=q, R=r.split(), t=t.split()))
        counts[int(s), int(i), int(o)] += 1
    return counts


def _frames(counts):
    return {key[:2] for key in counts}


def _requests(bank, catalog, expected):
    targets = {}
    for row in read(bank / "test_targets_bop19.json"):
        key = row["scene_id"], row["im_id"], row["obj_id"]
        n = row["inst_count"]
        require(
            key not in targets and str(key[2]) in catalog and type(n) is int and n > 0,
            "Invalid localization request",
        )
        targets[key] = n
    require(_frames(targets) == expected, "Target roster differs from the Classic frame list")
    return targets


def _sibling(folder):
    path = folder / "detection"
    return path if path.is_dir() else folder / "detection.zip"


def _evidence(source, detection, single_detection):
    """Find the matching detector and the single-camera support of a multi-view run."""
    folder = Path(source).parent
    yield Path(detection) if detection is not None else _sibling(folder)
    if single_detection is not None:
        yield Path(single_detection)
    elif folder.name.startswith("multi-"):
        single = folder.with_name("single-" + folder.name[len("multi-") :])
        if single.is_dir():
            yield _sibling(single)


def _check_missing(ds, expected, missing, targets, catalog, evidence):
    for path in evidence:
        require(path.is_dir() or path.is_file(), f"Missing Detection evidence for {ds} at {path}")
        rows = _counts(member(path, ds), catalog)
        require(_frames(rows) == expected, f"Incomplete {ds} Detection evidence")
        for key in rows:
            if key[:2] in missing and key in targets:
                raise ValueError(f"Missing {ds} localization with an available detection at {key}")


def pack(source, output, task, root, *, detection=None, single_detection=None):
    """Verify missing localization frames against complete Detection tables.

    For sparse outputs use sibling detection/ or detection.zip by default.
    Supply explicit paths for a different layout. Multi-view outputs may also
    draw on the corresponding single-view Detection table.
    """
    require(task in ("detection", "localization"), "Unknown task")
    manifest = read(HERE / "classic.json")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        for ds in CLASSIC:
            raw = member(source, ds)
            expected = set(map(tuple, manifest[ds]["frames"]))
            bank = Path(root) / ds
            model = "models_cad" if (bank / "models_cad/models_info.json").is_file() else "models"
            catalog = read(bank / model / "models_info.json")
            observed = _counts(raw, catalog)
            seen = _frames(observed)
            if task == "detection":
                require(seen == expected, f"Incomplete {ds} frame set")
            else:
                targets = _requests(bank, catalog, expected)
                require(
                    all(n <= targets.get(k, 0) for k, n in observed.items()), "Unrequested localization"
                )
                missing = expected - seen
                if missing:
                    _check_missing(
                        ds,
                        expected,
                        missing,
                        targets,
                        catalog,
                        _evidence(source, detection, single_detection),
                    )
            print(ds, len(seen), sum(observed.values()))
            z.writestr(
                zipfile.ZipInfo(f"Auto6DPose_{ds}-test.csv"), raw, compress_type=zipfile.ZIP_DEFLATED
            )
    write(output, archive.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--task", choices=("detection", "localization"), required=True)
    parser.add_argument("--detection", type=Path, help="Matching Detection directory or ZIP")
    parser.add_argument("--single-detection", type=Path, help="Additional single-view Detection support")
    a = parser.parse_args()
    pack(a.source, a.output, a.task, a.root, detection=a.detection, single_detection=a.single_detection)


if __name__ == "__main__":
    main()
