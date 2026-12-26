"""Prepare single-view BOP observations from RGB(-D), nominal CADs and detector outputs."""

import argparse
import json
import zipfile
from pathlib import Path

from .common import CLASSIC, HERE, read, write, require, encode, hash_file, digest


def proposals(detectors, order, pins, custom):
    """Read one detector at a time. Never extract the contents of a supplied archive."""

    def decode(name, data):
        if not custom:
            require(digest(data) == pins[name]["sha256"], f"Wrong detector output {name}")
        return json.loads(data)

    if detectors.suffix.lower() == ".zip":
        with zipfile.ZipFile(detectors) as z:
            for name in order:
                yield name, decode(name, z.read(name + ".json"))
    else:
        mapping = read(detectors)
        require(set(order) <= mapping.keys(), f"Expected detector sources {order}")
        for name in order:
            yield name, decode(name, (detectors.parent / mapping[name]).read_bytes())


def prepare(root, ds, detectors, output, frames=None, rgb=False, custom=False, source=None):
    catalog = read(HERE / "classic.json")[ds]
    base = root.absolute() / ds
    model = base / ("models_cad" if (base / "models_cad/models_info.json").is_file() else "models")
    order = list(catalog["detectors"])
    if rgb:
        order = ["spot", "cnos", "muse", "nids"]
    if source == "default" or (
        source is None and detectors.suffix.lower() != ".zip" and set(read(detectors)) == {"cnos"}
    ):
        order = ["cnos"]
    roster = {tuple(pair) for pair in catalog["frames"]}
    if frames:
        subset = read(frames)
        keys = {tuple(pair) for pair in subset}
        require(keys and len(keys) == len(subset) and keys <= roster, "Unknown or duplicate frame")
    else:
        keys = roster
    require(output.resolve() != base.resolve(), "Use a separate output directory")
    grouped = {k: {name: [] for name in order} for k in keys}
    for name, entries in proposals(detectors, order, catalog["detectors"], custom):
        for row in entries:
            key = row["scene_id"], row["image_id"]
            if key in grouped:
                grouped[key][name].append(row)
    for path, pin in catalog["assets"].items():
        if not custom:
            require(hash_file(base / path) == pin, f"Changed CAD file {path}")
    cams = {}
    for scene, im in sorted(keys):
        split = "test_primesense" if ds in ("hb", "tless") else "test"
        folder = base / split / f"{scene:06d}"
        if scene not in cams:
            if not custom:
                require(
                    hash_file(folder / "scene_camera.json") == catalog["camera"][str(scene)],
                    f"Camera mismatch {scene}",
                )
            cams[scene] = read(folder / "scene_camera.json")
        camera = cams[scene][str(im)]
        K = camera["cam_K"]
        ext = "tif" if ds == "itodd" else "png"
        color = folder / ("gray" if ds == "itodd" else "rgb") / f"{im:06d}.{ext}"
        depth = folder / "depth" / color.name
        streams = grouped[scene, im]
        require(
            all(streams[name] for name in order if name not in ("noctis", "clon")),
            f"Incomplete streams at {scene}/{im}",
        )
        require(color.is_file() and (rgb or depth.is_file()), f"Missing input at {scene}/{im}")
        cfg = dict(scene_id=scene, image_id=im, K=[K[j : j + 3] for j in (0, 3, 6)])
        if not rgb:
            cfg["depth_scale"] = camera["depth_scale"]
        cfg.update(models=str(model), rgb=str(color))
        if not rgb:
            cfg["depth"] = str(depth)
        cfg["streams"] = streams
        if not custom:
            key = f"{scene}/{im}"
            pin = catalog["images"][key]
            require(
                hash_file(color) == pin[0] and (rgb or hash_file(depth) == pin[1]),
                f"Sensor mismatch {key}",
            )
        write(output / f"{ds}-{scene}-{im}.json", encode(cfg))
    print(f"Prepared {len(keys)} frames from {len(order)} sources in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=CLASSIC)
    for k in ("root", "detectors", "output"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--frames", type=Path, help="Optional subset of [scene_id, image_id] pairs")
    parser.add_argument("--rgb", action="store_true", help="Do not access sensor depth")
    parser.add_argument(
        "--source",
        choices=("multi", "default"),
        help="Select the detector ensemble or CNOS from a detector ZIP or JSON map",
    )
    parser.add_argument(
        "--custom",
        action="store_true",
        help="Use different sensor or detector files for a new experiment",
    )
    a = parser.parse_args()
    prepare(a.root, a.dataset, a.detectors, a.output, a.frames, a.rgb, a.custom, a.source)


if __name__ == "__main__":
    main()
