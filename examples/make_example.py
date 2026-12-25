"""Generate a small calibrated two-camera RGB-D example from three cuboids."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import trimesh

PARTS = [
    ((0, 0, 0), (123, 70, 22), (44, 108, 183)),
    ((26, -11, -24), (43, 34, 26), (222, 146, 61)),
    ((-38, 5, -17), (15, 49, 12), (90, 191, 135)),
]


def create(out):
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    k = [[540.0, 0.0, 159.5], [0.0, 540.0, 119.5], [0.0, 0.0, 1.0]]
    y, x = np.indices((240, 320))
    ray = np.stack(((x - 159.5) / 540, (y - 119.5) / 540, np.ones_like(x)), -1)
    parts = []
    for c, size, color in PARTS:
        block = trimesh.creation.box(
            extents=size, transform=trimesh.transformations.translation_matrix(c)
        )
        block.visual.vertex_colors = np.tile([*color, 255], (len(block.vertices), 1))
        parts.append(block)
    trimesh.util.concatenate(parts).export(out / "part.ply")
    views = []
    for j, baseline in enumerate((0.0, 82.0)):
        rgb = np.full((*x.shape, 3), 38, np.uint8)
        depth = np.full(x.shape, 1040.0, dtype=np.float64)
        for block, (_, _, color) in zip(parts, PARTS):
            t = (block.bounds[:, None, None] + [8.0 - baseline, 4.0, 545.0]) / ray
            near = t.min(0).max(-1)
            far = t.max(0).min(-1)
            ok = (near > 0) & (near < far) & (near < depth)
            depth[ok] = near[ok]
            rgb[ok] = color
        data = {
            "rgb": rgb[:, :, ::-1],
            "depth": np.rint(depth).astype("uint16"),
            "mask": (depth < 1040).astype("uint8") * 255,
        }
        for name, image in data.items():
            if not cv2.imwrite(str(out / f"{name}{j}.png"), image):
                raise OSError(name)
        T = np.eye(4)
        T[0, 3] = baseline
        views.append(
            dict(
                rgb=f"rgb{j}.png",
                depth=f"depth{j}.png",
                depth_scale=1.0,
                K=k,
                view_to_ref=T.tolist(),
                detections=[dict(obj_id=0, mask=f"mask{j}.png")],
            )
        )
    for count in [1, 2]:
        for mode in ["rgb", "rgbd"]:
            cameras = [
                {
                    k: v
                    for k, v in view.items()
                    if mode == "rgbd" or not k.startswith("depth")
                }
                for view in views[:count]
            ]
            payload = dict(models={"0": dict(mesh="part.ply")}, views=cameras)
            (out / f"{mode}-{count}.json").write_text(
                json.dumps(payload, indent=2) + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    create(parser.parse_args().directory)
