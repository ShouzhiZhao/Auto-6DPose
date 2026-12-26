"""Three calibrated RGB cameras, four independent instances of the demo CAD."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from make_example import create, PARTS


def make_scene(folder):
    out = Path(folder)
    create(out)
    K = [[540.0, 0.0, 319.5], [0.0, 540.0, 239.5], [0.0, 0.0, 1.0]]
    y, x = np.indices((480, 640))
    ray = np.stack(((x - 319.5) / 540.0, (y - 239.5) / 540.0, np.ones_like(x)), -1)
    views = []
    for j, baseline in enumerate((0.0, 70.0, -62.0)):
        depth = np.full(x.shape, 2000.0)
        labels = np.zeros_like(x, dtype=np.uint8)
        rgb = np.full((*x.shape, 3), 38, np.uint8)
        for obj, (u, v, d) in enumerate(
            [(-134, -107, 590), (102, -68, 573), (-99, 74, 565), (136, 112, 650)], 1
        ):
            for c, size, color in PARTS:
                center = np.asarray(c) + [u - baseline, v, d]
                span = np.asarray(size) * 0.5
                t = np.array([center - span, center + span])[:, None, None] / ray
                near = t.min(0).max(-1)
                far = t.max(0).min(-1)
                ok = (near > 0) & (near < far) & (near < depth)
                rgb[ok] = color
                labels[ok] = obj
                depth[ok] = near[ok]
        for name, a in [("view", rgb[:, :, ::-1]), ("labels", labels)]:
            if not cv2.imwrite(str(out / f"{name}{j}.png"), a):
                raise OSError(name)
        T = np.eye(4)
        T[0, 3] = baseline
        views.append(
            dict(
                rgb=f"view{j}.png",
                K=K,
                view_to_ref=T.tolist(),
                detections=[
                    dict(obj_id=0, mask=f"labels{j}.png", mask_id=i, score=0.96)
                    for i in range(1, 5)
                ],
            )
        )
    payload = dict(models={"0": dict(mesh="part.ply")}, views=views)
    (out / "scene.json").write_text(json.dumps(payload, indent=2))
    for v in views:
        del v["view_to_ref"]
    (out / "unregistered.json").write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    make_scene(parser.parse_args().directory)
