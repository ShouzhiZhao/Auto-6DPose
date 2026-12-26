"""Bind detector packets to the original reference cameras. Distances in millimetres."""

from dataclasses import replace
import io, json

import cv2
import numpy as np
from auto6d import Detection, Observation, View
from .fusion import patch, merge
from .reference import full, extra_proposals
from .regions import _decode, _select
from ..common import digest, require


def prompts(blob, shape):
    with np.load(io.BytesIO(blob), allow_pickle=False) as pack:
        table = json.loads(pack["table"].tobytes())
        bits = pack["bits"]
    rows = []
    offset = 0
    for o, q, rect, source, size in table:
        x, y, r, b = rect
        require(
            0 <= x < r <= shape[1] and 0 <= y < b <= shape[0] and size == ((r - x) * (b - y) + 7) // 8,
            "Invalid region",
        )
        rows.append((o, q, tuple(rect), bits[offset : offset + size], source))
        offset += size
    require(offset == len(bits), "Invalid packet length")
    return rows


def sensor_masks(raw, shape):
    regions, labels, scores, seconds = _decode(raw, shape)
    rows = []
    for i, o, q in _select(regions, labels, scores):
        x, y, r, b = regions[i].box
        image = np.zeros(shape, bool)
        image[y:b, x:r] = regions[i].bits
        rows.append(Detection(int(o), image, float(q), regions[i].source))
    return rows, seconds


def observations(db, models, archive, item, index, single, default, rgbd):
    group = db.groups[index]
    require(list(group.key) == item["key"], "Reference camera mismatch")

    def get(tag):
        data = archive.read(f"{index:05d}/{tag}.npz")
        require(digest(data) == item["pins"][tag], f"Invalid packet {tag}")
        return data

    times = item["times"]
    upstream = times["cnos"]
    views = []
    single_camera = single or bool(db.missing_extrinsics(group))
    for j, v in enumerate(db.load(group, single=single_camera)):
        require(
            digest(v.rgb.tobytes()) == (item["rgb"] if j == 0 else item["peers"][j - 1]),
            "Incorrect image",
        )
        mat = v.view_to_ref.copy()
        mat[:3, 3] *= 1000
        depth = None
        if rgbd:
            base, _, name = db._names[group.scene, v.sensor, v.image].rsplit("/", 2)
            address = f"{base}/depth_{v.sensor}/{name}"
            if address in db._z.NameToInfo:
                z = cv2.imdecode(np.frombuffer(db._z.read(address), np.uint8), -1)
                require(z is not None and z.shape == v.rgb.shape[:2], "Unaligned sensor")
                scale = db._cams[group.scene, v.sensor][str(v.image)]["depth_scale"]
                depth = np.where(
                    np.isfinite(z) & (z > 0) & (z < 65535), z.astype("f") * float(scale), 0
                ).astype("f")
        views.append(View(v.rgb, v.K, mat, depth, [], (group.scene, v.image)))
    require(not rgbd or views[0].depth is not None, "Missing reference depth")
    shape = views[0].rgb.shape[:2]
    primary = prompts(get("cnos"), shape)
    second = [] if default else prompts(get("second"), shape)
    if not default:
        upstream += times["second"]
    obs = Observation(views, models, upstream)
    if single or default:
        anchors = []
        for p, box in zip(primary, db.reference_boxes(group), strict=True):
            o, _, rect, bits, src = p
            require(src == "cnos-sam" and o == box["oid"], "Wrong prompt identity")
            anchors.append((o, box["score"], (*rect, patch(rect, bits)[1]), src))
        views[0].detections = full(anchors, shape)
        extra = extra_proposals(anchors, second, models, shape)
        return obs, extra
    with np.load(io.BytesIO(get("aux")), allow_pickle=False) as packets:
        hdr = json.loads(packets["header"].tobytes())
        require(hdr["key"] == item["key"] and len(hdr["views"]) == len(views), "Wrong auxiliary stream")
        for j, (cam, source, oid, q, (x, y, r, b)) in enumerate(hdr["records"]):
            mask = np.zeros(views[cam].rgb.shape[:2], bool)
            mask[y:b, x:r] = np.unpackbits(packets["m" + str(j)], count=(r - x) * (b - y)).reshape(
                b - y, r - x
            )
            views[cam].detections.append(Detection(oid, mask, q, source))
    grids = {}
    with np.load(io.BytesIO(get("grid")), allow_pickle=False) as p:
        offset = 0
        bits = p["data"]
        for cam, x, y, r, b, size in p["table"].tolist():
            candidate = patch((x, y, r, b), bits[offset : offset + size])
            offset += size
            if candidate[2] > 32:
                grids.setdefault(cam, []).append(candidate)
        require(offset == len(bits), "Grid data length")
    obs, _ = merge(obs, primary, second, grids)
    upstream += times["grid"] + times["aux"]
    candidates = []
    if rgbd and "depth" in item["pins"]:
        candidates, cost = sensor_masks(get("depth"), shape)
        upstream += cost + times["depth_setup"]
    return replace(obs, detector_seconds=upstream), candidates
