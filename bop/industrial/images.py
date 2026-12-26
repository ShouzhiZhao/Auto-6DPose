"""Read BOP-Industrial calibrated intensity images directly from official ZIPs.

Use Industrial(dataset, split) as a context manager. Each group starts with
the submission camera. Only RGB or gray image members and calibration are
decoded. No real or synthetic depth, target identities, annotations or meshes
are needed to construct groups. Translations in the public API are metres.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import zipfile

import cv2
import numpy as np

ROOT = Path(".")
SENSORS = {
    "ipd": ("photoneo", "cam1", "cam2", "cam3"),
    "itoddmv": ("3dlong", "cam0", "cam1", "cam2"),
    "xyzibd": ("xyz",),
}
STREAM = {"ipd": ("rgb", "png"), "itoddmv": ("gray", "tif"), "xyzibd": ("gray", "png")}


def check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Group:
    scene: int
    views: tuple[tuple[str, int], ...]

    @property
    def key(self):
        return self.scene, self.views[0][1]


@dataclass(frozen=True)
class View:
    sensor: str
    image: int
    rgb: np.ndarray
    K: np.ndarray
    world_to_cam: np.ndarray | None
    view_to_ref: np.ndarray
    white_level: int


def calibration(row, *, allow_missing=False):
    """Accept the two BOP extrinsic naming conventions, without identity fallback."""
    k = np.asarray(row["cam_K"], np.float64).reshape(3, 3)
    check(
        np.isfinite(k).all() and min(k[0, 0], k[1, 1]) > 0 and np.allclose(k[2], (0, 0, 1)),
        "Invalid intrinsics",
    )
    transforms = []
    for prefix in ("cam_", ""):
        r, t = prefix + "R_w2c", prefix + "t_w2c"
        if r not in row and t not in row:
            continue
        check(r in row and t in row, "Incomplete extrinsics")
        tf = np.eye(4)
        tf[:3, :3] = np.asarray(row[r], np.float64).reshape(3, 3)
        tf[:3, 3] = np.asarray(row[t], np.float64).reshape(3) * 0.001
        rot = tf[:3, :3]
        check(
            np.isfinite(tf).all()
            and np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)
            and abs(np.linalg.det(rot) - 1) < 1e-4,
            "Invalid extrinsics",
        )
        transforms.append(tf)
    if not transforms and allow_missing:
        return k, None
    check(
        transforms and all(np.allclose(t, transforms[0]) for t in transforms),
        "Missing or conflicting extrinsics",
    )
    return k, transforms[0]


def image_rgb(payload):
    raw = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    check(raw is not None and raw.dtype in (np.uint8, np.uint16), "Unsupported image")
    white = 255
    if raw.dtype == np.uint16:
        # ITODD-MV TIFF intensity is stored in 16 bits but uses much less
        # than the full range. Avoid silently dropping the low eight bits.
        white = max(1, int(np.percentile(raw[::4, ::4], 99.9)))
        raw = cv2.convertScaleAbs(raw, alpha=255.0 / white)
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB), white
    check(raw.ndim == 3 and raw.shape[2] == 3, "Unsupported channels")
    return cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), white


class _TwoParts:
    """Read-only view of the two IPD ZIP64 volumes, including spanning members.

    No extraction or archive rewrite. Normalise only the 98-byte ZIP64 footer
    in memory so zipfile parses the directory on the last disk. Directory
    member offsets are relative to their own starting disk.
    """

    def __init__(self, first, last):
        self.files = (first, last)
        self.cut = first.seek(0, 2)
        self.size = self.cut + last.seek(0, 2)
        self.pos = 0
        last.seek(-98, 2)
        footer = bytearray(last.read(98))
        sig, size, _, _, a, b, n, m, cd, off = struct.unpack_from("<4sQHHIIQQQQ", footer)
        loc, disk, record, count = struct.unpack_from("<4sIQI", footer, 56)
        end, x, y = struct.unpack_from("<4sHH", footer, 76)
        check(
            (sig, loc, end) == (b"PK\x06\x06", b"PK\x06\x07", b"PK\x05\x06")
            and size == 44
            and a == b == disk == x == y == 1
            and n == m
            and count == 2
            and off + cd == record
            and self.cut + record + 98 == self.size
            and cd < 64 << 20,
            "Expected the two-volume IPD ZIP64 layout",
        )
        self.directory = self.cut + off
        struct.pack_into("<II", footer, 16, 0, 0)
        struct.pack_into("<Q", footer, 48, self.directory)
        struct.pack_into("<IQI", footer, 60, 0, self.cut + record, 1)
        struct.pack_into("<HH", footer, 80, 0, 0)
        self.footer = bytes(footer)

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("Negative seek")
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos + n)
        check(end - self.pos <= 128 << 20, "Oversized read")
        pieces = []
        for file, start, stop in (
            (self.files[0], 0, self.cut),
            (self.files[1], self.cut, self.size - len(self.footer)),
        ):
            length = min(end, stop) - self.pos
            if length > 0:
                file.seek(self.pos - start)
                block = file.read(length)
                check(len(block) == length, "Truncated IPD volume")
                pieces.append(block)
                self.pos += length
        if self.pos < end:
            pieces.append(self.footer[self.pos - self.size : end - self.size + len(self.footer)])
            self.pos = end
        return b"".join(pieces)

    def open(self, stack):
        archive = stack.enter_context(zipfile.ZipFile(self))
        check(archive.start_dir == self.directory, "Unexpected directory offset")
        # Recompute zipfile's overlap guards in absolute order, retaining
        # header name, size and CRC checks from the standard ZIP reader.
        finish = self.directory
        for f in reversed(archive.infolist()):
            check(f.volume in (0, 1), "Invalid ZIP volume")
            f.header_offset += self.cut * f.volume
            check(0 <= f.header_offset < finish, "Nonmonotonic IPD directory")
            f._end_offset = finish
            finish = f.header_offset
        return archive


def _test_groups(records, sensors):
    result = {}
    for row in records:
        scene = row["scene_id"]
        raw = row["im_id"] if "im_id" in row else row["im_ids"]
        keys = tuple((cam, i) for cam, i in raw)
        check(
            type(scene) is int
            and scene >= 0
            and keys
            and keys[0][0] == sensors[0]
            and all(cam in sensors and type(i) is int and i >= 0 for cam, i in keys),
            "Invalid multi-view manifest",
        )
        item = Group(scene, tuple(dict.fromkeys(keys)))
        check(len(item.views) >= 2, "No distinct peers")
        check(result.setdefault(item.key, item) == item, "Conflicting reference group")
    check(result, "Empty group list")
    return result


def _baselines(scene, ids, poses):
    """Local XYZ validation protocol. Select four peers by camera baseline."""
    centres = np.stack([-T[:3, :3].T @ T[:3, 3] for T in poses])
    distances = np.linalg.norm(centres[:, None] - centres[None], axis=-1)
    for anchor in range(len(ids)):
        chosen = [anchor]
        while len(chosen) < min(5, len(ids)):
            d = distances[chosen].min(axis=0)
            j = int(d.argmax())
            if d[j] < 1e-5:
                break
            chosen.append(j)
        check(len(chosen) >= 2, "XYZ validation scene has no baseline")
        yield Group(scene, tuple(("xyz", ids[j]) for j in chosen))


class Industrial:
    """Lazy archive access. Open one reader per process and close after use."""

    def __init__(self, dataset, split="val", root=ROOT, detections=None):
        check(dataset in SENSORS and split in ("test", "val"), "Unknown dataset or split")
        self.dataset = dataset
        self.split = split
        self.root = Path(root)
        self.detections = Path(detections) if detections else self.root / "detections"
        self._cams = {}
        self._sizes = {}
        self._names = {}
        self._boxes = None
        self.sensors = SENSORS[dataset]

    def __enter__(self):
        ds = self.dataset
        folder = self.root / "archives" / ds
        self.stack = ExitStack()
        try:
            with zipfile.ZipFile(folder / f"{ds}_base.zip") as z:
                for sensor in self.sensors:
                    c = json.loads(z.read(f"{ds}/camera_{sensor}.json"))
                    self._sizes[sensor] = (c["height"], c["width"])
                if self.split == "test":
                    raw = z.read(f"{ds}/test_targets_multiview_bop25.json")
                    records = json.loads(raw)
                    self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
                    self._groups = _test_groups(records, self.sensors)
                    self.raw_counts = (
                        len(records),
                        sum(len(d.get("im_id", d.get("im_ids"))) for d in records),
                    )
            kind = "test_all" if self.split == "test" else "val"
            archive = folder / f"{ds}_{kind}.zip"
            if archive.with_suffix(".z01").exists():
                files = [
                    self.stack.enter_context(p.open("rb"))
                    for p in (archive.with_suffix(".z01"), archive)
                ]
                self._z = _TwoParts(*files).open(self.stack)
            else:
                self._z = self.stack.enter_context(zipfile.ZipFile(archive))
            prefix, suffix = STREAM[ds]
            pattern = re.compile(
                rf"(?:^|/){self.split}/(\d{{6}})/{prefix}_({'|'.join(self.sensors)})/(\d{{6}})\.{suffix}$"
            )
            for name in self._z.namelist():
                match = pattern.search(name)
                if match:
                    scene, sensor, im = match.groups()
                    key = (int(scene), sensor, int(im))
                    check(key not in self._names, "Duplicate sensor image")
                    self._names[key] = name
            check(self._names, "No calibrated image files")
            if self.split == "val":
                self._groups = self._val_groups()
                self.manifest_sha256 = None
                self.raw_counts = None
            self.groups = tuple(self._groups.values())
            check(
                all((g.scene, c, i) in self._names for g in self.groups for c, i in g.views),
                "Manifest image missing in archive",
            )
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        self.stack.close()

    def _val_groups(self):
        anchors = defaultdict(list)
        for scene, c, i in sorted(self._names):
            if c == self.sensors[0]:
                anchors[scene].append(i)
        groups = {}
        for scene, ids in anchors.items():
            if self.dataset == "xyzibd":
                batch = _baselines(scene, ids, [self._camera(scene, "xyz", i)[1] for i in ids])
            else:
                batch = (Group(scene, tuple((c, i) for c in self.sensors)) for i in ids)
            for g in batch:
                groups[g.key] = g
        return groups

    def group(self, scene, im):
        return self._groups[scene, im]

    def _camera(self, scene, sensor, im, *, allow_missing=False):
        key = scene, sensor
        if key not in self._cams:
            name = self._names[scene, sensor, im].rsplit("/", 2)[0] + f"/scene_camera_{sensor}.json"
            self._cams[key] = json.loads(self._z.read(name))
        return calibration(self._cams[key][str(im)], allow_missing=allow_missing)

    def _verify(self, group):
        check(self._groups.get(group.key) == group, "Not a permitted group")

    def missing_extrinsics(self, group):
        """Report unavailable camera poses. Never infer them from other frames."""
        self._verify(group)
        return tuple(
            (cam, i)
            for cam, i in group.views
            if self._camera(group.scene, cam, i, allow_missing=True)[1] is None
        )

    def cameras(self, group, single=False):
        """Yield sensor, image ID, K, T_world_to_cam and T_view_to_reference."""
        self._verify(group)
        values = [
            (cam, i, *self._camera(group.scene, cam, i, allow_missing=single))
            for cam, i in (group.views[:1] if single else group.views)
        ]
        ref = values[0][-1]
        for idx, (cam, i, K, T) in enumerate(values):
            rel = np.eye(4) if not idx else ref @ np.linalg.inv(T)
            yield cam, i, K, T, rel

    def load(self, group, single=False):
        """Yield individual RGB uint8 images at native resolution, reference first."""
        for c, i, k, t, rel in self.cameras(group, single):
            name = self._names[group.scene, c, i]
            check(0 < self._z.getinfo(name).file_size <= 96 << 20, "Invalid image size")
            rgb, white = image_rgb(self._z.read(name))
            check(rgb.shape[:2] == self._sizes[c], "Image/calibration size mismatch")
            yield View(c, i, rgb, k, t, rel, white)

    def reference_boxes(self, group):
        """Public reference-camera detections only. No inferred masks or peer IDs."""
        self._verify(group)
        check(self.split == "test", "No public validation detections in this archive")
        if self._boxes is None:
            (path,) = list(self.detections.glob(f"cnossam_{self.dataset}-test_*.json*"))
            raw = path.read_bytes()
            self.detector_sha256 = hashlib.sha256(raw).hexdigest()
            boxes = defaultdict(list)
            for r in json.loads(raw):
                key = r["scene_id"], r["image_id"]
                box = r["bbox"]
                check(
                    key in self._groups
                    and len(box) == 4
                    and np.isfinite(box).all()
                    and min(box[2:]) > 0
                    and np.isfinite(r["score"])
                    and np.isfinite(r["time"])
                    and r["time"] > 0
                    and type(r["category_id"]) is int
                    and r["category_id"] >= 0,
                    "Invalid reference detection",
                )
                boxes[key].append(
                    dict(
                        oid=r["category_id"],
                        bbox_xywh=tuple(box),
                        score=float(r["score"]),
                        seconds=float(r["time"]),
                    )
                )
            self._boxes = boxes
        return [r.copy() for r in self._boxes.get(group.key, ())]
