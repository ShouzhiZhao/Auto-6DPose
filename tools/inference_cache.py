"""Immutable CAD work shared across requests of one fixed, evaluation-only model.

Per-image tensors and pose outputs never enter the persistent store. An observation
scope owns the temporary identities linking sampled geometry to canonical meshes.
The scope is serialized per engine and independent across threads and devices.
"""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
import torch
import numpy as np
from .cad_key import appearance_key
from .v7_data_ipd_score import symmetries

_current = ContextVar("auto6d_inference_cache", default=None)


def active():
    return _current.get()


def palette_key(mesh):
    if mesh.visual.kind == "texture":
        image = getattr(mesh.visual.material, "image", None)
        if image is not None and getattr(image, "mode", None) not in ("RGB", "RGBA"):
            from hashlib import sha256

            return sha256(image.convert("RGB").tobytes()).digest()
    return None


def memory(value):
    if isinstance(value, torch.Tensor):
        return value.untyped_storage().nbytes()
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(memory(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(memory(v) for v in value)
    return 0


class InferenceCache:
    def __init__(self, bank, limit_bytes=1536 << 20, capacity=48):
        if capacity < 1 or limit_bytes < 1:
            raise ValueError("Expected positive CAD cache bounds")
        self.bank = bank
        self.lock = RLock()
        self.capacity = capacity
        self.budget = limit_bytes
        self.clear()

    def clear(self):
        with self.lock:
            self.entries = OrderedDict()
            self.sizes = {}
            self.bytes = 0

    @contextmanager
    def observation(self):
        with self.lock:
            scope = Frame(self)
            token = _current.set(scope)
            try:
                yield scope
            except BaseException:
                # A failed render may have filled just part of a CAD record.
                self.clear()
                raise
            finally:
                _current.reset(token)

    def put(self, key, value):
        self.bytes -= self.sizes.pop(key, 0)
        self.entries.pop(key, None)
        size = memory(value)
        if size > self.budget:
            return
        self.entries[key] = value
        self.sizes[key] = size
        self.bytes += size
        while self.bytes > self.budget or len(self.entries) > self.capacity:
            tag, _ = self.entries.popitem(last=False)
            self.bytes -= self.sizes.pop(tag)


class Frame:
    def __init__(self, cache):
        self.owner = cache
        self.stats = Counter()
        self.meshes = {}
        self.slots = {}

    def cad(self, mesh, info, device, factory):
        # These references live until the end of this observation only.
        key = id(mesh), id(info), str(device)
        found = self.meshes.get(key)
        if found and found[0] is mesh and found[1] is info:
            self.stats["geometry_hits"] += 1
            return found[2]
        # Include all input properties that can change sampling, shading or symmetry.
        label = (
            str(device),
            appearance_key(mesh),
            # Paletted textures with the same index map may have different RGB values.
            palette_key(mesh),
            float(info["diameter"]),
            symmetries(info).astype("<f4").tobytes(),
        )
        owner = self.owner
        slot = owner.entries.get(label)
        if slot is None:
            self.stats["geometry_misses"] += 1
            slot = {"cad": factory(mesh, info, device)}
            owner.put(label, slot)
        else:
            owner.entries.move_to_end(label)
            self.stats["geometry_hits"] += 1
        raw = slot["cad"]
        self.meshes[key] = (mesh, info, raw)
        self.slots[raw["points"]] = (label, slot)
        return raw

    def slot(self, x, bank):
        self.stats["forward_calls"] += 1
        if bank is not self.owner.bank or torch.is_autocast_enabled():
            return None
        entry = self.slots.get(x["points"])
        if entry is None:
            return None
        key, slot = entry
        for name in (
            "vertices",
            "faces",
            "points",
            "normals",
            "diameter",
            "texture",
            "uv_map",
            "vertex_rgb",
        ):
            if slot["cad"].get(name) is not x.get(name):
                return None
        if "surface" in slot:
            self.stats["surface_hits"] += 1
        else:
            self.stats["surface_misses"] += 1
        return slot

    def refresh(self, x, slot):
        key, _ = self.slots[x["points"]]
        self.owner.put(key, slot)

    def summary(self):
        return dict(
            self.stats,
            retained_cads=len(self.owner.entries),
            storage_bytes=self.owner.bytes,
        )


def cad_entry(mesh, info, device, factory):
    scope = active()
    if scope is None:
        return factory(mesh, info, device)
    return scope.cad(mesh, info, device, factory)
