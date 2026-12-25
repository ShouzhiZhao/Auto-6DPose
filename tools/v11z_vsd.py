"""Detached BOP19-style VSD ranking labels for compact V11 camera bundles.

All distances are in metres. The score uses cropped rasters and averages
over supervised cameras. It is a training signal, not a full-frame BOP score.
"""

import torch
from torch.nn import functional as F

from pose6d.v11f_render import render_poses


@torch.no_grad()
def distance_credit(scene, gt, pred, d, *, valid=None, delta=0.015):
    """Mean recall over ten taus and ten thresholds, per hypothesis and view.

    scene and gt are [V,S,S] distance maps. pred is one [H,V,S,S] block.
    Zero scene distance means unmeasured. Padding is excluded by valid.
    """
    scene, gt, pred = scene.float(), gt.float(), pred.float()
    if valid is None:
        valid = torch.ones_like(gt, dtype=torch.bool)
    valid = valid & scene.isfinite() & (scene >= 0) & gt.isfinite() & (gt >= 0)
    missing = scene == 0
    visible_gt = valid & (gt > 0) & (missing | (gt - scene <= delta))
    visible_pred = (
        valid & (pred > 0) & pred.isfinite()
        & (visible_gt | missing | (pred - scene <= delta))
    )
    union = (visible_gt | visible_pred).sum((-2, -1), dtype=torch.int32)
    # A pixel earns credit only in the intersection with distance error < tau.
    # The rest of the union counts as error, including extra silhouette pixels.
    err = ((gt - pred).abs() / d).masked_fill(~(visible_gt & visible_pred), 1.0)
    bins = torch.arange(1, 11, device=gt.device, dtype=torch.int32)
    taus = bins.float() / 20
    good = (err[:, :, None] < taus[:, None, None]).sum((-2, -1), dtype=torch.int32)
    # Exact strict VSD < theta by cross multiplication. Empty unions score zero.
    failures = union[..., None] - good
    recall = 20 * failures[..., None] < union[..., None, None] * bins
    return recall.float().mean((-1, -2))


def _ray_length(K, side, crop_side):
    """Length of an optical-Z-one ray at each integer raster pixel centre."""
    # Same half-pixel convention as render_poses. Invert the affine 2x2
    # calibration block analytically to avoid a synchronizing matrix inverse.
    coord = torch.arange(side, device=K.device, dtype=torch.float32)
    coord = (coord + 0.5) * (crop_side / side) - 0.5
    u = coord[None, None, :] - K[:, 0, 2, None, None]
    v = coord[None, :, None] - K[:, 1, 2, None, None]
    a, b = K[:, 0, :2, None, None].unbind(1)
    c, e = K[:, 1, :2, None, None].unbind(1)
    det = a * e - b * c
    rx = (e * u - b * v) / det
    ry = (a * v - c * u) / det
    return (1 + rx.square() + ry.square()).sqrt()


@torch.no_grad()
def visible_targets(x, y, final_z, d, *, delta=0.015, chunk=16):
    """Return [H] VSD credits and a scalar bool indicating usable evidence.

    final_z is [H,V,S,S] optical Z from the last verifier render. Use scene
    labels even for RGB-only inputs. Never supervise from noisy input masks,
    synthetic sensor depth or learned view gates.
    """
    _, views, side, width = final_z.shape
    crop = x["rgb"].shape[-1]
    if width != side or x["rgb"].shape[1:3] != (views, 3) or chunk < 1:
        raise ValueError("Expected one compact rig and square candidate rasters")
    with torch.autocast(final_z.device.type, enabled=False):
        K = y["K"].reshape(views, 3, 3).float()
        clean = dict(x, K=K[None], view_to_ref=y["clean_view_to_ref"].reshape(1, views, 4, 4))
        positive = y["positive"].bool().reshape(())
        R = y["R"].reshape(views, 3, 3)[:1].float()
        t = y["t"].reshape(views, 3)[:1].float()
        # Negative CAD requests carry a placeholder pose at the optical centre.
        # Put it behind the camera without a tensor-dependent host branch.
        t = torch.where(positive, t, torch.full_like(t, -1e4))
        gt_z = render_poses(clean, R, t, side=side)[0]
        factor = _ray_length(K, side, crop)

        def resize(z):
            return F.interpolate(
                z.reshape(views, 1, crop, crop).float(), size=(side, side), mode="nearest-exact"
            )[:, 0]

        pixels = resize(x["pixel_valid"][0]) > 0.5
        owner = resize(y["gt_mask"]) > 0.5
        scene = resize(y["gt_depth"]) * factor
        gt = gt_z.float() * factor
        # A foreground-only annotation (e.g. redacted crops) cannot establish
        # occlusion. Require measured foreground aligned with the target mesh
        # and separate scene evidence. Do not clip predictions to the GT mask.
        observed = pixels & scene.isfinite() & (scene > 0.02)
        fg = observed & owner
        matched = fg & (gt > 0) & ((gt - scene).abs() <= delta)
        count = matched.sum((-2, -1))
        supported = (
            positive & y["view_valid"].reshape(views).bool()
            & ((observed & ~owner).sum((-2, -1)) >= 16)
            & (count >= 8) & (2 * count >= fg.sum((-2, -1)))
        )
        if "view_valid" in x:
            supported &= x["view_valid"].reshape(views).bool()
        n = supported.float().sum()
        blocks = []
        for z in final_z.split(chunk):
            credit = distance_credit(
                scene, gt, z.float() * factor, d, valid=pixels, delta=delta
            )
            blocks.append((credit * supported).sum(1) / n.clamp_min(1))
        return torch.cat(blocks), n > 0
