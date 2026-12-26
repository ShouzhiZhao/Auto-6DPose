"""Rigid alignment of CAD points for geometric pose proposals."""

import torch


class _Procrustes:
    """Proper rotation from the polar decomposition of a batched covariance."""

    @staticmethod
    def apply(H):
        u, _, vt = torch.linalg.svd(H)
        v = vt.mT
        # sign(det(V U^T)), computed directly to avoid LU synchronization
        a, b, c = (v @ u.mT).unbind(-1)
        sign = (torch.linalg.cross(a, b) * c).sum(-1).sign()
        v = torch.cat((v[:, :, :2], v[:, :, 2:] * sign[:, None, None]), dim=2)
        return v @ u.mT
