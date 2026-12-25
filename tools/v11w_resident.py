from copy import copy
from types import MethodType
import torch

def pool_cells(local, weights, ids):
    """Sum each cell in a fixed order. Avoid unordered CUDA scatter_add."""
    cells = torch.arange(16, device=ids.device)
    membership = (ids[..., None, :] == cells[:, None]).double()
    values = torch.cat((weights[..., None], local * weights[..., None]), -1)
    totals = (membership @ values.double()).float()
    count = totals[..., 0]
    return count, totals[..., 1:] / count.clamp_min(1.0)[..., None]


def stable_context(self, local, w, uv, side, hypothesis, metadata):
    """Inference equivalent of MetricContext.forward with stable cell sums."""
    h, v, n, c = local.shape
    ij = ((uv + 0.5) * (4.0 / side)).floor().long().clamp(0, 3)
    ids = ij[..., 0] + 4 * ij[..., 1]
    count, pooled = pool_cells(local, w, ids)
    coord = torch.arange(16, device=w.device)
    pos = torch.stack((coord % 4, coord // 4), 1).float() / 1.5 - 1.0
    tag = metadata[:, :, None].expand(h, v, 16, 5)
    value = self.input(torch.cat((pooled, tag), dim=-1))
    value = (
        value
        + self.position(pos)[None, None]
        + self.condition(hypothesis)[:, None, None]
    )
    seen = (count > 0.001).flatten(1)
    bias = (~seen[:, None, None, :]).float() * -1.0e4
    value = value.flatten(1, 2)
    for layer in self.blocks:
        value = layer(value, bias)
    updates = self.output(value).reshape(h, v, 16, 128).float()
    gain, offset = updates.chunk(2, dim=-1)
    ix = ids[..., None].expand(-1, -1, -1, c)
    return local * (1.0 + 0.25 * torch.tanh(gain.gather(2, ix))) + 0.25 * torch.tanh(
        offset.gather(2, ix)
    )


def stable_model(net):
    """Shallow-copy the module path only. Never patch the training model."""
    runner = copy(net)
    runner._modules = net._modules.copy()
    runner.polisher = copy(net.polisher)
    runner.polisher._modules = net.polisher._modules.copy()
    context = copy(net.polisher.refine_context)
    context.forward = MethodType(stable_context, context)
    runner.polisher.refine_context = context
    return runner
