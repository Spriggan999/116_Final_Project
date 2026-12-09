"""Pure-PyTorch stand-in for spconv's submanifold convolution (all TRELLIS inference convs are stride 1)."""
import torch
import torch.nn as nn


class ConvAlgo:
    Native = 0; MaskImplicitGemm = 1


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, grid=None, voxel_num=None, indice_dict=None, benchmark=False):
        self._features = features; self.indices = indices; self.spatial_shape = spatial_shape; self.batch_size = batch_size
        self.grid = grid; self.voxel_num = voxel_num; self.indice_dict = {} if indice_dict is None else indice_dict; self.benchmark = benchmark
        self.benchmark_record = {}; self.thrust_allocator = None; self.int8_scale = None; self._timer = None; self.force_algo = None

    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, v):
        self._features = v

    def replace_feature(self, f):
        n = SparseConvTensor(f, self.indices, self.spatial_shape, self.batch_size, self.grid, self.voxel_num, self.indice_dict, self.benchmark)
        return n

    def dense(self):
        C = self._features.shape[1]; sp = [int(s) for s in self.spatial_shape]
        out = self._features.new_zeros((self.batch_size, *sp, C))
        i = self.indices.long(); out[i[:, 0], i[:, 1], i[:, 2], i[:, 3]] = self._features
        return out.permute(0, 4, 1, 2, 3).contiguous()


def _neighbors(x, k, key):
    cache = x.indice_dict.get(('nbr', k, key)) if key is not None else None
    if cache is not None and (cache[0] is x.indices or (cache[0].shape == x.indices.shape and torch.equal(cache[0], x.indices))):
        return cache[1]
    c = x.indices.long(); D = 2048
    keys = ((c[:, 0] * D + c[:, 1]) * D + c[:, 2]) * D + c[:, 3]
    sk, order = torch.sort(keys)
    r = k // 2; offs = [(a, b, d) for a in range(-r, r + 1) for b in range(-r, r + 1) for d in range(-r, r + 1)]
    nbrs = []
    for (a, b, d) in offs:
        q = ((c[:, 0] * D + c[:, 1] + a) * D + c[:, 2] + b) * D + c[:, 3] + d
        pos = torch.searchsorted(sk, q).clamp(max=len(sk) - 1)
        ok = sk[pos] == q
        nbrs.append(torch.where(ok, order[pos], torch.full_like(pos, -1)))
    nb = torch.stack(nbrs, 0)                      # [K, N]
    if key is not None:
        x.indice_dict[('nbr', k, key)] = (x.indices, nb)
    return nb


class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True, indice_key=None, algo=None, **kw):
        super().__init__()
        k = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.k = k; self.in_channels = in_channels; self.out_channels = out_channels; self.indice_key = indice_key
        self.weight = nn.Parameter(torch.zeros(out_channels, k, k, k, in_channels))   # spconv 2 layout (KRSC)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        f = x.features
        W = self.weight.reshape(self.out_channels, -1, self.in_channels).to(f.dtype)    # [O, K, I]
        if self.k == 1:
            out = f @ W[:, 0].t()
        else:
            nb = _neighbors(x, self.k, self.indice_key)
            out = torch.zeros(f.shape[0], self.out_channels, dtype=f.dtype, device=f.device)
            fz = torch.cat([f, f.new_zeros(1, f.shape[1])], 0)
            for o in range(nb.shape[0]):
                idx = nb[o].clone(); idx[idx < 0] = f.shape[0]
                out += fz[idx] @ W[:, o].t()
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return x.replace_feature(out)


def SparseConv3d(*a, **kw):
    raise NotImplementedError('strided sparse conv not needed for TRELLIS inference')


SparseInverseConv3d = SparseConv3d
