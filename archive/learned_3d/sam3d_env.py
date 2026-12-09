"""Import environment for SAM 3D Objects / 4DAnything on myenv (torch 2.15 cu132, Python 3.14, RTX 5080, no nvcc).
 Import this module FIRST (before torch-heavy imports) from sam3d_*.py / fourd_*.py:
    import sam3d_env  # sets paths, env vars and stubs
Python: /var/tmp/realism-94445/4d/venv/bin/python (venv --system-site-packages on myenv + pure-python deps:
hydra-core, omegaconf, timm, easydict, loguru, optree, astor, roma, scipy, trimesh, plyfile, torchvision nightly 0.30).
Shims (no CUDA extensions available for this torch/Python):
  - /var/tmp/realism-94445/l3d/shim: spconv SubMConv3d (pure PyTorch), xformers memory_efficient_attention (SDPA), kaolin
    check_tensor, utils3d (partial) -- from the TRELLIS port (l3d_trellis.py).
  - /var/tmp/realism-94445/4d/shim/pytorch3d: pytorch3d v0.7.9 `transforms` + `common` (pure python, unmodified).
  - here: lazy stub modules for the parts only used by visualisation / layout post-optimisation (pytorch3d.renderer,
    structures, ops, vis; open3d, gsplat, nvdiffrast, flash_attn, moge, lightning ...): importing works, using raises.
Sparse attention runs on SDPA (SAM 3D supports ATTN_BACKEND=sdpa natively).
"""
import os, sys, types, importlib.machinery

R = '/var/tmp/realism-94445'
A4D = f'{R}/4d'
os.environ.setdefault('HF_HOME', f'{R}/hf')
os.environ.setdefault('LIDRA_SKIP_INIT', '1')
os.environ.setdefault('ATTN_BACKEND', 'sdpa')
os.environ.setdefault('SPARSE_ATTN_BACKEND', 'sdpa')
os.environ.setdefault('SPARSE_BACKEND', 'spconv')
os.environ.setdefault('SPCONV_ALGO', 'native')
for p in (f'{A4D}/src_4da', f'{A4D}/src_sam3d', f'{A4D}/shim', f'{R}/l3d/shim'):
    if p not in sys.path:
        sys.path.insert(0, p)


class _Stub(types.ModuleType):
    """Module whose attributes are further stubs; calling one raises (so unused imports are harmless)."""
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []
        self.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

    def __getattr__(self, k):
        if k.startswith('__'):
            raise AttributeError(k)
        full = f'{self.__name__}.{k}'
        if full in sys.modules:
            return sys.modules[full]
        if k[:1].isupper():                         # classes: usable in isinstance / as base classes, fail on use
            def _init(s, *a, **kw):
                raise RuntimeError(f'{full} is a stub in sam3d_env (extension not available)')
            cls = type(k, (), {'__init__': _init, '__module__': self.__name__})
            setattr(self, k, cls)
            return cls
        def _missing(*a, **kw):
            raise RuntimeError(f'{full} is a stub in sam3d_env (extension not available)')
        _missing.__name__ = k
        _missing.__qualname__ = k
        return _missing


class _StubFinder:
    PREFIXES = ('pytorch3d.renderer', 'pytorch3d.structures', 'pytorch3d.ops', 'pytorch3d.vis', 'pytorch3d.viz',
                'pytorch3d.io', 'pytorch3d.loss', 'open3d', 'gsplat', 'nvdiffrast', 'diffoctreerast', 'diff_gaussian_rasterization',
                'flash_attn', 'moge', 'torchsparse', 'vox2seq', 'pyvista', 'pymeshfix', 'igraph', 'xatlas', 'plotly',
                'seaborn', 'utils3d.numpy', 'utils3d.pt', 'matplotlib', 'lightning', 'pytorch_lightning', 'imageio', 'decord', 'av')

    def find_spec(self, name, path=None, target=None):
        if any(name == p or name.startswith(p + '.') for p in self.PREFIXES):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Stub(spec.name)

    def exec_module(self, module):
        pass


if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _StubFinder())
