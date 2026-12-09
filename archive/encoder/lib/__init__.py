"""enc.lib -- importing this package first guarantees a safe numpy.
myenv's numpy 2.2.6 on Python 3.14 corrupts arrays (temporary elision bug, see PROGRESS_encdata.txt); numpy 2.3.5 lives in
enc/pydeps. This puts enc/pydeps first on sys.path, and refuses to continue if the broken numpy is already loaded."""
import os as _os
import sys as _sys

_PYDEPS = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'pydeps')
if 'numpy' not in _sys.modules:
    if _PYDEPS not in _sys.path[:1]:
        _sys.path.insert(0, _PYDEPS)
import numpy as _np

if tuple(int(x) for x in _np.__version__.split('.')[:2]) < (2, 3) and _sys.version_info >= (3, 14):
    raise ImportError(f'broken numpy {_np.__version__} on Python 3.14 is loaded; put {_PYDEPS} first on PYTHONPATH '
                      '(source enc/tools/env.sh) or import lib before numpy')
