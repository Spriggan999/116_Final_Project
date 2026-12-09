import pickle, io, struct, sys, collections
class FakeStorage:
    def __init__(self, dtype, key, n): self.dtype, self.key, self.n = dtype, key, n
class T:
    def __init__(self, st, off, size, stride): self.st, self.size = st, tuple(size)
def rebuild(st, off, size, stride, *a): return T(st, off, size, stride)
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if name in ('_rebuild_tensor_v2', '_rebuild_tensor'): return rebuild
        if mod == 'collections' and name == 'OrderedDict': return collections.OrderedDict
        if mod.startswith('torch') and name.endswith('Storage'): return name
        if mod == 'torch' and name in ('float32','bfloat16','float16'): return name
        class Dummy:
            def __init__(s, *a, **k): s.a = a
            def __setstate__(s, st): s.st = st
            def __call__(s,*a,**k): return s
        Dummy.__name__ = f'{mod}.{name}'
        return Dummy
    def persistent_load(self, pid):
        return FakeStorage(pid[1], pid[2], pid[4] if len(pid) > 4 else None)
def load(path):
    b = open(path, 'rb').read(); i = b.find(b'data.pkl'); j = b.rfind(b'PK\x03\x04', 0, i)
    nlen, xlen = struct.unpack('<HH', b[j+26:j+30]); start = j + 30 + nlen + xlen
    return U(io.BytesIO(b[start:])).load()
def walk(o, pre=''):
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, f'{pre}{k}.' if not isinstance(v, T) else f'{pre}{k}')
    elif isinstance(o, T): yield pre, o
    else: yield pre, o
if __name__ == '__main__':
    d = load(sys.argv[1])
    print(type(d), list(d.keys())[:10] if isinstance(d, dict) else '')
    n = 0; tot = 0; dt = collections.Counter()
    for k, v in walk(d):
        if isinstance(v, T):
            import math; c = math.prod(v.size); tot += c; dt[str(v.st.dtype)] += c; n += 1
            if len(sys.argv) > 2 and any(s in k for s in sys.argv[2].split(',')): print(k, v.size, v.st.dtype)
        elif len(sys.argv) > 3: print('nonT', k, str(v)[:200])
    print('tensors', n, 'params', tot / 1e6, 'M', dict(dt))
