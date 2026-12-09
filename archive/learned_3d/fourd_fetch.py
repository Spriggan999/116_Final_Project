"""Stream-convert 4DAnything weights (ncc2/4DAnything, ungated, SAM License) to bf16 without ever writing the fp32 file.
 Disk-tight variant of sam3d_fetch.py --4d.
    /var/tmp/realism-94445/4d/venv/bin/python fourd_fetch.py ss.pt slat.pt     (-> 4d/ckpt/4danything/<name>, bf16)
How: HEAD for the size + signed CDN URL, range-read the zip central directory (zip64), read data.pkl, then ONE sequential
GET of the whole file; each stored entry data/<key> (float32) is converted to bf16 in RAM as it streams by. The pickle is
then rebuilt with a restricted unpickler (only OrderedDict / tensor-rebuild / storage dtypes allowed: no code from the
file runs), tensors re-strided onto the bf16 storages. sha256 of the streamed bytes is checked against the Hub's LFS sha256.
Resumable per file (skip if the output exists). Peak RAM ~ bf16 size + one entry.
"""
import os, sys, io, json, struct, hashlib, pickle, collections, urllib.request, time
from pathlib import Path
import numpy as np
import torch

REPO = 'ncc2/4DAnything'
OUT = Path('/var/tmp/realism-94445/4d/ckpt/4danything')
UA = {'User-Agent': 'asset-research-script/0.1'}


def hub_meta(fn):
    sys.path.insert(0, '/home/cc/eecs116/fa26/class/eecs116-aaq/.local/lib/python3.12/site-packages')
    try:
        from huggingface_hub import HfApi
        for s in HfApi().model_info(REPO, files_metadata=True).siblings:
            if s.rfilename == fn:
                return s.size, s.lfs.sha256
    except Exception as e:
        print('hub metadata unavailable:', e)
    return None, None


def rng(url, a, b):
    req = urllib.request.Request(url, headers={**UA, 'Range': f'bytes={a}-{b}'})
    return urllib.request.urlopen(req, timeout=120).read()


def resolve(fn):
    class NoRedir(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    op = urllib.request.build_opener(NoRedir)
    url = f'https://huggingface.co/{REPO}/resolve/main/{fn}'
    try:
        r = op.open(urllib.request.Request(url, method='HEAD', headers=UA), timeout=60)
        return url, int(r.headers['Content-Length'])
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            loc = e.headers['Location']; loc = loc if loc.startswith('http') else 'https://huggingface.co' + loc
            size = int(e.headers.get('X-Linked-Size') or 0)
            return loc, size
        raise


def central_dir(url, size):
    tail = rng(url, max(0, size - 65536), size - 1); base = max(0, size - 65536)
    i = tail.rfind(b'PK\x06\x06')                                   # zip64 end of central directory
    if i >= 0:
        cd_size, cd_off = struct.unpack('<QQ', tail[i + 40:i + 56])
    else:
        i = tail.rfind(b'PK\x05\x06'); cd_size, cd_off = struct.unpack('<II', tail[i + 12:i + 20])
    cd = rng(url, cd_off, cd_off + cd_size - 1)
    ents, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b'PK\x01\x02':
        comp, = struct.unpack('<H', cd[p + 10:p + 12]); csz, usz = struct.unpack('<II', cd[p + 20:p + 28])
        nl, xl, cl = struct.unpack('<HHH', cd[p + 28:p + 34]); off, = struct.unpack('<I', cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nl].decode(); x = cd[p + 46 + nl:p + 46 + nl + xl]
        q = 0
        while q < len(x):                                              # zip64 extra field
            hid, hl = struct.unpack('<HH', x[q:q + 4]); body = x[q + 4:q + 4 + hl]; k = 0
            if hid == 1:
                if usz == 0xFFFFFFFF: usz, = struct.unpack('<Q', body[k:k + 8]); k += 8
                if csz == 0xFFFFFFFF: csz, = struct.unpack('<Q', body[k:k + 8]); k += 8
                if off == 0xFFFFFFFF: off, = struct.unpack('<Q', body[k:k + 8]); k += 8
            q += 4 + hl
        assert comp == 0, f'{name}: compressed entries not supported'
        ents.append((off, name, csz)); p += 46 + nl + xl + cl
    return sorted(ents)


class Restricted(pickle.Unpickler):
    def __init__(self, f, storages):
        super().__init__(f); self.st = storages

    def find_class(self, mod, name):
        if (mod, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        if (mod, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return lambda s, off, size, stride, *a: torch.as_strided(s, size, stride, off)
        if mod == 'torch' and name.endswith('Storage'):
            return name
        raise pickle.UnpicklingError(f'blocked global {mod}.{name}')

    def persistent_load(self, pid):
        assert pid[0] == 'storage'
        return self.st[str(pid[2])]


def fetch(fn):
    out = OUT / fn
    if out.exists():
        print('have', out); return
    OUT.mkdir(parents=True, exist_ok=True)
    hsize, hsha = hub_meta(fn)
    url, size = resolve(fn); size = size or hsize
    ents = central_dir(url, size)
    prefix = ents[0][1].split('/')[0]
    by_name = {n: (o, c) for o, n, c in ents}
    # local header sizes (name + extra) are needed to find each entry's data start
    t0 = time.time(); h = hashlib.sha256(); storages = {}; pkl = None
    req = urllib.request.Request(url, headers=UA)
    r = urllib.request.urlopen(req, timeout=300)
    pos = 0; buf = b''

    def read(n):
        nonlocal pos
        chunks = []; need = n
        while need:
            b = r.read(min(need, 1 << 24))
            if not b:
                raise IOError('stream ended early')
            h.update(b); chunks.append(b); need -= len(b)
        pos += n
        return b''.join(chunks)

    for off, name, csz in ents:
        if off > pos:
            read(off - pos)
        hdr = read(30); nl, xl = struct.unpack('<HH', hdr[26:30]); read(nl + xl)
        data = read(csz)
        key = name[len(prefix) + 1:]
        if key == 'data.pkl':
            pkl = data
        elif key.startswith('data/'):
            a = np.frombuffer(data, dtype=np.float32) if len(data) % 4 == 0 else None
            storages[key[5:]] = torch.from_numpy(a.copy()).to(torch.bfloat16) if a is not None else data
    while True:                                                           # rest of the file (central directory) for the hash
        b = r.read(1 << 24)
        if not b:
            break
        h.update(b); pos += len(b)
    sha = h.hexdigest()
    if hsha and sha != hsha:
        sys.exit(f'{fn}: sha256 mismatch {sha} != hub {hsha} -> nothing written')
    sd = Restricted(io.BytesIO(pkl), storages).load()
    n = sum(v.numel() for v in sd.values()); dt = {str(v.dtype) for v in sd.values()}
    tmp = out.with_suffix('.tmp'); torch.save(sd, tmp); os.replace(tmp, out)
    print(json.dumps(dict(file=fn, sha256_ok=bool(hsha) and sha == hsha, sha256=sha, tensors=len(sd), params_M=round(n / 1e6, 1),
                          dtypes=sorted(dt), out_gb=round(out.stat().st_size / 1e9, 2), seconds=round(time.time() - t0))), flush=True)


if __name__ == '__main__':
    for fn in sys.argv[1:]:
        fetch(fn)
