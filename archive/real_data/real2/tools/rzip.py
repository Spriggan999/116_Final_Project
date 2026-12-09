"""Extract selected members from a remote zip (optionally a stored zip inside a remote zip) with HTTP range requests.
    python -I rzip.py URL OUTDIR [--inner NAME_SUBSTR] --keep SUBSTR [SUBSTR ...] [--list]
Resumable: members already extracted with the right size are skipped. One connection, 16 MB read-ahead, backs off on 429.
Members are written flat-ish: OUTDIR/<path inside the (inner) zip>. Never executes anything downloaded."""
import argparse, io, os, sys, time, urllib.request, zipfile
from pathlib import Path

UA = {'User-Agent': 'Python-urllib/3 (dataset range reader)'}


class HttpFile(io.RawIOBase):
    BLOCK = 16 << 20

    def __init__(self, url):
        self.url = url; self.pos = 0; self.cache = {}; self.bytes = 0
        r = self._get(0, 0, head=True)
        self.size = r

    def _get(self, a, b, head=False):
        for attempt in range(15):
            try:
                req = urllib.request.Request(self.url, headers={**UA, 'Range': f'bytes={a}-{b}'})
                with urllib.request.urlopen(req, timeout=180) as r:
                    if head:
                        self.url = r.geturl()
                        return int(r.headers['Content-Range'].split('/')[-1])
                    data = r.read()
                if len(data) == b - a + 1:
                    self.bytes += len(data)
                    return data
            except Exception as e:
                print('retry', a, attempt, e, flush=True)
                if '429' in str(e):
                    time.sleep(30 * (attempt + 1)); continue
            time.sleep(3 * (attempt + 1))
        raise RuntimeError(f'range {a}-{b} failed')

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            if len(self.cache) > 4:
                self.cache.pop(next(iter(self.cache)))
            a = i * self.BLOCK
            self.cache[i] = self._get(a, min(self.size, a + self.BLOCK) - 1)
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos)); out = bytearray()
        while n > 0:
            i, o = divmod(self.pos, self.BLOCK); blk = self._block(i)
            chunk = blk[o:o + n]; out += chunk; self.pos += len(chunk); n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


class SubFile(io.RawIOBase):
    def __init__(self, f, off, size):
        self.f, self.off, self.size, self.pos = f, off, size, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o if w == 0 else (self.pos + o if w == 1 else self.size + o); return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos)); self.f.seek(self.off + self.pos); d = self.f.read(n); self.pos += len(d); return d
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def data_offset(f, info):
    f.seek(info.header_offset); h = f.read(30)
    return info.header_offset + 30 + int.from_bytes(h[26:28], 'little') + int.from_bytes(h[28:30], 'little')


ap = argparse.ArgumentParser(); ap.add_argument('url'); ap.add_argument('out')
ap.add_argument('--inner'); ap.add_argument('--keep', nargs='*', default=[]); ap.add_argument('--list', action='store_true')
a = ap.parse_args()
hf = HttpFile(a.url); z = zipfile.ZipFile(hf)
if a.inner:
    cand = [i for i in z.infolist() if a.inner in i.filename and i.filename.endswith('.zip')]
    if a.list and not cand:
        for i in z.infolist(): print(i.filename, i.compress_size, i.compress_type)
        sys.exit()
    inf = cand[0]
    assert inf.compress_type == 0, 'inner zip is compressed; nested range reading needs a stored member'
    print('inner', inf.filename, inf.file_size, flush=True)
    z = zipfile.ZipFile(SubFile(hf, data_offset(hf, inf), inf.file_size))
if a.list:
    for i in z.infolist(): print(i.filename, i.file_size, i.compress_type)
    sys.exit()
want = [i for i in z.infolist() if not i.is_dir() and any(k in i.filename for k in a.keep)]
want.sort(key=lambda i: i.header_offset)
out = Path(a.out); t0 = time.time(); done = 0
for i in want:
    dst = out / i.filename
    if dst.exists() and dst.stat().st_size == i.file_size:
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    with z.open(i) as s, open(str(dst) + '.part', 'wb') as d:
        while True:
            b = s.read(8 << 20)
            if not b: break
            d.write(b)
    os.replace(str(dst) + '.part', dst); done += 1
    if done % 500 == 0:
        print(f'{done}/{len(want)}  {hf.bytes / 1e6:.0f} MB  {hf.bytes / 1e6 / (time.time() - t0):.1f} MB/s', flush=True)
print('ALL DONE', len(want), f'{hf.bytes / 1e6:.0f} MB', flush=True)
