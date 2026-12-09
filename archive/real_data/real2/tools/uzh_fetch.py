"""Fetch only the left-camera PNGs + text files of a UZH-FPV sequence zip by per-member HTTP range requests
(3 persistent connections). Resumable (existing files skipped). Writes OUT/.complete when done.
    python -I uzh_fetch.py URL OUT"""
import http.client, os, struct, sys, threading, time, zlib, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
import importlib.util
spec = importlib.util.spec_from_file_location('rz', str(Path(__file__).parent / 'rzhttp.py')); rz = importlib.util.module_from_spec(spec); spec.loader.exec_module(rz)
url, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
hf = rz.HttpFile(url); z = zipfile.ZipFile(hf); u = urlparse(hf.url)
want = [i for i in z.infolist() if not i.is_dir() and ('image_0_' in i.filename or i.filename.endswith('.txt'))]
todo = [i for i in want if not ((out / i.filename).exists() and (out / i.filename).stat().st_size == i.file_size)]
print(f'{len(want)} members, {len(todo)} to fetch, {sum(i.compress_size for i in todo) / 1e6:.0f} MB', flush=True)
local = threading.local(); stats = dict(n=0, b=0); t0 = time.time(); lock = threading.Lock()


def get(a, b):
    for attempt in range(12):
        try:
            if getattr(local, 'c', None) is None:
                local.c = http.client.HTTPSConnection(u.netloc, timeout=120)
            local.c.request('GET', u.path, headers={'Range': f'bytes={a}-{b - 1}', 'User-Agent': 'Python-urllib/3 (dataset range reader)'})
            r = local.c.getresponse(); d = r.read()
            if r.status == 429:
                local.c = None; time.sleep(30 * (attempt + 1)); continue
            if r.status == 206 and len(d) == b - a:
                return d
            print('bad', r.status, len(d), flush=True)
        except Exception as e:
            print('retry', attempt, e, flush=True); local.c = None
        time.sleep(2 * (attempt + 1))
    raise RuntimeError('range failed')


def one(i):
    a = i.header_offset; d = get(a, min(hf.size, a + 30 + len(i.filename.encode()) + 256 + i.compress_size))
    n, x = struct.unpack('<HH', d[26:30]); s = 30 + n + x; raw = d[s:s + i.compress_size]
    data = zlib.decompress(raw, -15) if i.compress_type == 8 else raw
    assert len(data) == i.file_size and zlib.crc32(data) == i.CRC
    dst = out / i.filename; dst.parent.mkdir(parents=True, exist_ok=True)
    with open(str(dst) + '.part', 'wb') as f: f.write(data)
    os.replace(str(dst) + '.part', dst)
    with lock:
        stats['n'] += 1; stats['b'] += len(d)
        if stats['n'] % 400 == 0:
            print(f"{stats['n']}/{len(todo)}  {stats['b'] / 1e6:.0f} MB  {stats['b'] / 1e6 / (time.time() - t0):.2f} MB/s", flush=True)


with ThreadPoolExecutor(3) as pool:
    list(pool.map(one, todo))
(out / '.complete').write_text('ok\n'); print('ALL DONE', flush=True)
