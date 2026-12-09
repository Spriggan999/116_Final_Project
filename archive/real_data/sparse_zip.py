"""Fetch selected members of a big remote zip with parallel HTTP range requests into a sparse local copy, then extract.
    WORKERS=3 python sparse_zip.py URL SPARSE_FILE OUTDIR substring [substring ...]
Resumable (finished 8 MB chunks are logged in SPARSE_FILE.done). Backs off on HTTP 429."""
import sys, zipfile, urllib.request, time, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
url, sparse, out, keys = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
CHUNK = 8 << 20; WORKERS = int(os.environ.get('WORKERS', 3))

def get(a, b):
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b - 1}'})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) == b - a:
                return data
        except Exception as e:
            print('retry', a, attempt, e, flush=True)
            if '429' in str(e):
                time.sleep(30 * (attempt + 1)); continue
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f'range {a}-{b} failed')

for attempt in range(20):
    try:
        req = urllib.request.Request(url, headers={'Range': 'bytes=0-0'})
        with urllib.request.urlopen(req, timeout=60) as r:
            url = r.geturl(); size = int(r.headers['Content-Range'].split('/')[-1])
        break
    except Exception as e:
        print('head retry', e, flush=True); time.sleep(30)
done_file = Path(str(sparse) + '.done')
done = set(done_file.read_text().split()) if done_file.exists() else set()
if not sparse.exists():
    with open(sparse, 'wb') as f:
        f.truncate(size)

def fetch(ranges):
    jobs = []
    for a, b in ranges:
        for s in range(a, b, CHUNK):
            if f'{s}' not in done:
                jobs.append((s, min(b, s + CHUNK)))
    t = time.time(); total = sum(b - a for a, b in jobs); got = 0
    fd = os.open(sparse, os.O_WRONLY)
    with ThreadPoolExecutor(WORKERS) as pool, open(done_file, 'a') as log:
        for (a, b), data in zip(jobs, pool.map(lambda j: get(*j), jobs)):
            os.pwrite(fd, data, a); log.write(f'{a}\n'); log.flush(); got += len(data); done.add(f'{a}')
            if (got // CHUNK) % 25 == 0:
                print(f'{got / 1e9:.2f}/{total / 1e9:.2f} GB  {got / 1e6 / (time.time() - t):.1f} MB/s', flush=True)
    os.close(fd)

fetch([(max(0, size - (64 << 20)), size)])
z = zipfile.ZipFile(sparse)
want = [i for i in z.infolist() if any(k in i.filename for k in keys) and not i.is_dir()]
fetch([(i.header_offset, min(size, i.header_offset + 30 + 1024 + i.compress_size + 65536)) for i in want])
out.mkdir(parents=True, exist_ok=True)
for i in want:
    dst = out / Path(i.filename).name
    if dst.exists() and dst.stat().st_size == i.file_size:
        continue
    with z.open(i) as src, open(str(dst) + '.part', 'wb') as d:
        while True:
            buf = src.read(64 << 20)
            if not buf: break
            d.write(buf)
    os.replace(str(dst) + '.part', dst)
    print('extracted', dst, round(dst.stat().st_size / 1e9, 2), 'GB', flush=True)
print('ALL DONE')
