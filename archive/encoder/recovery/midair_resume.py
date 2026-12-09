"""Resume selected MidAir files; validate zip directories and skip converted trajectories."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit, unquote
import shutil, subprocess, time, zipfile
E = Path('/var/tmp/realism-94445/enc')
RAW = E / 'data/raw_midair'
DONE = E / 'data/queue/done'
FLOOR = int(9.5 * 1024 ** 3)
urls = [s.strip() for s in (RAW / 'download_config.txt').read_text().splitlines() if s.strip()]

def parts(url):
    path = Path(unquote(urlsplit(url).path).lstrip('/'))
    assert path.parts[0] == 'MidAir' and '..' not in path.parts
    return path, path.parts

selected = {}
for url in urls:
    path, p = parts(url)
    if len(p) == 6:
        selected.setdefault((p[1], p[2]), set()).add(p[4])

def converted(p):
    if len(p) == 6:
        return (DONE / f'midair-{p[1]}-{p[2]}-{p[4]}').exists()
    return all((DONE / f'midair-{p[1]}-{p[2]}-{t}').exists() for t in selected.get((p[1], p[2]), []))

def zip_ok(path):
    try:
        with zipfile.ZipFile(path) as z:
            return bool(z.infolist())
    except (OSError, zipfile.BadZipFile):
        return False

BLOCKED_FILE = RAW / 'BLOCKED_403.txt'
BLOCKED = set(l.strip() for l in BLOCKED_FILE.read_text().splitlines() if l.strip()) if BLOCKED_FILE.exists() else set()

def one(url):
    path, p = parts(url)
    if str(path) in BLOCKED:
        print(f'BLOCKED_403 {path} (needs the user to re-submit the MidAir form; not retried)', flush=True)
        return True
    if converted(p):
        print(f'SKIP converted {path}', flush=True)
        return True
    target = RAW / path
    if zip_ok(target):
        print(f'OK {path}', flush=True)
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        if shutil.disk_usage(RAW).free < FLOOR:
            print(f'PAUSED disk floor {path}', flush=True)
            return False
        print(f'RESUME attempt={attempt} {path}', flush=True)
        proc = subprocess.Popen(['wget', '--continue', '--quiet', '--timeout=60', '--tries=3', '-O', str(target), url],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while proc.poll() is None:
            time.sleep(5)
            if shutil.disk_usage(RAW).free < FLOOR:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                print(f'PAUSED disk floor {path}', flush=True)
                return False
        if zip_ok(target):
            print(f'VERIFIED {path}', flush=True)
            return True
        time.sleep(3)
    # members in place (tools/zip_salvage.py) if they cover >= 70 % of a trajectory (2205 frames); frames.zip only
    if target.name == 'frames.zip' and target.exists():
        sal = E / 'tools/zip_salvage.py'; py = __import__('sys').executable
        out = subprocess.run([py, str(sal), str(target), '--dry'], capture_output=True, text=True).stdout
        try:
            n = int(out.split(': ')[1].split(' complete')[0])
        except (IndexError, ValueError):
            n = 0
        if n >= 1540:
            r = subprocess.run([py, str(sal), str(target)], capture_output=True, text=True)
            if r.returncode == 0 and zip_ok(target):
                print(f'SALVAGED {n} frames {path}', flush=True)
                return True
    print(f'INCOMPLETE {path}', flush=True)
    return False

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=2) as ex:
        result = list(ex.map(one, urls))
    print('ALL_DONE' if all(result) else f'NEEDS_RETRY {result.count(False)} files', flush=True)
    raise SystemExit(0 if all(result) else 1)
