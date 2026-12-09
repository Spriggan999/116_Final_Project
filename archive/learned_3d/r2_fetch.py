"""Download Wikimedia Commons files (CC0 / public domain only) as <= WIDTH px thumbnails into their own directory and record
them in a sources.tsv. Polite: uses r2_commons.call (1 API request / 4 s, back-off on 429).
    python3 -I r2_fetch.py OUT_DIR SOURCES_TSV "File:A.jpg" "File:B.jpg" ... [--width 1600] [--prefix name]
Refuses any file whose LicenseShortName is not CC0 / Public domain / PDM. Resumable (existing files are skipped).
Videos: pass --orig to fetch the original file (transcodes are not used); size cap --max-mb.
"""
import sys, os, time, re, argparse, urllib.request, urllib.parse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_commons import call, UA

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('tsv'); ap.add_argument('titles', nargs='+')
ap.add_argument('--width', type=int, default=1600); ap.add_argument('--prefix', default=''); ap.add_argument('--orig', action='store_true')
ap.add_argument('--max-mb', type=float, default=150)
a = ap.parse_args()
a.titles = [t if t.startswith('File:') else 'File:' + t for t in a.titles]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
d = call(dict(action='query', titles='|'.join(a.titles), prop='imageinfo', iiprop='url|size|extmetadata|mime',
              iiurlwidth=a.width, iiextmetadatafilter='LicenseShortName|Artist'))
pages = {p['title']: p for p in d['query']['pages'].values()}
for i, t in enumerate(a.titles):
    t = t if t.startswith('File:') else 'File:' + t
    p = pages.get(t) or pages.get(t.replace('_', ' '))
    if not p or 'imageinfo' not in p:
        print('missing', t); continue
    ii = p['imageinfo'][0]; lic = ii['extmetadata'].get('LicenseShortName', {}).get('value', '')
    artist = re.sub('<[^>]+>', '', ii['extmetadata'].get('Artist', {}).get('value', ''))[:80].replace('\t', ' ')
    if not re.search(r'cc0|public domain|pdm', lic, re.I):
        print('REFUSED (licence)', lic, t); continue
    url = ii['url'] if a.orig else ii.get('thumburl', ii['url'])
    if a.orig and ii['size'] > a.max_mb * 1e6:
        print('too big', ii['size'], t); continue
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or '.bin'
    dst = out / f'{a.prefix}{i:02d}{ext}'
    if not (dst.exists() and dst.stat().st_size > 0):
        for attempt in range(5):
            try:
                time.sleep(2)
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                    dst.write_bytes(r.read())
                break
            except urllib.error.HTTPError as e:
                s = 30 * 2 ** attempt; print('HTTP', e.code, 'backoff', s); time.sleep(s)
        with open(a.tsv, 'a') as f:
            f.write(f"{dst}\t{lic}\t{ii['url']}\t{ii['descriptionurl']}\t{t[5:]}\t{artist}\n")
    print('ok', dst.name, lic, t[5:90])
