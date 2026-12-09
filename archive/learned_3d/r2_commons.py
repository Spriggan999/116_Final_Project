"""Wikimedia Commons search with licence metadata, polite (1 request / 4 s, back off on 429 / maxlag).
    python3 -I r2_commons.py OUT.json "query 1" "query 2" ... [--video] [--limit 50]
Each hit: title, licence short name, size, width/height, duration, url, page, artist. Only for finding CC0 / PD inputs;
nothing is downloaded here except API JSON.
"""
import json, sys, time, urllib.request, urllib.parse, argparse, re

UA = {'User-Agent': 'scene-asset-research/0.1 (non-commercial course project; low request rate)'}
API = 'https://commons.wikimedia.org/w/api.php'
_last = [0.0]


def call(params):
    params = dict(params, format='json', maxlag='5')
    url = API + '?' + urllib.parse.urlencode(params)
    for attempt in range(6):
        wait = 4.0 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                d = json.loads(r.read())
            if 'error' in d and d['error'].get('code') == 'maxlag':
                time.sleep(10 * (attempt + 1)); continue
            return d
        except urllib.error.HTTPError as e:
            ra = e.headers.get('Retry-After')
            s = int(ra) if ra and ra.isdigit() else 30 * (2 ** attempt)
            print('HTTP', e.code, 'backing off', s, 's', file=sys.stderr, flush=True)
            time.sleep(s)
        except Exception as e:
            print('error', e, file=sys.stderr); time.sleep(10 * (attempt + 1))
    raise RuntimeError('giving up')


def strip(h):
    return re.sub('<[^>]+>', '', h or '').strip()


def info(titles):
    out = []
    for i in range(0, len(titles), 40):
        d = call(dict(action='query', titles='|'.join(titles[i:i + 40]), prop='imageinfo',
                      iiprop='url|size|extmetadata|mime', iiextmetadatafilter='LicenseShortName|License|Artist|DateTimeOriginal|ImageDescription'))
        for p in d.get('query', {}).get('pages', {}).values():
            ii = (p.get('imageinfo') or [{}])[0]; em = ii.get('extmetadata', {})
            out.append(dict(title=p.get('title'), lic=em.get('LicenseShortName', {}).get('value'), license=em.get('License', {}).get('value'),
                            mime=ii.get('mime'), size=ii.get('size'), w=ii.get('width'), h=ii.get('height'), dur=ii.get('duration'),
                            url=ii.get('url'), page=ii.get('descriptionurl'), artist=strip(em.get('Artist', {}).get('value'))[:80],
                            date=strip(em.get('DateTimeOriginal', {}).get('value'))[:20], desc=strip(em.get('ImageDescription', {}).get('value'))[:160]))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('q', nargs='+')
    ap.add_argument('--video', action='store_true'); ap.add_argument('--limit', type=int, default=50)
    ap.add_argument('--category', action='store_true', help='q are category names: list their files')
    a = ap.parse_args()
    res = {}
    for q in a.q:
        if a.category:
            d = call(dict(action='query', list='categorymembers', cmtitle='Category:' + q, cmtype='file', cmlimit=a.limit))
            titles = [x['title'] for x in d.get('query', {}).get('categorymembers', [])]
        else:
            d = call(dict(action='query', list='search', srsearch=q + (' filetype:video' if a.video else ' filetype:bitmap'),
                          srnamespace=6, srlimit=a.limit))
            titles = [x['title'] for x in d.get('query', {}).get('search', [])]
        hits = info(titles) if titles else []
        res[q] = hits
        free = [h for h in hits if h['lic'] and re.search(r'cc0|public domain|pd', h['lic'], re.I)]
        print(f'== {q}: {len(hits)} hits, {len(free)} CC0/PD', flush=True)
        for h in free:
            print(f"  {h['lic'][:22]:22s} {h['w']}x{h['h']} dur={h['dur']} {h['title'][5:95]}", flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)
