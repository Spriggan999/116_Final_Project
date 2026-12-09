"""Stream a deflated zip that sits inside a remote zip and extract selected members while reading it front to back
(a compressed inner zip cannot be range-read). Downloads the inner member once.
    python -I rzipstream.py URL INNER_NAME_SUBSTR OUTDIR SUBSTR [SUBSTR ...]
Writes OUTDIR/<member path>; writes OUTDIR/.complete at the end. Restart = start over (skips nothing)."""
import struct, sys, time, zlib, zipfile, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import importlib.util
spec = importlib.util.spec_from_file_location('rz', str(Path(__file__).parent / 'rzhttp.py')); rz = importlib.util.module_from_spec(spec); spec.loader.exec_module(rz)

url, inner, out, keys = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
hf = rz.HttpFile(url); z = zipfile.ZipFile(hf)
inf = [i for i in z.infolist() if inner in i.filename and i.filename.endswith('.zip')][0]
print('inner', inf.filename, inf.compress_size, flush=True)
s = z.open(inf)
buf = bytearray(); eof = False


def need(n):
    global eof
    while len(buf) < n and not eof:
        d = s.read(4 << 20)
        if not d: eof = True
        buf.extend(d)
    return len(buf) >= n


def take(n):
    need(n); d = bytes(buf[:n]); del buf[:n]; return d


t0 = time.time(); n_out = 0
while need(4):
    sig = bytes(buf[:4])
    if sig != b'PK\x03\x04':
        print('end of local headers', sig, flush=True); break
    h = take(30)
    _, ver, flag, meth, _, _, crc, csize, usize, nlen, xlen = struct.unpack('<IHHHHHIIIHH', h)
    name = take(nlen).decode('utf-8', 'replace'); extra = take(xlen)
    if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF:   # zip64 sizes in extra field
        p = 0
        while p + 4 <= len(extra):
            hid, hl = struct.unpack('<HH', extra[p:p + 4])
            if hid == 1:
                vals = struct.unpack('<' + 'Q' * (hl // 8), extra[p + 4:p + 4 + hl]); usize, csize = vals[0], vals[1]
            p += 4 + hl
    keep = any(k in name for k in keys) and not name.endswith('/')
    fh = None
    if keep:
        dst = out / name; dst.parent.mkdir(parents=True, exist_ok=True); fh = open(dst, 'wb')
    if flag & 8 and meth == 8:      # sizes unknown: inflate until the stream ends
        dobj = zlib.decompressobj(-15)
        while True:
            need(1 << 16); chunk = bytes(buf[:1 << 16]); del buf[:1 << 16]
            data = dobj.decompress(chunk)
            if fh: fh.write(data)
            if dobj.eof:
                buf[:0] = dobj.unused_data; break
        take(16 if need(4) and bytes(buf[:4]) == b'PK\x07\x08' else 12)
    else:
        if flag & 8: raise SystemExit('stored member with data descriptor: unsupported')
        rem = csize; dobj = zlib.decompressobj(-15) if meth == 8 else None
        while rem > 0:
            need(min(rem, 4 << 20)); k = min(rem, len(buf), 4 << 20); chunk = bytes(buf[:k]); del buf[:k]; rem -= k
            if fh: fh.write(dobj.decompress(chunk) if dobj else chunk)
        if fh and dobj: fh.write(dobj.flush())
    if fh:
        fh.close(); n_out += 1
        if n_out % 500 == 0:
            print(f'{n_out} files, {hf.bytes / 1e6:.0f} MB, {hf.bytes / 1e6 / (time.time() - t0):.1f} MB/s', flush=True)
(out / '.complete').write_text(f'{n_out}\n')
print('ALL DONE', n_out, f'{hf.bytes / 1e6:.0f} MB', flush=True)
