"""enc/tools/zip_salvage.py (encdata): make a TRUNCATED download usable in place.
usage: zip_salvage.py FILE.zip [--dry]
(no central directory). This walks the local file headers (also entries with data descriptors: deflate streams are decoded to
find their end, CRC-32 checked), truncates the file after the last COMPLETE member and appends a fresh central directory.
Members are written in frame order, so the result is the first N frames of the trajectory. Prints 'SALVAGED <n> members'."""
import sys, struct, zlib, os
p = sys.argv[1]; dry = '--dry' in sys.argv
size = os.path.getsize(p); f = open(p, 'rb' if dry else 'r+b')
off = 0; ents = []
while off + 30 <= size:
    f.seek(off); h = f.read(30)
    if h[:4] != b'PK\x03\x04':
        break
    _, ver, fl, comp, tm, dt, crc, cs, us, nl, el = struct.unpack('<IHHHHHIIIHH', h)
    name = f.read(nl); f.read(el); d0 = off + 30 + nl + el
    if fl & 8:
        if comp != 8:
            break
        dec = zlib.decompressobj(-15); c = zlib.crc32(b''); n_out = 0; pos = d0; ok = False
        f.seek(d0)
        while pos < size:
            chunk = f.read(1 << 20); out = dec.decompress(chunk); c = zlib.crc32(out, c); n_out += len(out)
            if dec.eof:
                cs = (pos + len(chunk) - len(dec.unused_data)) - d0; ok = True; break
            pos += len(chunk)
        if not ok:
            break
        f.seek(d0 + cs); dd = f.read(16)
        if dd[:4] == b'PK\x07\x08':
            dcrc, dcs, dus = struct.unpack('<III', dd[4:16]); end = d0 + cs + 16
        else:
            dcrc, dcs, dus = struct.unpack('<III', dd[:12]); end = d0 + cs + 12
        if end > size or dcrc != c or dcs != cs or dus != n_out:
            break
        crc, us = dcrc, dus
    else:
        end = d0 + cs
        if end > size:
            break
    ents.append((name, ver, fl, comp, tm, dt, crc, cs, us, off)); off = end
print(f'{p}: {len(ents)} complete members, {off} of {size} bytes', flush=True)
if dry or not ents:
    sys.exit(0 if ents else 1)
f.seek(off); f.truncate(off); cd0 = off; cd = b''
for name, ver, fl, comp, tm, dt, crc, cs, us, lo in ents:
    cd += struct.pack('<IHHHHHHIIIHHHHHII', 0x02014b50, 20, ver, fl, comp, tm, dt, crc, cs, us, len(name), 0, 0, 0, 0, 0, lo) + name
f.write(cd); f.write(struct.pack('<IHHHHIIH', 0x06054b50, 0, 0, len(ents), len(ents), len(cd), cd0, 0)); f.close()
print(f'SALVAGED {len(ents)} members', flush=True)
