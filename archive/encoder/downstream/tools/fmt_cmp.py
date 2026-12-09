"""fmt_cmp.py 'LINE from evalenc cmp' -> compact 'yaw -x% r3-v7f ... POOLED p% +- se% (d +- se m, wins/n)'"""
import re, sys
l = sys.argv[1]; out = []
for s, d, se, p, w, n in re.findall(r"(\S+): ([+-][\d.]+) \+- ([\d.]+) \(([+-][\d.]+) %, (\d+)/(\d+)", l):
    d, se, p = float(d), float(se), float(p)
    sep = abs(se * p / d) if d else 0.0
    out.append(f"{s.replace('-dev', '')} {p:+.1f}+-{sep:.1f}%" + (f" ({d:+.3f}+-{se:.3f} m, {w}/{n} better)" if s == 'POOLED' else ''))
print(' '.join(out), end='')


def pooled(l):
    """(pooled change %, se %) from an evalenc cmp line"""
    for s, d, se, p, w, n in re.findall(r"(\S+): ([+-][\d.]+) \+- ([\d.]+) \(([+-][\d.]+) %, (\d+)/(\d+)", l):
        if s == 'POOLED':
            d, se, p = float(d), float(se), float(p); return p, (abs(se * p / d) if d else 0.0)
