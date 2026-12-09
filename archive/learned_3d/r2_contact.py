"""contact sheet: python r2_contact.py OUT.jpg IMG... (tiles 320 px, labelled with the file stem)"""
import sys, cv2, numpy as np
from pathlib import Path
t = []
for p in sys.argv[2:]:
    a = cv2.imread(p); s = 320 / max(a.shape[:2]); a = cv2.resize(a, None, fx=s, fy=s); b = np.zeros((320, 320, 3), np.uint8)
    b[:a.shape[0], :a.shape[1]] = a; cv2.putText(b, Path(p).stem, (5, 20), 0, 0.6, (0, 0, 255), 2); t.append(b)
while len(t) % 6: t.append(np.zeros_like(t[0]))
cv2.imwrite(sys.argv[1], np.concatenate([np.concatenate(t[i:i + 6], 1) for i in range(0, len(t), 6)], 0))
