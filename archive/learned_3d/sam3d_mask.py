"""Object mask for SAM 3D inputs: OpenCV GrabCut inside a hand-chosen box (fractions of the image), largest component.
   python sam3d_mask.py IN.jpg OUT.png x0 y0 x1 y1 [--iters 8] [--overlay OV.jpg]
Writes RGBA (alpha = mask). SAM 3D tolerates background clutter better than TRELLIS (it crops around the mask and also
sees the full image), so the mask only has to cover the object."""
import argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('box', nargs=4, type=float)
ap.add_argument('--iters', type=int, default=8); ap.add_argument('--overlay')
ap.add_argument('--fgline', action='append', default=[], help='x0,y0,x1,y1 (fractions): definite foreground stroke (thin parts)')
ap.add_argument('--bgline', action='append', default=[], help='x0,y0,x1,y1: definite background stroke')
ap.add_argument('--fghue', default=None, help='hmin,hmax,smin,vmin (OpenCV HSV): pixels in the box with this colour = definite fg')
a = ap.parse_args()
im = cv2.imread(a.inp); H, W = im.shape[:2]
x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(a.box, (W, H, W, H)))
m = np.zeros((H, W), np.uint8); bg = np.zeros((1, 65), np.float64); fg = np.zeros((1, 65), np.float64)
if a.fgline or a.fghue or a.bgline:
    m[y0:y1, x0:x1] = cv2.GC_PR_BGD
    if a.fghue:
        h0, h1, s0, v0 = (int(v) for v in a.fghue.split(','))
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); sel = (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 1] >= s0) & (hsv[..., 2] >= v0)
        box = np.zeros_like(sel); box[y0:y1, x0:x1] = True
        m[sel & box] = cv2.GC_FGD
    for l in a.fgline:
        u0, v0_, u1, v1 = (float(v) for v in l.split(','))
        cv2.line(m, (int(u0 * W), int(v0_ * H)), (int(u1 * W), int(v1 * H)), int(cv2.GC_FGD), max(3, W // 200))
    for l in a.bgline:
        u0, v0_, u1, v1 = (float(v) for v in l.split(','))
        cv2.line(m, (int(u0 * W), int(v0_ * H)), (int(u1 * W), int(v1 * H)), int(cv2.GC_BGD), max(9, W // 60))
    cv2.grabCut(im, m, None, bg, fg, a.iters, cv2.GC_INIT_WITH_MASK)
else:
    cv2.grabCut(im, m, (x0, y0, x1 - x0, y1 - y0), bg, fg, a.iters, cv2.GC_INIT_WITH_RECT)
mk = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(mk)
if n > 1:
    mk = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
cv2.imwrite(a.out, np.dstack([im, mk * 255]))
if a.overlay:
    ov = im.copy(); ov[mk == 0] = (ov[mk == 0] * 0.25).astype(np.uint8); cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 0, 255), 2)
    cv2.imwrite(a.overlay, ov)
print(a.out, 'mask fraction', round(float(mk.mean()), 3))
