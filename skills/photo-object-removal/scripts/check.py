import argparse
import cv2
import numpy as np

ap = argparse.ArgumentParser(description="Tables across the patch, one row per horizontal band, one column per strip: fine-detail energy and Lab a*/b* color. A patch that matches its surroundings shows no step between columns inside and outside it.")
ap.add_argument("image")
ap.add_argument("--x0", type=int, required=True)
ap.add_argument("--x1", type=int, required=True)
ap.add_argument("--band", type=int, default=300)
ap.add_argument("--strip", type=int, default=150)
ap.add_argument("--crop", help="also write a 100%% crop 'y0:y1,x0:x1'")
ap.add_argument("--crop-out", default="crop.jpg")
a = ap.parse_args()

x = cv2.imread(a.image, cv2.IMREAD_UNCHANGED)[..., :3]
f = x.astype(np.float32) / (65535 if x.dtype == np.uint16 else 255)
g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
detail = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)) * 1000
lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
cols = range(a.x0, a.x1, a.strip)
for name, m in (("detail x1000", detail), ("a* (green-/red+)", lab[..., 1]), ("b* (blue-/yellow+)", lab[..., 2])):
    print(f"\n{name}   columns from x={a.x0} every {a.strip}px")
    for y in range(0, f.shape[0], a.band):
        row = m[y:y + a.band].mean(0)
        print(f"{y:5d}", " ".join(f"{row[c:c + a.strip].mean():6.1f}" for c in cols))
if a.crop:
    (y0, y1), (x0, x1) = [tuple(int(v) for v in r.split(":")) for r in a.crop.split(",")]
    cv2.imwrite(a.crop_out, (f[y0:y1, x0:x1] * 255).astype(np.uint8))
