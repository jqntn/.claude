import argparse
import cv2
import numpy as np

ap = argparse.ArgumentParser(description="Use the upscaled donor only where the scene is in focus; keep a plain resize in out-of-focus areas so the upscaler cannot invent texture in bokeh.")
ap.add_argument("donor", help="low-res AI-filled image (the upscaler's input)")
ap.add_argument("sr", help="upscaled donor from sr.py")
ap.add_argument("dst", help="output 16-bit TIFF, the donor for patch.py")
ap.add_argument("--lo", type=float, default=0.010, help="focus energy below which the plain resize is used")
ap.add_argument("--span", type=float, default=0.012, help="ramp width from plain resize to the upscaled donor")
ap.add_argument("--map", help="optional JPEG of the focus weight")
a = ap.parse_args()

load = lambda p: (lambda x: x.astype(np.float32) / (65535 if x.dtype == np.uint16 else 255))(cv2.imread(p, cv2.IMREAD_UNCHANGED)[..., :3])
donor, sr = load(a.donor), load(a.sr)
h, w = sr.shape[:2]
ref = cv2.resize(donor, (1150, round(donor.shape[0] * 1150 / donor.shape[1])), interpolation=cv2.INTER_AREA)
g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
e = cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)), (0, 0), 8)
t = np.clip((e - a.lo) / a.span, 0, 1)
t = t * t * (3 - 2 * t)
wgt = cv2.resize(t, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
soft = cv2.resize(donor, (w, h), interpolation=cv2.INTER_CUBIC)
cv2.imwrite(a.dst, (np.clip(wgt * sr + (1 - wgt) * soft, 0, 1) * 65535 + 0.5).astype(np.uint16))
if a.map:
    cv2.imwrite(a.map, (t * 255).astype(np.uint8))
print("in-focus share", round(float(t.mean()), 3))
