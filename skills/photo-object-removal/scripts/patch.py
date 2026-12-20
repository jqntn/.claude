import argparse
import shutil
import sys
import cv2
import numpy as np
import tifffile

ap = argparse.ArgumentParser(description="Composite an object-free donor into the original photo inside the object's region: affine alignment, halo-aware mask, tone matching, grain synthesis. The original file is copied and only its pixels are rewritten, so EXIF/XMP survive.")
ap.add_argument("original", help="original photo, ideally an uncompressed 16-bit TIFF")
ap.add_argument("donor", help="object-free version of the same frame, any resolution (from blend_focus.py, or the raw AI image)")
ap.add_argument("output", help="new file; never the original")
ap.add_argument("--poly", required=True, help="object core polygon in original pixels: 'x,y;x,y;...'")
ap.add_argument("--grain", required=True, help="flat out-of-focus sample rects away from the object: 'y0:y1,x0:x1;...'")
ap.add_argument("--halo-lo", type=float, default=0.04, help="halo threshold, as a share of the object's color strength in its core")
ap.add_argument("--halo-span", type=float, default=0.15, help="halo ramp width, same unit")
ap.add_argument("--preview", help="folder for final.jpg and alpha.jpg")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if a.output == a.original:
    sys.exit("output must differ from the original")


def load(p):
    x = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if x is None:
        sys.exit(f"cannot read {p}")
    return x[..., :3].astype(np.float32) / (65535 if x.dtype == np.uint16 else 255), x.dtype


im, odt = load(a.original)
donor, _ = load(a.donor)
H, W = im.shape[:2]
disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

poly = np.array([[int(v) for v in p.split(",")] for p in a.poly.split(";")], np.int32)
core = np.zeros((H, W), np.uint8)
cv2.fillPoly(core, [poly], 255)

s = 4
g = lambda x: cv2.cvtColor(cv2.resize(x, (W // s, H // s), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
valid = cv2.resize(255 - cv2.dilate(core, disk(150)), (W // s, H // s), interpolation=cv2.INTER_NEAREST)
up = cv2.resize(donor, (W, H), interpolation=cv2.INTER_AREA if donor.shape[1] > W else cv2.INTER_CUBIC)
warp = np.eye(2, 3, dtype=np.float32)
_, warp = cv2.findTransformECC(g(im), g(up), warp, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), valid, 5)
warp[:, 2] *= s
print("affine", warp.round(4).tolist())
al = cv2.warpAffine(up, warp, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)

small = lambda x, q: cv2.resize(x, (W // q, H // q), interpolation=cv2.INTER_AREA)
clean = (cv2.dilate(core, disk(400)) == 0).astype(np.float32)
num = cv2.GaussianBlur(small((im - al) * clean[..., None], 8), (0, 0), 300 / 8)
den = cv2.GaussianBlur(small(clean, 8), (0, 0), 300 / 8)[..., None]
fill = al + cv2.resize(num / np.maximum(den, 1e-4), (W, H), interpolation=cv2.INTER_CUBIC)

dif = im - fill
inside = core > 0
u = dif[inside].mean(0)
u /= np.linalg.norm(u) + 1e-8
proj = dif @ u
strength = float(np.median(proj[inside]))
c = cv2.GaussianBlur(proj, (0, 0), 25)
band = cv2.dilate(core, disk(320)).astype(np.float32) / 255
contam = np.clip((c - a.halo_lo * strength) / (a.halo_span * strength), 0, 1) * band
mask = cv2.dilate(np.maximum(contam, inside.astype(np.float32)), disk(40))
alpha = cv2.GaussianBlur(mask, (0, 0), 20)[..., None]
print("object color direction (BGR)", u.round(2).tolist(), "core strength", round(strength, 3))

unk = cv2.dilate((alpha[..., 0] > 0.01).astype(np.uint8), disk(30))
kn = small((1 - unk).astype(np.float32), 16)
d = cv2.GaussianBlur(small((im - fill) * (1 - unk)[..., None], 16), (0, 0), 3) / np.maximum(cv2.GaussianBlur(kn, (0, 0), 3), 1e-4)[..., None]
fixed = (kn > 0.99)[..., None]
o = np.where(fixed, d, 0).astype(np.float32)
for _ in range(4000):
    p = np.pad(o, ((1, 1), (1, 1), (0, 0)), mode="edge")
    o = np.where(fixed, d, (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4)
fill = fill + cv2.resize(o, (W, H), interpolation=cv2.INTER_CUBIC)

resid = im - cv2.GaussianBlur(im, (0, 0), 2)
lum = cv2.GaussianBlur(im, (0, 0), 3).mean(2)
rects = [[tuple(int(v) for v in r.split(":")) for r in rr.split(",")] for rr in a.grain.split(";")]
rects = [((max(0, y0), min(H, y1)), (max(0, x0), min(W, x1))) for (y0, y1), (x0, x1) in rects]
smp = np.zeros((H, W), bool)
for (y0, y1), (x0, x1) in rects:
    smp[y0:y1, x0:x1] = True
bins = np.arange(0.0, 1.0001, 0.05)
idx = np.digitize(lum[smp], bins)
rs = resid[smp]
cent, sd = [], []
for i in range(1, len(bins)):
    m = idx == i
    if m.sum() > 5000:
        cent.append(bins[i - 1] + 0.025)
        sd.append(rs[m].std(0))
if not cent:
    sys.exit("grain rects too small: need >5000 pixels per brightness bin")
cent, sd = np.array(cent), np.array(sd)
sigma = lambda L: np.stack([np.interp(L, cent, sd[:, ch]) for ch in range(3)], -1).astype(np.float32)
zn = resid[..., 1] / sigma(lum)[..., 1]
tiles = [zn[y:y + 128, x:x + 128] for (y0, y1), (x0, x1) in rects for y in range(y0, y1 - 127, 128) for x in range(x0, x1 - 127, 128)]
if not tiles:
    sys.exit("grain rects must be at least 128x128")
psd = np.mean([np.abs(np.fft.fft2(t)) ** 2 for t in tiles], 0)
k = np.fft.fftshift(np.real(np.fft.ifft2(np.sqrt(psd))))[48:81, 48:81].astype(np.float32)
k /= np.sqrt((k ** 2).sum())
z = cv2.filter2D(np.random.default_rng(a.seed).standard_normal((H, W)).astype(np.float32), -1, k)
print("grain std x1000 at brightness", {round(float(cc), 3): [round(float(v) * 1000, 1) for v in s_] for cc, s_ in zip(cent, sd)})

base = fill * alpha + im * (1 - alpha)
gain = np.sqrt(np.clip(2 * alpha - alpha * alpha, 0, 1))
res = np.clip(base + gain * z[..., None] * sigma(cv2.GaussianBlur(base, (0, 0), 3).mean(2)), 0, 1)
mx = 65535 if odt == np.uint16 else 255
out = (res * mx + np.random.default_rng(a.seed + 1).uniform(0, 1, res.shape)).astype(odt)

shutil.copyfile(a.original, a.output)
try:
    mm = tifffile.memmap(a.output, mode="r+")
    assert mm.shape == out.shape and mm.dtype == out.dtype
    mm[:] = out[..., ::-1]
    mm.flush()
    del mm
    print("wrote pixels in place, metadata kept:", a.output)
except Exception as err:
    cv2.imwrite(a.output, out)
    print("could not rewrite in place (", err, "); wrote a plain file, metadata NOT kept:", a.output)

if a.preview:
    cv2.imwrite(f"{a.preview}/final.jpg", cv2.resize((res * 255).astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_AREA))
    cv2.imwrite(f"{a.preview}/alpha.jpg", cv2.resize((alpha[..., 0] * 255).astype(np.uint8), (W // 8, H // 8)))
