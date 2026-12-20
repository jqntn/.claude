import argparse
import cv2
import numpy as np
import torch
import spandrel

ap = argparse.ArgumentParser(description="Tiled super-resolution with any spandrel-supported model (SwinIR, ESRGAN, ...). Writes a 16-bit TIFF.")
ap.add_argument("model", help="model weights (.pth/.safetensors)")
ap.add_argument("src", help="image to upscale (8 or 16 bit)")
ap.add_argument("dst", help="output 16-bit TIFF")
ap.add_argument("--tile", type=int, default=384)
ap.add_argument("--overlap", type=int, default=32)
a = ap.parse_args()

model = spandrel.ModelLoader().load_from_file(a.model).cuda().eval()
sc = model.scale
x = cv2.imread(a.src, cv2.IMREAD_UNCHANGED)[..., :3]
x = (x.astype(np.float32) / (65535 if x.dtype == np.uint16 else 255))[..., ::-1].copy()
H, W = x.shape[:2]
t, ov = a.tile, a.overlap
out = np.zeros((H * sc, W * sc, 3), np.float32)
wsum = np.zeros((H * sc, W * sc, 1), np.float32)
ramp = lambda n: np.minimum(np.minimum(np.arange(n) + 1, np.arange(n)[::-1] + 1) / (ov * sc), 1).astype(np.float32)
with torch.no_grad():
    for y0 in range(0, H, t - 2 * ov):
        for x0 in range(0, W, t - 2 * ov):
            y1, x1 = min(y0 + t, H), min(x0 + t, W)
            ya, xa = max(0, y1 - t), max(0, x1 - t)
            tile = torch.from_numpy(x[ya:y1, xa:x1]).permute(2, 0, 1)[None].cuda()
            o = model(tile)[0].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy()
            wgt = (ramp(o.shape[0])[:, None] * ramp(o.shape[1])[None, :])[..., None]
            out[ya * sc:y1 * sc, xa * sc:x1 * sc] += o * wgt
            wsum[ya * sc:y1 * sc, xa * sc:x1 * sc] += wgt
            if x1 == W:
                break
        if y1 == H:
            break
out /= wsum
cv2.imwrite(a.dst, (out[..., ::-1] * 65535 + 0.5).astype(np.uint16))
print("upscaled", (W, H), "->", (W * sc, H * sc))
