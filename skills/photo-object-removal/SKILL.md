---
name: photo-object-removal
description: Remove an object from a photo at full resolution by compositing a low-res AI fill into the original 16-bit TIFF.
disable-model-invocation: true
---

# Photo object removal

The AI image models draw a convincing fill for what hides behind an object, but only at about 1/4 of
the camera's resolution, and they regenerate the whole frame. This technique keeps every original pixel
outside the object, and takes only the hidden area from the AI image, aligned and matched so no seam,
tint or texture change shows at 100%.

## Needs

| what | why |
|---|---|
| the original, ideally an uncompressed 16-bit TIFF | `patch.py` copies the file and rewrites its pixels in place, so EXIF/XMP survive. A compressed file falls back to a plain write without metadata. |
| an object-free version of the same frame | the donor. Ask the user to make one with Gemini or similar if none exists. Any resolution. The framing can differ slightly, an affine fit corrects it. |
| Python with `numpy opencv-python tifffile` | `patch.py`, `blend_focus.py`, `check.py` |
| Python with CUDA `torch` and `spandrel` | `sr.py`. The ComfyUI venv has both: `C:\Users\jqntn\Documents\ComfyUI\.venv\Scripts\python.exe` |
| SwinIR-M x4 PSNR weights | [003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth](https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth). Keep it in `Documents\ComfyUI\models\upscale_models`, not in a temp folder. |

Download the SwinIR weights once, if they are missing:

```bash
curl -L -o "C:/Users/jqntn/Documents/ComfyUI/models/upscale_models/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth" https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth
```

Every script documents its options with `--help`. Write every output next to the original under a new
suffix (`-nostick-swinir.tif`), and never overwrite the original.

## Steps

1. **Look.** Write a 1/4-size JPEG preview and read it. Find the object, the donor files and earlier attempts.
2. **Outline the object's core.** Profile a color difference that separates object from scene across
   the rows (brown on green: R−G), find where it crosses zero on each side, and fit a line per side.
   Draw the polygon on a crop and look at it. It only needs to cover the solid object. `patch.py`
   finds the blur halo past it by itself.
3. **Pick the donor.** When several AI versions exist, prefer the one whose affine fit, printed by
   `patch.py`, is close to the identity. A zoomed or shifted donor costs sharpness. Here the Gemini
   JPEG was 1:1, while an "enhanced" 2x TIFF of it was zoomed 3.6% and came out softer.
4. **Upscale the donor with SwinIR:**
   `<venv python> scripts/sr.py SwinIR.pth donor.jpg sr.tif`
5. **Keep the upscale to in-focus areas:**
   `python scripts/blend_focus.py donor.jpg sr.tif donor_final.tif --map focus.jpg`
6. **Choose grain sample rects.** Pick flat, out-of-focus areas far from the object, over a range of
   brightness, each at least 128 px and together over a megapixel.
7. **Composite:**
   `python scripts/patch.py orig.tif donor_final.tif out.tif --poly "x,y;..." --grain "y0:y1,x0:x1;..." --preview DIR`
8. **Check**, then fix by the table below:
   - `python scripts/check.py out.tif --x0 <left of patch-500> --x1 <right of patch+500>`: inside and
     outside the patch, the columns of detail, a* and b* should show no step.
   - Read 100% crops of both mask edges, the in-focus band and the bokeh, and `alpha.jpg`.
9. **Deliver variants.** The user judges by eye, so offer two or three side by side with clear suffixes,
   such as `-noupscale` and `-swinir`, and let them pick.

## What each stage fixes

| stage in `patch.py` | the failure it prevents |
|---|---|
| ECC affine alignment, fit outside the object | a donor offset or zoom against the original |
| tone offset sampled only far from the object (more than 400 px) | brown from the halo pulled back into the fill |
| halo mask: the original minus the fill, projected on the object's own color | brown lines along both edges: a defocused object's halo reaches 100–200 px past its visible edge |
| membrane (Laplace) tone match to the pixels just outside the mask | a fill slightly warmer or cooler than its direct neighbors |
| grain: noise texture and per-channel strength by brightness, measured from the sample rects, faded in with the mask | a "plastic" strip: AI fills have no sensor grain, and its absence reads as blur even in bokeh |
| `blend_focus.py`: upscale only where the donor is sharp | invented hairy or fibrous texture in out-of-focus areas |

## Fixes

| symptom in the check | fix |
|---|---|
| brown or tinted lines along an edge | lower `--halo-lo`, or widen `--poly` on that side |
| tint over the whole patch | the grain or tone samples touch the halo: move `--grain` away from the object |
| patch smoother than its surroundings | the grain rects are not flat: pick blurrier areas |
| hairs or texture in the bokeh | raise `blend_focus.py --lo` |
| in-focus patch softer than its neighbors | lower `--lo`, or check the donor's alignment |
| `findTransformECC` fails | the donor's framing differs too much: crop or resize it to the original's framing first |

## What did not work, and why

Don't spend time on these again.

- **LaMa inpainting**: a full-height band about 600 px wide came out as gray mush at every scale. LaMa needs context on all sides.
- **GAN upscalers** (Nomos8kSC, 4x-UltraSharp, RealESRGAN x2plus): sharp, but they invent speckled and hairy patterns. The user rejected them.
- **SDXL img2img refine** of the patch: at 0.3–0.6 it came out softer, not sharper. The model reads an upscaled patch as a blurry photo and keeps it blurry.
- **Non-GAN upscalers** (SwinIR PSNR, RealESRNet x4) only sharpen what is there. The user preferred SwinIR. Lanczos with an unsharp mask is a fallback that needs no model, but it halos.

## Reference run

P1040408, 4592×3448, 16-bit DxO TIFF. A blurry vertical stick, the donor a 1150×864 Gemini JPEG:

```
--poly  "2660,0;3380,0;3490,3448;2850,3448"
--grain "0:896,0:2304;2560:3456,0:2304"
```

In-focus share 0.19. Object color direction BGR (0.41, −0.68, 0.60). Grain std ×1000, about 17/8/11 (B/G/R) in the shadows down to 6/5/4 in the highlights.
