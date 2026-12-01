#!/usr/bin/env python3
"""Build a walk GIF from native-harness raw frames with TRUE colors.

The harness framebuffer stores pixels as byte-swapped RGB565
(the rasterizer writes swap565(color) for the SPI display). The
round-1 ik_walk.gif was built by a loader that skipped the un-swap,
so every color's channels were scrambled (dark-blue room -> brown /
violet bands, character -> neon speckle), and PIL's default adaptive
palette + Floyd-Steinberg dithering added more speckle on top.

This script does it correctly:
  1. un-swap each uint16, unpack RGB565 -> RGB888 by bit replication
     (the values are the MDL6 material colors, c20's real palette);
  2. upscale 2x NEAREST to 270x480;
  3. build ONE fixed palette from the frames' actual color set
     (exact if <= 256 colors, else median-cut) and quantize every
     frame against it with dithering OFF.

Usage: make_walk_gif.py <frames_dir> <out.gif> [--sheet out.png]
"""
import argparse, glob, os, sys
import numpy as np
from PIL import Image


def load_frame(path):
    a = np.fromfile(path, dtype=np.uint16).reshape(240, 135).astype(np.uint32)
    c = ((a & 0xFF) << 8) | (a >> 8)  # un-swap: back to true RGB565
    r5 = (c >> 11) & 31
    g6 = (c >> 5) & 63
    b5 = c & 31
    rr = ((r5 << 3) | (r5 >> 2)).astype(np.uint8)
    gg = ((g6 << 2) | (g6 >> 4)).astype(np.uint8)
    bb = ((b5 << 3) | (b5 >> 2)).astype(np.uint8)
    img = Image.fromarray(np.stack([rr, gg, bb], -1), 'RGB')
    return img.resize((270, 480), Image.NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frames_dir')
    ap.add_argument('out')
    ap.add_argument('--sheet', default=None)
    ap.add_argument('--duration', type=int, default=50)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.frames_dir, 'f_*.raw')))
    if not files:
        print('no frames in', args.frames_dir)
        return 1
    frames = [load_frame(p) for p in files]
    print(f'{len(frames)} frames')

    # Fixed shared palette from the actual color set.
    allpx = np.concatenate([np.asarray(f).reshape(-1, 3) for f in frames[::7]], axis=0)
    uniq = np.unique(allpx, axis=0)
    print(f'unique colors (sampled): {len(uniq)}')
    if len(uniq) <= 256:
        pal_img = Image.new('P', (1, 1))
        pal = uniq.tolist() + [[0, 0, 0]] * (256 - len(uniq))
        pal_img.putpalette([v for rgb in pal for v in rgb])
        qframes = [f.quantize(palette=pal_img, dither=Image.NONE) for f in frames]
    else:
        sample = Image.fromarray(allpx[:: max(1, len(allpx) // 200000)].reshape(-1, 1, 3)
                                 .repeat(8, axis=1), 'RGB') if False else None
        # median-cut palette from a montage of every 7th frame
        strip = Image.new('RGB', (270, 480 * len(frames[::7])))
        for i, f in enumerate(frames[::7]):
            strip.paste(f, (0, i * 480))
        pal_img = strip.quantize(colors=256, method=Image.MEDIANCUT, dither=Image.NONE)
        qframes = [f.quantize(palette=pal_img, dither=Image.NONE) for f in frames]

    qframes[0].save(args.out, save_all=True, append_images=qframes[1:],
                    duration=args.duration, loop=0)
    print('wrote', args.out, os.path.getsize(args.out), 'bytes')

    if args.sheet:
        idx = [int(i * (len(frames) - 1) / 11) for i in range(12)]
        sheet = Image.new('RGB', (270 * 4, 480 * 3), 'white')
        for k, i in enumerate(idx):
            sheet.paste(frames[i], ((k % 4) * 270, (k // 4) * 480))
        sheet.save(args.sheet)
        print('wrote sheet', args.sheet)
    return 0


if __name__ == '__main__':
    sys.exit(main())
