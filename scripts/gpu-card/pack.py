"""把 card.py 渲染出来的 PNG 压成网页用的图，并写出 atlas-shots.json（每张图在画面里的位置、标注的点、芯片平面的坐标）。

    python pack.py <渲染结果的目录> <图片放哪里> <atlas-shots.json 放哪里>

要 Pillow 11.3 以上（带 AVIF）和 numpy；三个路径各填什么见 README.md。
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SRC, OUT, TABLE = sys.argv[1:4]
A = json.load(open(os.path.join(SRC, 'anchors.json')))
SIZES = dict(z1=0.42, z2=0.19, z3=0.115, z4=0.05, z5=0.0225)
FRAMES = (20, 22)
FANS = 8
# 停住时看的图清楚一些；路过时才看见的几级和中间帧压得狠一点，几级大图再缩小一号。
STILL, FRAME = 52, 40
PASSING = ('z1', 'z4', 'z4on')
THUMBS = [('card', 'card'), ('open', 'open'), ('board', 'board'), ('chip', 'z2'), ('die', 'z3on'), ('unit', 'z5on')]


def center(size):
    """推近时画面中心在哪里，和 card.py 的 center、atlasPath.ts 的 centerAt 一样。"""
    c1, c2, b, m, c = A['chip'], A['unit'], SIZES['z2'], SIZES['z3'], SIZES['z5']
    if size >= b:
        k = (1 - size) / (1 - b)
        return c1[0] * k, c1[1] * k
    if size >= m:
        return c1
    k = (size - c) / (m - c)
    return c2[0] + (c1[0] - c2[0]) * k, c2[1] + (c1[1] - c2[1]) * k


def lanes(name, w, h):
    """亮起来的图只留 SIMD 那几块，别的地方用没亮的图。"""
    size = SIZES[name[:2]]
    at = center(size)
    p = A['plane']
    mask = Image.new('L', (w, h), 0)
    d = ImageDraw.Draw(mask)
    for u, v in A['simds']:
        ring = []
        for du, dv in ((-4.3, -2.3), (4.3, -2.3), (4.3, 2.3), (-4.3, 2.3)):
            a, b = u + du, v + dv
            k = 1 + p[6] * a + p[7] * b
            px, py = (p[0] + p[1] * a + p[2] * b) / k, (p[3] + p[4] * a + p[5] * b) / k
            ring.append((w / 2 + (px - at[0]) / size * w, h / 2 - (py - at[1]) / size * w))
        d.polygon(ring, fill=255)
    return mask


def rims(w, h):
    """转动的扇叶只留三个风扇口里面。"""
    mask = Image.new('L', (w, h), 0)
    d = ImageDraw.Draw(mask)
    for ring in A['rims']:
        d.polygon([(w / 2 + x * w, h / 2 - y * w) for x, y in ring], fill=255)
    return mask.filter(ImageFilter.GaussianBlur(1.2))


def feather(w, h):
    """推近用的几级图四边慢慢化开，叠在外面一级上看不出接缝。"""
    x, y = (np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5) / (0.09 * w) for n in (w, h))
    t = np.clip(np.minimum(x[None, :], y[:, None]), 0, 1)
    return t * t * (3 - 2 * t)


def bleed(a):
    """透明的地方填上附近的颜色，压缩以后边上才不会发黑。"""
    alpha = a[..., 3].astype(np.float32) / 255
    layers = [a[..., c].astype(np.float32) * alpha for c in range(3)] + [alpha * 255]
    out = a[..., :3].astype(np.float32)
    done = a[..., 3] > 6
    for radius in (2, 6, 18, 54):
        blur = [np.asarray(Image.fromarray(l.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) for l in layers]
        fill = ~done & (blur[3] > 2)
        for c in range(3):
            out[..., c][fill] = np.clip(blur[c][fill] / blur[3][fill] * 255, 0, 255)
        done |= fill
    out[~done] = 110
    return np.dstack([out.astype(np.uint8), a[..., 3]])


def pack(name):
    im = Image.open(os.path.join(SRC, f'{name}.png')).convert('RGBA')
    if name in PASSING:
        im = im.resize((1440, 1080), Image.LANCZOS)
    quality = 46 if name in PASSING or name[0] == 'f' else FRAME if im.width < 1440 else STILL
    w, h = im.size
    a = np.asarray(im).copy()
    mask = lanes(name, w, h) if name.endswith('on') else rims(w, h) if name[0] == 'f' else None
    if mask:
        a[..., 3] = (a[..., 3].astype(np.float32) * np.asarray(mask) / 255).astype(np.uint8)
    if name[0] == 'z':
        a[..., 3] = (a[..., 3] * feather(w, h)).astype(np.uint8)
    ys, xs = np.nonzero(a[..., 3] > 3)
    # 裁到看得见的部分，四边留两个像素；取偶数，压缩时颜色不会错半格。
    x0, y0 = max(0, xs.min() - 2) // 2 * 2, max(0, ys.min() - 2) // 2 * 2
    x1, y1 = min(w, (xs.max() + 4) // 2 * 2), min(h, (ys.max() + 4) // 2 * 2)
    path = os.path.join(OUT, f'{name}.avif')
    Image.fromarray(bleed(a)[y0:y1, x0:x1]).save(path, 'AVIF', quality=quality, speed=3)
    return name, [int(x0), int(y0), int(x1 - x0), int(y1 - y0), w], os.path.getsize(path)


def thumb(job):
    name, src = job
    path = os.path.join(OUT, f'{name}.webp')
    Image.open(os.path.join(SRC, f'{src}.png')).convert('RGBA').resize((720, 540), Image.LANCZOS).save(path, 'WEBP', quality=80, alpha_quality=80, method=6)
    return name, os.path.getsize(path)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    stills = ['card', 'open', 'board', *SIZES, 'z3on', 'z4on', 'z5on'] + [f'f{i}' for i in range(1, FANS)]
    frames = [f'{part}{i:02d}' for part, count in zip('ab', FRAMES) for i in range(1, count)]
    with ProcessPoolExecutor(6) as pool:
        done = list(pool.map(pack, stills + frames))
        small = list(pool.map(thumb, THUMBS))
    table = dict(
        sizes=SIZES, frames=FRAMES, fans=FANS,
        chip=A['chip'], unit=A['unit'], plane=A['plane'], simds=A['simds'],
        marks={k: A[k] for k in ('open', 'board', 'z2', 'z3', 'z5')},
        boxes={n: b for n, b, _ in done},
    )
    with open(TABLE, 'w') as f:
        json.dump(table, f, separators=(',', ':'))
        f.write('\n')
    size = {n: s for n, _, s in done}
    print('停住的图', sum(size[n] for n in stills) // 1024, 'K；中间帧', sum(size[n] for n in frames) // 1024, 'K；小图', sum(s for _, s in small) // 1024, 'K')
    print({n: s // 1024 for n, s in size.items()})
