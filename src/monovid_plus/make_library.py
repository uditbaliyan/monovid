"""Generate the offline fallback library: library/<category>/NN.jpg (2 variants per category).

These are simple flat illustrations so the ladder works with zero downloads. For better results replace or
add CC0 photos in the same folders (any *.jpg / *.png, landscape, >= 1280 px wide); names do not matter.

    python -m monovid_plus.make_library library
"""
import colorsys, math, random, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

W, H = 1920, 1080


def col(h, s, v):
    return tuple(int(255 * x) for x in colorsys.hsv_to_rgb(h % 1.0, s, v))


def grad(c1, c2):
    im = Image.new("RGB", (W, H)); d = ImageDraw.Draw(im)
    for y in range(H):
        t = y / H; d.line([(0, y), (W, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(c1, c2)))
    return im


def pal(h):  # background pair, accent, light, dark
    return col(h, .35, 1.0), col(h + .08, .6, .85), col(h + .5, .75, .95), col(h, .1, 1.0), col(h, .7, .35)


def people(r, h):
    a, b, ac, lt, dk = pal(h); im = grad(a, b); d = ImageDraw.Draw(im)
    for i, x in enumerate((520, 960, 1400)):
        c = col(h + .2 * i + .3, .6, .85); top = 380 + 40 * (i % 2)
        d.rounded_rectangle([x - 120, top + 190, x + 120, 1040], 100, fill=c)
        d.ellipse([x - 95, top, x + 95, top + 190], fill=col(.08 + .03 * i, .35, 1 - .15 * i))
        d.ellipse([x - 45, top + 70, x - 25, top + 95], fill=dk); d.ellipse([x + 25, top + 70, x + 45, top + 95], fill=dk)
        d.arc([x - 45, top + 95, x + 45, top + 155], 20, 160, fill=dk, width=6)
    return im


def celebration(r, h):
    a, b, ac, lt, dk = pal(h); im = grad(a, b); d = ImageDraw.Draw(im)
    for i in range(14):
        x = r.randint(100, W - 100); y = r.randint(120, 640); c = col(h + r.random(), .65, .95)
        d.line([(x, y + 140), (x + r.randint(-40, 40), y + 480)], fill=lt, width=4)
        d.ellipse([x - 75, y, x + 75, y + 160], fill=c); d.ellipse([x - 40, y + 28, x - 16, y + 64], fill=lt)
    for i in range(220):
        x, y = r.randint(0, W), r.randint(0, H); d.rectangle([x, y, x + 14, y + 8], fill=col(r.random(), .7, 1))
    return im


def work(r, h):
    a, b, ac, lt, dk = pal(h); im = grad(a, b); d = ImageDraw.Draw(im)
    d.rectangle([180, 140, 780, 580], fill=col(h + .55, .25, 1)); d.line([(480, 140), (480, 580)], fill=lt, width=10)
    d.rectangle([0, 780, W, H], fill=col(.07, .5, .55))
    d.rectangle([920, 330, 1520, 690], fill=dk); d.rectangle([945, 355, 1495, 665], fill=col(h + .55, .5, .95))
    d.rectangle([1170, 690, 1250, 770], fill=dk); d.rectangle([1100, 760, 1320, 785], fill=dk)
    for k in range(4): d.rectangle([980, 400 + k * 55, 980 + 330 - k * 45, 430 + k * 55], fill=lt)
    d.rounded_rectangle([1590, 650, 1710, 770], 18, fill=col(.05, .7, .75))
    for dx in (-50, 0, 50): d.ellipse([1600 + dx * .6, 530 + abs(dx) * .5, 1700 + dx * .6, 650 + abs(dx) * .5], fill=col(.35, .6, .6))
    return im


def tech(r, h):
    a, b, ac, lt, dk = pal(h); im = grad(col(h, .6, .25), col(h + .1, .7, .12)); d = ImageDraw.Draw(im)
    for i in range(36):
        x, y = r.randint(0, W // 60) * 60, r.randint(0, H // 60) * 60
        d.line([(x, y), (x + 180, y)], fill=col(h + .5, .6, .9), width=4); d.line([(x + 180, y), (x + 180, y + 120)], fill=col(h + .5, .6, .9), width=4)
        d.ellipse([x + 170, y + 110, x + 190, y + 130], fill=lt)
    d.rounded_rectangle([560, 260, 1360, 760], 30, fill=col(h, .3, .95)); d.rounded_rectangle([590, 290, 1330, 720], 12, fill=col(h + .5, .7, .9))
    d.polygon([(900, 400), (900, 610), (1080, 505)], fill=lt)
    d.rectangle([460, 760, 1460, 800], fill=col(h, .2, .85))
    return im


def city(r, h):
    a, b, ac, lt, dk = pal(h); im = grad(a, b); d = ImageDraw.Draw(im)
    d.ellipse([1380, 110, 1580, 310], fill=lt)
    x = 0
    while x < W:
        bw = r.randint(130, 260); bh = r.randint(260, 700); c = col(h + .55 + r.random() * .1, .45, .55 + r.random() * .2)
        d.rectangle([x, H - bh - 120, x + bw, H - 120], fill=c)
        for wy in range(H - bh - 90, H - 150, 70):
            for wx in range(x + 20, x + bw - 30, 50): d.rectangle([wx, wy, wx + 24, wy + 36], fill=col(.13, .5, 1) if r.random() > .35 else dk)
        x += bw + 12
    d.rectangle([0, H - 120, W, H], fill=col(h, .2, .35))
    return im


def nature(r, h):
    a, b, ac, lt, dk = pal(h + .35); im = grad(a, b); d = ImageDraw.Draw(im)
    d.ellipse([1400, 120, 1620, 340], fill=col(.13, .4, 1))
    d.polygon([(0, 760), (420, 330), (860, 760)], fill=col(.55, .3, .75)); d.polygon([(500, 760), (1000, 260), (1560, 760)], fill=col(.58, .35, .65))
    d.ellipse([-300, 700, 1100, 1500], fill=col(.33, .55, .65)); d.ellipse([700, 760, 2300, 1600], fill=col(.3, .6, .55))
    for x in (260, 1500, 1720, 1250):
        d.rectangle([x - 14, 740, x + 14, 880], fill=col(.07, .6, .4)); d.polygon([(x - 90, 760), (x, 520), (x + 90, 760)], fill=col(.35, .7, .45))
    return im


def cold(r, h):
    im = grad((120, 190, 240), (20, 90, 170)); d = ImageDraw.Draw(im)
    d.ellipse([1300, 120, 1500, 320], fill=(255, 244, 200))
    d.polygon([(500, 640), (760, 380), (900, 470), (1120, 250), (1380, 640)], fill=(235, 248, 255))
    d.polygon([(1120, 250), (1380, 640), (1180, 640), (1050, 420)], fill=(190, 225, 245))
    d.rectangle([0, 640, W, H], fill=(18, 80, 150)); d.polygon([(560, 640), (1320, 640), (1180, 900), (700, 880)], fill=(120, 190, 230))
    for i in range(70):
        x, y = r.randint(0, W), r.randint(0, 600); d.ellipse([x, y, x + 8, y + 8], fill=(255, 255, 255))
    return im


def food(r, h):
    a, b, ac, lt, dk = pal(h); im = grad(a, b); d = ImageDraw.Draw(im)
    d.rectangle([0, 760, W, H], fill=col(.08, .5, .6)); d.ellipse([560, 420, 1360, 900], fill=lt); d.ellipse([640, 470, 1280, 840], fill=col(h + .1, .2, .95))
    for i in range(9):
        x, y = 760 + r.randint(0, 400), 560 + r.randint(0, 200); d.ellipse([x, y, x + 90, y + 90], fill=col(r.random() * .3, .75, .95))
    d.ellipse([1420, 540, 1620, 740], fill=col(.02, .8, .9)); d.line([(1520, 540), (1540, 480)], fill=col(.3, .7, .5), width=10)
    return im


def travel(r, h):
    a, b, ac, lt, dk = pal(h + .5); im = grad(a, b); d = ImageDraw.Draw(im)
    d.ellipse([200, 140, 400, 340], fill=col(.13, .4, 1)); d.polygon([(0, 700), (500, 380), (1000, 700)], fill=col(.55, .3, .7))
    d.polygon([(1920, 1080), (1920, 700), (1040, 1080)], fill=col(.33, .5, .6)); d.polygon([(700, 1080), (1000, 640), (1300, 1080)], fill=col(.07, .3, .5))
    d.polygon([(1180, 220), (1500, 280), (1180, 340), (1230, 280)], fill=lt)
    d.ellipse([1560, 520, 1680, 640], fill=col(0, .8, .9)); d.polygon([(1560, 590), (1680, 590), (1620, 720)], fill=col(0, .8, .9))
    return im


def home(r, h):
    a, b, ac, lt, dk = pal(h + .3); im = grad(a, b); d = ImageDraw.Draw(im)
    d.rectangle([0, 800, W, H], fill=col(.3, .5, .6)); d.rectangle([620, 440, 1300, 840], fill=col(.08, .35, 1))
    d.polygon([(560, 450), (960, 190), (1360, 450)], fill=col(.02, .7, .7)); d.rectangle([900, 600, 1020, 840], fill=col(.07, .6, .5))
    d.rectangle([700, 540, 830, 660], fill=col(.55, .35, 1)); d.rectangle([1090, 540, 1220, 660], fill=col(.55, .35, 1))
    d.rectangle([1500, 600, 1530, 860], fill=col(.07, .6, .4)); d.ellipse([1420, 440, 1610, 660], fill=col(.35, .7, .5))
    return im


def school(r, h):
    a, b, ac, lt, dk = pal(h); im = grad(a, b); d = ImageDraw.Draw(im)
    d.rectangle([260, 160, 1660, 700], fill=col(.4, .55, .3)); d.rectangle([260, 160, 1660, 700], outline=col(.08, .6, .6), width=24)
    d.line([(380, 300), (900, 300)], fill=lt, width=10); d.line([(380, 400), (1200, 400)], fill=lt, width=10); d.line([(380, 500), (760, 500)], fill=lt, width=10)
    for i, c in enumerate((col(0, .7, .9), col(.6, .7, .9), col(.13, .8, .95))):
        d.rectangle([420 + i * 40, 820 - i * 60, 940 + i * 20, 880 - i * 60], fill=c)
    d.ellipse([1450, 760, 1560, 870], fill=col(0, .8, .9)); d.rectangle([1500, 700, 1510, 770], fill=col(.3, .6, .5))
    return im


def sport(r, h):
    a, b, ac, lt, dk = pal(h + .3); im = grad(a, b); d = ImageDraw.Draw(im)
    d.rectangle([0, 700, W, H], fill=col(.33, .6, .6))
    for x in range(0, W, 240): d.polygon([(x, 700), (x + 120, 700), (x + 60, H), (x - 60, H)], fill=col(.33, .55, .55))
    d.ellipse([820, 340, 1100, 620], fill=lt); d.arc([820, 340, 1100, 620], 20, 200, fill=dk, width=10); d.line([(960, 340), (960, 620)], fill=dk, width=8)
    d.polygon([(960, 440), (1030, 490), (1000, 570), (920, 570), (890, 490)], fill=dk)
    return im


def money(r, h):
    a, b, ac, lt, dk = pal(h + .1); im = grad(a, b); d = ImageDraw.Draw(im)
    for i, v in enumerate((260, 380, 330, 520, 640, 780)):
        d.rectangle([420 + i * 170, 900 - v, 540 + i * 170, 900], fill=col(.3 - .03 * i, .6, .75))
    d.line([(450, 760), (700, 640), (900, 690), (1150, 480), (1500, 300)], fill=dk, width=12)
    for i in range(4):
        d.ellipse([1560 + i * 6, 740 - i * 54, 1760 + i * 6, 800 - i * 54], fill=col(.13, .8, 1)); d.ellipse([1560 + i * 6, 720 - i * 54, 1760 + i * 6, 780 - i * 54], fill=col(.14, .6, 1))
    return im


def health(r, h):
    a, b, ac, lt, dk = pal(h + .4); im = grad(a, b); d = ImageDraw.Draw(im)
    d.pieslice([650, 300, 960, 640], 180, 360, fill=col(0, .75, .95)); d.pieslice([960, 300, 1270, 640], 180, 360, fill=col(0, .75, .95))
    d.polygon([(660, 520), (1260, 520), (960, 860)], fill=col(0, .75, .95))
    d.rectangle([1430, 330, 1510, 560], fill=lt); d.rectangle([1355, 405, 1585, 485], fill=lt)
    d.line([(160, 880), (500, 880), (580, 780), (680, 960), (780, 880), (1000, 880)], fill=lt, width=10)
    return im


def abstract(r, h):
    a, b, ac, lt, dk = pal(h); im = grad(a, b); d = ImageDraw.Draw(im)
    for i in range(10):
        x, y, s = r.randint(0, W), r.randint(0, H), r.randint(140, 420); m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).ellipse([x - s, y - s, x + s, y + s], fill=r.randint(50, 120)); im = Image.composite(Image.new("RGB", (W, H), col(h + r.random() * .5, .55, .95)), im, m)
    return im.filter(ImageFilter.GaussianBlur(3))


CATS = dict(people=people, celebration=celebration, work=work, tech=tech, city=city, nature=nature, cold=cold,
            food=food, travel=travel, home=home, school=school, sport=sport, money=money, health=health, abstract=abstract)


def main(out="library"):
    out = Path(out)
    for n, (name, fn) in enumerate(CATS.items()):
        (out / name).mkdir(parents=True, exist_ok=True)
        for v in range(2):
            fn(random.Random(n * 10 + v), (n * 0.071 + v * 0.45) % 1.0).save(out / name / f"{v + 1:02d}.jpg", quality=88)
    print(f"[library] {len(CATS)} categories x 2 -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
