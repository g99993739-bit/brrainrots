"""
Roblox-style blocky sprite library for the no_walking short.

Everything is drawn procedurally with PIL (no assets): plastic-looking bevelled parts, studs,
R6-style avatars, boxy vehicles, props and a studded baseplate town.  Sprites are drawn at 2x
and downsampled for anti-aliasing, and are cached, so per-frame cost is just a paste.
"""
import math
import random
from collections import namedtuple
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

K = 2  # supersampling factor
W, H = 1080, 1920

# classic brick-ish palette
RED = (196, 40, 28)
BLUE = (13, 105, 172)
GREEN = (40, 127, 71)
LGREEN = (75, 151, 75)
YELLOW = (245, 205, 48)
ORANGE = (218, 133, 65)
WHITE = (242, 243, 243)
BLACK = (27, 42, 53)
GREY = (163, 162, 165)
DGREY = (99, 95, 98)
BROWN = (124, 92, 70)
PURPLE = (98, 37, 209)
PINK = (255, 102, 204)
CYAN = (60, 230, 255)
GLASS = (150, 205, 235)
TAN = (215, 197, 154)
CAR_COLORS = [RED, BLUE, LGREEN, ORANGE, PURPLE, WHITE, PINK, TAN]
INK = (20, 20, 24)


def shade(c, k):
    return tuple(max(0, min(255, int(v * k))) for v in c[:3])


def mixc(a, b, k):
    return tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))


class Pen:
    """2x supersampled canvas; all coordinates are in final (1x) pixels."""

    def __init__(self, w, h):
        self.w, self.h = max(1, int(math.ceil(w))), max(1, int(math.ceil(h)))
        self.im = Image.new("RGBA", (self.w * K, self.h * K), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)

    def _s(self, seq):
        return [v * K for v in seq]

    def rect(self, box, fill, r=0.0, outline=None, width=0.0):
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            return
        r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
        self.d.rounded_rectangle(self._s(box), radius=r * K, fill=fill, outline=outline, width=int(width * K))

    def part(self, box, col, r=0.0):
        """Bevelled plastic block: dark rim, body colour, light top edge."""
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            return
        e = max(1.5, min(w, h) * 0.09)
        self.rect(box, shade(col, 0.58), r)
        self.rect((x0 + e * 0.6, y0 + e * 0.6, x1 - e * 0.6, y1 - e * 0.9), col, max(0.0, r - e * 0.4))
        if h > e * 5 and w > e * 4:
            self.rect((x0 + e * 1.4, y0 + e * 1.3, x1 - e * 1.4, y0 + e * 2.3), shade(col, 1.2), 0)

    def ellipse(self, box, fill, outline=None, width=0.0):
        self.d.ellipse(self._s(box), fill=fill, outline=outline, width=int(width * K))

    def poly(self, pts, fill, outline=None, width=0.0):
        flat = [(x * K, y * K) for x, y in pts]
        self.d.polygon(flat, fill=fill)
        if outline:
            self.d.line(flat + [flat[0]], fill=outline, width=int(max(1, width * K)), joint="curve")

    def line(self, pts, col, width):
        self.d.line([(x * K, y * K) for x, y in pts], fill=col, width=max(1, int(width * K)), joint="curve")

    def arc(self, box, a0, a1, col, width):
        self.d.arc(self._s(box), a0, a1, fill=col, width=max(1, int(width * K)))

    def blit(self, other_im, x=0, y=0):
        """Composite another 2x RGBA image at (x, y) in 1x px."""
        self.im.alpha_composite(other_im, (max(0, int(x * K)), max(0, int(y * K))))

    def done(self):
        return self.im.resize((self.w, self.h), Image.LANCZOS)


def rot_layer(pen, deg, pivot):
    return pen.im.rotate(deg, center=(pivot[0] * K, pivot[1] * K), resample=Image.BICUBIC)


# --------------------------------------------------------------------------
# Looks: what an avatar wears.  Hashable, so sprites are cached per look.
# --------------------------------------------------------------------------
Look = namedtuple("Look", "skin shirt pants hair hair_col hat hat_col pattern shirt2 shoes sleeves logo stache",
                  defaults=(YELLOW, BLUE, GREEN, "", (100, 60, 30), "", RED, "", WHITE, None, "", "", None))
CLASSIC = Look()  # the classic "noob"

SKINS = [(245, 205, 48), (255, 220, 185), (238, 190, 150), (205, 145, 105), (160, 102, 66), (112, 72, 46)]
FUN_SKINS = [(255, 160, 205), (140, 205, 255), (160, 230, 130), (190, 160, 255)]
BRIGHT = [(255, 70, 120), (60, 200, 255), (130, 230, 70), (255, 150, 30), (160, 90, 240), (240, 50, 50), (255, 220, 40),
          (30, 210, 180), (250, 250, 250), (45, 45, 55), (255, 120, 200), (80, 120, 255)]
PANTS = [(40, 70, 160), (30, 30, 40), (120, 80, 50), (190, 190, 200), (255, 90, 140), (60, 160, 90), (140, 100, 220), (240, 200, 60)]
HAIR_COLS = [(30, 25, 25), (100, 60, 30), (240, 210, 100), (210, 80, 30), (255, 110, 190), (70, 140, 255), (150, 80, 230),
             (60, 200, 120), (245, 245, 245)]
HAIRS = ["short", "spiky", "long", "bun", "afro", "mohawk", "pony", "short", "long", ""]
HATS = ["", "", "", "cap", "beanie", "headphones", "bow", "party"]
PATTERNS = ["", "stripes", "hoodie", "split", "logo", "overalls", ""]
SLEEVES = ["", "short", "long"]
SHOES = [WHITE, (30, 30, 36), (240, 60, 60), (60, 120, 255), (255, 200, 40)]
FONT_PATH = "/usr/share/fonts/opentype/inter/Inter-Black.otf"


def random_look(seed):
    """A deterministic, colourful random avatar outfit."""
    r = random.Random(seed * 7919 + 17)
    skin = r.choice(FUN_SKINS) if r.random() < 0.2 else r.choice(SKINS)
    shirt = r.choice(BRIGHT)
    hair = r.choice(HAIRS)
    hat = r.choice(HATS)
    if hat in ("cap", "beanie") and hair in ("afro", "bun", "mohawk", "spiky"):
        hair = "short"
    if hat == "bow" and not hair:
        hat = ""
    return Look(skin=skin, shirt=shirt, pants=r.choice(PANTS), hair=hair, hair_col=r.choice(HAIR_COLS), hat=hat,
                hat_col=r.choice(BRIGHT), pattern=r.choice(PATTERNS), shirt2=r.choice([c for c in BRIGHT if c != shirt]),
                shoes=r.choice(SHOES), sleeves=r.choice(SLEEVES))


# --------------------------------------------------------------------------
# Faces / avatars
# --------------------------------------------------------------------------
def draw_face(p, x0, y0, w, h, face):
    def X(f):
        return x0 + w * f

    def Y(f):
        return y0 + h * f

    ew, eh = w * 0.075, h * 0.15

    def eyes_dots(dy=0.40):
        for fx in (0.30, 0.70):
            p.ellipse((X(fx) - ew, Y(dy) - eh, X(fx) + ew, Y(dy) + eh), INK)

    def smile(dy=0.40, sz=0.5):
        p.arc((X(0.5 - sz / 2), Y(dy + 0.05), X(0.5 + sz / 2), Y(dy + 0.05 + sz * 0.75)), 15, 165, INK, h * 0.055)

    def frown(dy=0.62, sz=0.4):
        p.arc((X(0.5 - sz / 2), Y(dy), X(0.5 + sz / 2), Y(dy + sz * 0.75)), 195, 345, INK, h * 0.055)

    if face == "smile":
        eyes_dots()
        smile()
    elif face == "scared":
        for fx in (0.30, 0.70):
            r = w * 0.13
            p.ellipse((X(fx) - r, Y(0.38) - r, X(fx) + r, Y(0.38) + r), WHITE, INK, h * 0.03)
            p.ellipse((X(fx) - r * 0.35, Y(0.38) - r * 0.35, X(fx) + r * 0.35, Y(0.38) + r * 0.35), INK)
        p.ellipse((X(0.5) - w * 0.11, Y(0.68) - h * 0.12, X(0.5) + w * 0.11, Y(0.68) + h * 0.12), INK)
    elif face == "sweat":
        draw_face(p, x0, y0, w, h, "scared")
        p.poly([(X(0.94), Y(0.12)), (X(1.02), Y(0.34)), (X(0.86), Y(0.34))], (90, 190, 255), INK, h * 0.02)
    elif face == "cry":
        for fx in (0.30, 0.70):
            p.line([(X(fx) - w * 0.09, Y(0.36)), (X(fx) + w * 0.09, Y(0.42))] if fx < 0.5 else
                   [(X(fx) + w * 0.09, Y(0.36)), (X(fx) - w * 0.09, Y(0.42))], INK, h * 0.05)
            p.rect((X(fx) - w * 0.04, Y(0.46), X(fx) + w * 0.04, Y(0.78)), (110, 200, 255))
        frown(0.66, 0.36)
    elif face == "heart":
        for fx in (0.30, 0.70):
            r = w * 0.09
            cx, cy = X(fx), Y(0.38)
            p.ellipse((cx - r * 1.1, cy - r * 0.9, cx, cy + r * 0.3), RED)
            p.ellipse((cx, cy - r * 0.9, cx + r * 1.1, cy + r * 0.3), RED)
            p.poly([(cx - r * 1.05, cy - r * 0.2), (cx + r * 1.05, cy - r * 0.2), (cx, cy + r * 1.1)], RED)
        smile(0.46, 0.5)
    elif face == "shades":
        p.rect((X(0.10), Y(0.30), X(0.90), Y(0.50)), INK, h * 0.04)
        p.rect((X(0.44), Y(0.34), X(0.56), Y(0.38)), INK)
        p.arc((X(0.28), Y(0.52), X(0.78), Y(0.98)), 15, 150, INK, h * 0.055)
    elif face == "bandage":
        eyes_dots(0.45)
        frown(0.70, 0.34)
        p.rect((X(0.0), Y(0.06), X(1.0), Y(0.22)), WHITE, 0, (200, 200, 205), h * 0.01)
        p.rect((X(0.55), Y(0.02), X(0.80), Y(0.26)), (240, 215, 190), 0, (200, 170, 140), h * 0.01)
    elif face == "dead":
        for fx in (0.30, 0.70):
            r = w * 0.09
            p.line([(X(fx) - r, Y(0.34)), (X(fx) + r, Y(0.46))], INK, h * 0.05)
            p.line([(X(fx) - r, Y(0.46)), (X(fx) + r, Y(0.34))], INK, h * 0.05)
        p.line([(X(0.35), Y(0.72)), (X(0.65), Y(0.72))], INK, h * 0.05)
    elif face == "angry":
        eyes_dots(0.45)
        p.line([(X(0.16), Y(0.26)), (X(0.42), Y(0.36))], INK, h * 0.06)
        p.line([(X(0.84), Y(0.26)), (X(0.58), Y(0.36))], INK, h * 0.06)
        frown(0.66, 0.36)
    elif face == "shout":
        for fx in (0.30, 0.70):
            if fx < 0.5:
                p.line([(X(fx) - w * 0.08, Y(0.32)), (X(fx) + w * 0.08, Y(0.40)), (X(fx) - w * 0.08, Y(0.48))], INK, h * 0.05)
            else:
                p.line([(X(fx) + w * 0.08, Y(0.32)), (X(fx) - w * 0.08, Y(0.40)), (X(fx) + w * 0.08, Y(0.48))], INK, h * 0.05)
        p.ellipse((X(0.5) - w * 0.17, Y(0.60), X(0.5) + w * 0.17, Y(0.92)), INK)
    elif face == "blank":
        eyes_dots()
        p.line([(X(0.35), Y(0.72)), (X(0.65), Y(0.72))], INK, h * 0.05)
    # "" -> no face (silhouette)


def _hair_back(p, x0, y0, w, h, look):
    st, hc = look.hair, look.hair_col
    if st == "long":
        p.part((x0 - w * 0.1, y0 + h * 0.05, x0 + w * 1.1, y0 + h * 1.25), hc, r=w * 0.2)
    elif st == "afro":
        p.ellipse((x0 - w * 0.3, y0 - h * 0.34, x0 + w * 1.3, y0 + h * 0.86), hc, shade(hc, 0.6), w * 0.03)
    elif st == "bun":
        p.ellipse((x0 + w * 0.3, y0 - h * 0.4, x0 + w * 0.7, y0 - h * 0.02), hc, shade(hc, 0.6), w * 0.03)
    elif st == "pony":
        p.part((x0 + w * 0.92, y0 + h * 0.15, x0 + w * 1.22, y0 + h * 1.0), hc, r=w * 0.12)


def _hair_front(p, x0, y0, w, h, look):
    st, hc = look.hair, look.hair_col
    if st in ("short", "long", "bun", "pony", "spiky", "afro"):
        p.part((x0 - w * 0.04, y0 - h * 0.07, x0 + w * 1.04, y0 + h * 0.27), hc, r=w * 0.22)
    if st == "short":
        p.rect((x0 + w * 0.06, y0 + h * 0.18, x0 + w * 0.46, y0 + h * 0.33), hc, r=w * 0.05)
    elif st == "long":
        p.rect((x0 - w * 0.06, y0 + h * 0.1, x0 + w * 0.13, y0 + h * 0.95), hc, r=w * 0.04)
        p.rect((x0 + w * 0.87, y0 + h * 0.1, x0 + w * 1.06, y0 + h * 0.95), hc, r=w * 0.04)
    elif st == "spiky":
        for k in range(5):
            bx = x0 + w * (0.0 + 0.22 * k)
            p.poly([(bx - w * 0.04, y0 + h * 0.05), (bx + w * 0.09, y0 - h * (0.42 if k % 2 else 0.3)), (bx + w * 0.22, y0 + h * 0.05)],
                   hc, shade(hc, 0.6), w * 0.02)
    elif st == "mohawk":
        p.part((x0 + w * 0.36, y0 - h * 0.45, x0 + w * 0.64, y0 + h * 0.18), hc, r=w * 0.06)


def _hat(p, x0, y0, w, h, look):
    hat, hc = look.hat, look.hat_col
    if hat == "cap":
        p.part((x0 - w * 0.05, y0 - h * 0.2, x0 + w * 1.05, y0 + h * 0.2), hc, r=w * 0.3)
        p.part((x0 - w * 0.14, y0 + h * 0.12, x0 + w * 1.14, y0 + h * 0.25), shade(hc, 0.8), r=w * 0.05)
        p.ellipse((x0 + w * 0.44, y0 - h * 0.26, x0 + w * 0.56, y0 - h * 0.14), shade(hc, 0.8))
    elif hat == "beanie":
        p.part((x0 - w * 0.05, y0 - h * 0.22, x0 + w * 1.05, y0 + h * 0.3), hc, r=w * 0.35)
        p.part((x0 - w * 0.07, y0 + h * 0.13, x0 + w * 1.07, y0 + h * 0.31), shade(hc, 0.8), r=w * 0.06)
        p.ellipse((x0 + w * 0.38, y0 - h * 0.42, x0 + w * 0.62, y0 - h * 0.18), WHITE, shade(WHITE, 0.7), w * 0.02)
    elif hat == "headphones":
        p.arc((x0 - w * 0.12, y0 - h * 0.28, x0 + w * 1.12, y0 + h * 0.9), 180, 360, shade(hc, 0.7), w * 0.09)
        p.part((x0 - w * 0.2, y0 + h * 0.28, x0 + w * 0.06, y0 + h * 0.72), hc, r=w * 0.08)
        p.part((x0 + w * 0.94, y0 + h * 0.28, x0 + w * 1.2, y0 + h * 0.72), hc, r=w * 0.08)
    elif hat == "party":
        p.poly([(x0 + w * 0.25, y0 + h * 0.05), (x0 + w * 0.5, y0 - h * 0.8), (x0 + w * 0.75, y0 + h * 0.05)], hc, shade(hc, 0.6), w * 0.02)
        p.line([(x0 + w * 0.36, y0 - h * 0.3), (x0 + w * 0.64, y0 - h * 0.3)], YELLOW, w * 0.06)
        p.ellipse((x0 + w * 0.42, y0 - h * 0.92, x0 + w * 0.58, y0 - h * 0.76), YELLOW)
    elif hat == "bow":
        cx, cy = x0 + w * 0.82, y0 + h * 0.02
        p.poly([(cx, cy), (cx - w * 0.24, cy - h * 0.16), (cx - w * 0.24, cy + h * 0.16)], hc, shade(hc, 0.6), w * 0.02)
        p.poly([(cx, cy), (cx + w * 0.24, cy - h * 0.16), (cx + w * 0.24, cy + h * 0.16)], hc, shade(hc, 0.6), w * 0.02)
        p.ellipse((cx - w * 0.07, cy - h * 0.07, cx + w * 0.07, cy + h * 0.07), shade(hc, 0.8))
    elif hat == "police":
        navy = (30, 42, 96)
        p.part((x0 - w * 0.07, y0 - h * 0.24, x0 + w * 1.07, y0 + h * 0.18), navy, r=w * 0.1)
        p.rect((x0 - w * 0.07, y0 + h * 0.06, x0 + w * 1.07, y0 + h * 0.16), (20, 20, 26))
        p.part((x0 - w * 0.12, y0 + h * 0.14, x0 + w * 1.12, y0 + h * 0.25), (20, 20, 26), r=w * 0.04)
        p.ellipse((x0 + w * 0.4, y0 - h * 0.16, x0 + w * 0.6, y0 + h * 0.04), (255, 205, 40), shade((255, 205, 40), 0.6), w * 0.02)
    elif hat == "crown":
        gold = (255, 205, 40)
        top = y0 + h * 0.04
        p.part((x0 - w * 0.02, top - h * 0.25, x0 + w * 1.02, top + h * 0.02), gold)
        for k, dx in enumerate((0.13, 0.5, 0.87)):
            p.poly([(x0 + w * (dx - 0.15), top - h * 0.25), (x0 + w * dx, top - h * (0.8 if k == 1 else 0.62)),
                    (x0 + w * (dx + 0.15), top - h * 0.25)], gold, shade(gold, 0.6), w * 0.025)
        p.ellipse((x0 + w * 0.43, top - h * 0.2, x0 + w * 0.57, top - h * 0.06), (220, 40, 60))
    elif hat == "tophat":
        top = y0 + h * 0.06
        p.part((x0 - w * 0.15, top - h * 0.1, x0 + w * 1.15, top + h * 0.05), (30, 30, 34))
        p.part((x0 + w * 0.1, top - h * 0.8, x0 + w * 0.9, top - h * 0.07), (30, 30, 34))
        p.rect((x0 + w * 0.1, top - h * 0.25, x0 + w * 0.9, top - h * 0.13), (196, 40, 28))


def _head(p, x0, y0, w, h, face, look):
    _hair_back(p, x0, y0, w, h, look)
    p.part((x0, y0, x0 + w, y0 + h), look.skin, r=w * 0.26)
    _hair_front(p, x0, y0, w, h, look)
    if face:
        draw_face(p, x0 + w * 0.06, y0 + h * 0.06, w * 0.88, h * 0.88, face)
    if look.stache:
        p.rect((x0 + w * 0.27, y0 + h * 0.6, x0 + w * 0.73, y0 + h * 0.7), look.stache, r=h * 0.05)
    _hat(p, x0, y0, w, h, look)


HEAD_OX, HEAD_OY = 0.45, 0.85  # where the head box sits inside a head sprite (fractions of its size)


@lru_cache(maxsize=512)
def head_raw(sz, face, look=CLASSIC):
    """2x RGBA head (with hair/hat room around it), for dropping into vehicle windows."""
    p = Pen(sz * 1.9, sz * 2.1)
    _head(p, sz * HEAD_OX, sz * HEAD_OY, sz, sz * 0.96, face, look)
    return p.im


NOOB_HEADROOM = 1.1  # avatar units of empty space above the head (for hats and tall hair)


@lru_cache(maxsize=4096)
def noob(h, look=CLASSIC, face="smile", la=0, ra=0, ll=0, rl=0, lift_l=0.0, lift_r=0.0):
    """R6 avatar, front view.  la/ra/ll/rl = outward swing in degrees; lift_* = leg raise in avatar units."""
    u = h / 5.2
    Wd = 6.8 * u
    extra = NOOB_HEADROOM * u
    Hd = h + extra + 0.4 * u
    cx = Wd / 2
    y_head = extra
    y_torso = y_head + 1.2 * u
    y_legs = y_torso + 2 * u
    shirt, s2 = look.shirt, look.shirt2
    p = Pen(Wd, Hd)
    for side in (-1, 1):  # legs (+ shoes)
        ang, lift = (ll, lift_l) if side < 0 else (rl, lift_r)
        x0 = cx - u if side < 0 else cx
        layer = Pen(Wd, Hd)
        y0, y1 = y_legs - 0.1 * u - lift * u, y_legs + 2 * u - lift * u
        layer.part((x0, y0, x0 + u, y1), look.pants, r=u * 0.05)
        if look.shoes:
            layer.part((x0, y1 - 0.38 * u, x0 + u, y1), look.shoes, r=u * 0.08)
        p.im.alpha_composite(rot_layer(layer, -ang if side < 0 else ang, (x0 + u / 2, y_legs)))
    tx0, ty0, tx1, ty1 = cx - u, y_torso, cx + u, y_legs + 0.04 * u
    p.part((tx0, ty0, tx1, ty1), shirt, r=u * 0.05)
    pat = look.pattern
    if pat == "stripes":
        for k in range(3):
            y = ty0 + u * (0.32 + 0.56 * k)
            p.rect((tx0 + u * 0.06, y, tx1 - u * 0.06, y + u * 0.22), s2)
    elif pat == "split":
        p.rect((cx, ty0 + u * 0.06, tx1 - u * 0.06, ty1 - u * 0.1), s2)
    elif pat == "hoodie":
        p.rect((tx0 + u * 0.06, ty0 + u * 0.05, tx1 - u * 0.06, ty0 + u * 0.24), shade(shirt, 0.78))
        for sx in (-0.22, 0.22):
            p.line([(cx + sx * u, ty0 + u * 0.22), (cx + sx * u * 1.15, ty0 + u * 0.85)], s2, u * 0.07)
        p.part((cx - 0.62 * u, ty0 + 1.28 * u, cx + 0.62 * u, ty0 + 1.85 * u), shade(shirt, 0.82))
    elif pat == "overalls":
        for sx in (-0.75, 0.5):
            p.rect((cx + sx * u, ty0, cx + (sx + 0.25) * u, ty0 + 1.1 * u), look.pants)
        p.part((cx - 0.66 * u, ty0 + 0.9 * u, cx + 0.66 * u, ty1), look.pants)
    elif pat == "suit":
        p.poly([(cx - 0.42 * u, ty0 + 0.04 * u), (cx + 0.42 * u, ty0 + 0.04 * u), (cx, ty0 + 0.95 * u)], WHITE)
        p.poly([(cx - 0.09 * u, ty0 + 0.08 * u), (cx + 0.09 * u, ty0 + 0.08 * u), (cx + 0.14 * u, ty0 + 0.78 * u),
                (cx, ty0 + 0.95 * u), (cx - 0.14 * u, ty0 + 0.78 * u)], RED)
        for k in range(2):
            p.ellipse((cx + 0.32 * u, ty0 + (1.15 + 0.4 * k) * u, cx + 0.44 * u, ty0 + (1.27 + 0.4 * k) * u), (255, 205, 40))
    elif pat == "logo" and not look.logo:
        r = 0.42 * u
        sc_, sy = cx, ty0 + 0.95 * u
        p.poly([(sc_ + r * math.cos(math.pi / 2 + k * math.pi / 5) * (1 if k % 2 == 0 else 0.45),
                 sy - r * math.sin(math.pi / 2 + k * math.pi / 5) * (1 if k % 2 == 0 else 0.45)) for k in range(10)], s2)
    if look.logo:
        try:
            f = ImageFont.truetype(FONT_PATH, int(1.0 * u * K))
        except OSError:
            f = ImageFont.load_default()
        p.d.text((cx * K, (ty0 + 1.0 * u) * K), look.logo, font=f, fill=s2, anchor="mm")
    for side in (-1, 1):  # arms (+ sleeves)
        ang = la if side < 0 else ra
        x0 = cx - 2 * u if side < 0 else cx + u
        layer = Pen(Wd, Hd)
        layer.part((x0, y_torso, x0 + u, y_torso + 2 * u), look.skin, r=u * 0.05)
        if look.sleeves:
            sl = 1.6 if look.sleeves == "long" else 0.75
            layer.part((x0, y_torso, x0 + u, y_torso + sl * u), shirt, r=u * 0.05)
        p.im.alpha_composite(rot_layer(layer, -ang if side < 0 else ang, (x0 + u / 2, y_torso + 0.15 * u)))
    _head(p, cx - 0.62 * u, y_head, 1.24 * u, 1.2 * u, face, look)
    return p.done()


# --------------------------------------------------------------------------
# Vehicles (side view, facing right)
# --------------------------------------------------------------------------
def _wheel(p, cx, cy, r):
    p.ellipse((cx - r, cy - r, cx + r, cy + r), (28, 28, 32))
    p.ellipse((cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55), (165, 165, 172))
    p.ellipse((cx - r * 0.22, cy - r * 0.22, cx + r * 0.22, cy + r * 0.22), (90, 90, 96))


def _thruster(p, cx, y, hw):
    p.part((cx - hw, y, cx + hw, y + hw * 0.55), (70, 70, 78), r=hw * 0.2)
    p.poly([(cx - hw * 0.8, y + hw * 0.55), (cx, y + hw * 2.7), (cx + hw * 0.8, y + hw * 0.55)], CYAN)
    p.poly([(cx - hw * 0.45, y + hw * 0.55), (cx, y + hw * 1.7), (cx + hw * 0.45, y + hw * 0.55)], (230, 255, 255))


def _pilot(p, face, cx, cy, sz, look):
    if face:
        sz = max(6, int(sz))
        p.blit(head_raw(sz, face, look), cx - sz * (HEAD_OX + 0.5), cy - sz * (HEAD_OY + 0.48))


@lru_cache(maxsize=512)
def vehicle(kind, w, color=0, pilot="", siren=0, look=CLASSIC):
    w = int(w)
    col = CAR_COLORS[color % len(CAR_COLORS)]
    if kind == "police":
        look = look._replace(hat="police", hair="short" if look.hair in ("afro", "bun", "mohawk", "spiky") else look.hair)
    if kind == "plane":
        return _plane(w, col, pilot, look)
    if kind == "heli":
        return _heli(w, col, pilot, look)
    p = Pen(w, w * 0.8)
    f = lambda *v: [x * w for x in v]  # noqa: E731
    wheels = (0.25, 0.75)
    if kind == "bus":
        body = (245, 190, 30)
        p.part(f(0.0, 0.14, 1.0, 0.52), body, r=w * 0.03)
        for i in range(6):
            p.part(f(0.05 + 0.135 * i, 0.20, 0.135 + 0.135 * i, 0.34), GLASS)
        p.part(f(0.88, 0.20, 0.985, 0.36), GLASS)
        _pilot(p, pilot, w * 0.935, w * 0.29, w * 0.12, look)
        p.rect(f(0.0, 0.43, 1.0, 0.46), BLACK)
        p.part(f(0.0, 0.47, 1.0, 0.53), DGREY)
        wheels = (0.2, 0.8)
    elif kind == "ambulance":
        p.part(f(0.02, 0.14, 0.78, 0.52), WHITE, r=w * 0.02)
        p.part(f(0.78, 0.26, 0.98, 0.52), WHITE, r=w * 0.03)
        p.part(f(0.81, 0.30, 0.95, 0.40), GLASS)
        _pilot(p, pilot, w * 0.88, w * 0.35, w * 0.10, look)
        p.rect(f(0.02, 0.43, 0.98, 0.48), RED)
        p.rect(f(0.30, 0.27, 0.50, 0.31), RED)
        p.rect(f(0.38, 0.19, 0.42, 0.39), RED)
        p.part(f(0.40, 0.07, 0.50, 0.14), RED if siren else (150, 40, 40))
        p.part(f(0.0, 0.47, 1.0, 0.53), DGREY)
        wheels = (0.2, 0.78)
    elif kind == "fire":
        p.part(f(0.02, 0.24, 0.66, 0.52), RED)
        p.part(f(0.66, 0.12, 0.98, 0.52), RED, r=w * 0.02)
        p.part(f(0.76, 0.17, 0.94, 0.32), GLASS)
        _pilot(p, pilot, w * 0.85, w * 0.245, w * 0.13, look)
        p.rect(f(0.02, 0.38, 0.66, 0.43), WHITE)
        p.part(f(0.06, 0.15, 0.62, 0.21), GREY)
        for i in range(8):
            p.rect(f(0.09 + 0.065 * i, 0.15, 0.10 + 0.065 * i, 0.21), DGREY)
        p.part(f(0.0, 0.47, 1.0, 0.53), DGREY)
        wheels = (0.2, 0.55, 0.82)
    else:  # car / taxi / police
        body = {"taxi": YELLOW, "police": (36, 40, 48)}.get(kind, col)
        p.part(f(0.02, 0.30, 0.98, 0.52), body, r=w * 0.03)
        p.poly([(w * 0.20, w * 0.31), (w * 0.30, w * 0.10), (w * 0.70, w * 0.10), (w * 0.80, w * 0.31)],
               shade(body, 0.95), shade(body, 0.55), w * 0.012)
        p.poly([(w * 0.26, w * 0.295), (w * 0.335, w * 0.14), (w * 0.495, w * 0.14), (w * 0.495, w * 0.295)], GLASS)
        p.poly([(w * 0.515, w * 0.295), (w * 0.515, w * 0.14), (w * 0.665, w * 0.14), (w * 0.745, w * 0.295)], GLASS)
        _pilot(p, pilot, w * 0.60, w * 0.205, w * 0.14, look)
        p.rect(f(0.935, 0.34, 0.985, 0.41), (255, 240, 150))
        p.rect(f(0.015, 0.34, 0.065, 0.41), (230, 50, 40))
        if kind == "taxi":
            p.part(f(0.42, 0.03, 0.58, 0.10), WHITE)
            for i in range(14):
                if i % 2 == 0:
                    p.rect(f(0.10 + 0.056 * i, 0.40, 0.138 + 0.056 * i, 0.44), BLACK)
        if kind == "police":
            p.part(f(0.30, 0.32, 0.70, 0.50), WHITE)
            p.part(f(0.40, 0.03, 0.50, 0.10), (235, 50, 50) if siren else (140, 40, 40))
            p.part(f(0.50, 0.03, 0.60, 0.10), (60, 120, 255) if not siren else (40, 70, 150))
        p.part(f(0.0, 0.47, 1.0, 0.53), DGREY)
    for wx in wheels:
        _wheel(p, wx * w, 0.52 * w, 0.085 * w)
    for wx in (wheels[0], wheels[-1]):
        _thruster(p, wx * w, 0.61 * w, 0.06 * w)
    return p.done()


def _plane(w, col, pilot, look):
    p = Pen(w, w * 0.64)
    f = lambda *v: [x * w for x in v]  # noqa: E731
    p.poly([(w * 0.06, w * 0.28), (w * 0.10, w * 0.05), (w * 0.26, w * 0.05), (w * 0.30, w * 0.28)], col, shade(col, 0.55), w * 0.012)
    p.part(f(0.05, 0.28, 0.95, 0.47), WHITE, r=w * 0.09)
    p.part(f(0.80, 0.28, 0.97, 0.47), col, r=w * 0.08)
    p.poly([(w * 0.36, w * 0.42), (w * 0.62, w * 0.42), (w * 0.50, w * 0.62), (w * 0.28, w * 0.62)], col, shade(col, 0.55), w * 0.012)
    p.part(f(0.42, 0.56, 0.58, 0.63), GREY)
    for i in range(5):
        p.part(f(0.20 + 0.095 * i, 0.325, 0.265 + 0.095 * i, 0.405), GLASS)
    p.part(f(0.71, 0.31, 0.83, 0.42), GLASS)
    _pilot(p, pilot, w * 0.77, w * 0.365, w * 0.095, look)
    return p.done()


def _heli(w, col, pilot, look):
    p = Pen(w, w * 0.78)
    f = lambda *v: [x * w for x in v]  # noqa: E731
    p.part(f(0.04, 0.29, 0.40, 0.41), col)
    p.poly([(w * 0.04, w * 0.29), (w * 0.10, w * 0.12), (w * 0.18, w * 0.29)], shade(col, 0.9), shade(col, 0.55), w * 0.012)
    p.rect(f(0.02, 0.15, 0.045, 0.36), DGREY)
    p.part(f(0.34, 0.20, 0.88, 0.58), col, r=w * 0.07)
    p.part(f(0.62, 0.25, 0.84, 0.46), GLASS)
    _pilot(p, pilot, w * 0.73, w * 0.36, w * 0.14, look)
    p.rect(f(0.48, 0.10, 0.54, 0.21), DGREY)
    p.part(f(0.10, 0.065, 0.94, 0.105), (70, 70, 78))
    p.line([(w * 0.30, w * 0.70), (w * 0.94, w * 0.70)], DGREY, w * 0.028)
    p.line([(w * 0.46, w * 0.58), (w * 0.43, w * 0.70)], DGREY, w * 0.02)
    p.line([(w * 0.76, w * 0.58), (w * 0.80, w * 0.70)], DGREY, w * 0.02)
    return p.done()


# --------------------------------------------------------------------------
# Effects, props, icons
# --------------------------------------------------------------------------
@lru_cache(maxsize=64)
def flame(h):
    """Rocket flame pointing DOWN; h is its height."""
    w = int(h * 0.6)
    p = Pen(w, h)
    cx = w / 2
    p.poly([(cx - w * 0.45, 0), (cx - w * 0.3, h * 0.55), (cx - w * 0.12, h * 0.4), (cx, h), (cx + w * 0.12, h * 0.4),
            (cx + w * 0.3, h * 0.55), (cx + w * 0.45, 0)], (255, 120, 20))
    p.poly([(cx - w * 0.28, 0), (cx - w * 0.14, h * 0.45), (cx, h * 0.8), (cx + w * 0.14, h * 0.45), (cx + w * 0.28, 0)], (255, 215, 60))
    p.poly([(cx - w * 0.13, 0), (cx, h * 0.5), (cx + w * 0.13, 0)], (255, 250, 220))
    return p.done()


@lru_cache(maxsize=128)
def boom(size, seed=0):
    rng = random.Random(seed)
    p = Pen(size, size)
    c = size / 2
    n = 16
    pts, mid, core = [], [], []
    for i in range(n):
        a = 2 * math.pi * i / n
        r = c * (1.0 if i % 2 == 0 else 0.55) * rng.uniform(0.85, 1.0)
        pts.append((c + r * math.cos(a), c + r * math.sin(a)))
        mid.append((c + r * 0.72 * math.cos(a), c + r * 0.72 * math.sin(a)))
        core.append((c + r * 0.4 * math.cos(a), c + r * 0.4 * math.sin(a)))
    p.poly(pts, (230, 70, 20), (120, 30, 10), size * 0.012)
    p.poly(mid, (255, 160, 30))
    p.poly(core, (255, 240, 170))
    for _ in range(7):  # blocky debris
        a = rng.uniform(0, 6.28)
        r = c * rng.uniform(0.78, 1.0)
        s = size * rng.uniform(0.025, 0.05)
        x, y = c + r * math.cos(a) * 0.95, c + r * math.sin(a) * 0.95
        p.rect((x - s, y - s, x + s, y + s), (80, 70, 70))
    return p.done()


@lru_cache(maxsize=64)
def puff(size):
    p = Pen(size, size)
    c = size / 2
    for dx, dy, r in ((-0.22, 0.06, 0.28), (0.2, 0.08, 0.26), (0.0, -0.16, 0.3), (0.02, 0.14, 0.26)):
        p.ellipse((c + (dx - r) * size, c + (dy - r) * size, c + (dx + r) * size, c + (dy + r) * size), (232, 232, 238), (190, 190, 202), size * 0.015)
    return p.done()


@lru_cache(maxsize=32)
def moon(size):
    p = Pen(size, size)
    p.ellipse((0, 0, size, size), (238, 236, 224), (170, 168, 156), size * 0.02)
    for fx, fy, fr in ((0.3, 0.3, 0.12), (0.65, 0.4, 0.17), (0.4, 0.72, 0.1), (0.75, 0.75, 0.07), (0.18, 0.58, 0.06)):
        p.ellipse((size * (fx - fr), size * (fy - fr), size * (fx + fr), size * (fy + fr)), (208, 206, 192), (190, 188, 174), size * 0.008)
    return p.done()


@lru_cache(maxsize=16)
def satellite(size):
    p = Pen(size, size * 0.6)
    f = lambda *v: [x * size for x in v]  # noqa: E731
    p.part(f(0.38, 0.12, 0.62, 0.48), GREY)
    p.part(f(0.0, 0.18, 0.34, 0.42), BLUE)
    p.part(f(0.66, 0.18, 1.0, 0.42), BLUE)
    p.ellipse(f(0.44, 0.0, 0.56, 0.12), YELLOW, shade(YELLOW, 0.5), size * 0.01)
    return p.done()


@lru_cache(maxsize=32)
def siren_light(size, on, color="red"):
    p = Pen(size, size)
    col = (235, 50, 50) if color == "red" else (60, 120, 255)
    p.part((size * 0.15, size * 0.6, size * 0.85, size * 0.95), DGREY)
    p.part((size * 0.25, size * 0.15, size * 0.75, size * 0.65), col if on else shade(col, 0.5), r=size * 0.2)
    if on:
        p.rect((size * 0.38, size * 0.25, size * 0.5, size * 0.45), (255, 235, 235), r=size * 0.05)
    return p.done()


@lru_cache(maxsize=64)
def cloud(w):
    h = int(w * 0.42)
    p = Pen(w, h)
    p.rect((0, h * 0.45, w, h), (246, 250, 255), r=h * 0.25)
    p.rect((w * 0.12, h * 0.15, w * 0.52, h * 0.7), (246, 250, 255), r=h * 0.2)
    p.rect((w * 0.38, 0, w * 0.82, h * 0.7), (246, 250, 255), r=h * 0.22)
    p.rect((0, h * 0.8, w, h), (214, 228, 244), r=h * 0.2)
    return p.done()


@lru_cache(maxsize=32)
def mailbox(size):
    p = Pen(size * 0.7, size)
    w = size * 0.7
    p.part((w * 0.42, size * 0.55, w * 0.58, size), BROWN)
    p.part((w * 0.05, size * 0.2, w * 0.95, size * 0.62), BLUE, r=w * 0.1)
    p.rect((w * 0.16, size * 0.34, w * 0.6, size * 0.42), shade(BLUE, 0.5), r=w * 0.04)
    p.part((w * 0.8, size * 0.04, w * 0.9, size * 0.3), RED)
    p.part((w * 0.7, size * 0.04, w * 0.9, size * 0.12), RED)
    return p.done()


@lru_cache(maxsize=32)
def envelope(w):
    h = int(w * 0.68)
    p = Pen(w, h)
    p.part((0, 0, w, h), (250, 250, 252), r=w * 0.04)
    p.line([(w * 0.04, h * 0.08), (w * 0.5, h * 0.58), (w * 0.96, h * 0.08)], (150, 160, 180), w * 0.04)
    return p.done()


@lru_cache(maxsize=64)
def eyes(w, dx=0):
    h = int(w * 0.5)
    p = Pen(w, h)
    for cx in (w * 0.27, w * 0.73):
        p.ellipse((cx - w * 0.22, 0, cx + w * 0.22, h), (255, 255, 255), INK, w * 0.035)
        p.ellipse((cx + dx * w * 0.1 - w * 0.09, h * 0.5 - w * 0.09, cx + dx * w * 0.1 + w * 0.09, h * 0.5 + w * 0.09), INK)
    return p.done()


@lru_cache(maxsize=32)
def heart(size, col=(255, 70, 110)):
    p = Pen(size, size)
    r = size * 0.27
    p.ellipse((size * 0.06, size * 0.1, size * 0.06 + 2 * r, size * 0.1 + 2 * r), col)
    p.ellipse((size * 0.94 - 2 * r, size * 0.1, size * 0.94, size * 0.1 + 2 * r), col)
    p.poly([(size * 0.07, size * 0.45), (size * 0.93, size * 0.45), (size * 0.5, size * 0.95)], col)
    p.ellipse((size * 0.2, size * 0.2, size * 0.32, size * 0.3), (255, 220, 230))
    return p.done()


@lru_cache(maxsize=16)
def footprints(size):
    p = Pen(size, size * 0.8)
    for ox, oy in ((0.0, 0.0), (0.42, -0.0)):
        x, y = size * (0.1 + ox), size * (0.1 + oy)
        p.ellipse((x, y + size * 0.22, x + size * 0.28, y + size * 0.7), (70, 70, 80))
        for i in range(4):
            p.ellipse((x + size * (0.02 + 0.065 * i), y + size * (0.12 - 0.02 * (i in (1, 2))), x + size * (0.07 + 0.065 * i), y + size * (0.2 - 0.02 * (i in (1, 2)))), (70, 70, 80))
    return p.done()


@lru_cache(maxsize=16)
def cobweb(size):
    p = Pen(size, size)
    col = (236, 236, 242)
    for k in range(6):
        a = (math.pi / 2) * k / 5
        p.line([(0, 0), (size * math.cos(a), size * math.sin(a))], col, size * 0.012)
    for r in (0.35, 0.62, 0.95):
        pts = [(size * r * math.cos((math.pi / 2) * k / 5), size * r * math.sin((math.pi / 2) * k / 5) * 1.0) for k in range(6)]
        p.line(pts, col, size * 0.01)
    return p.done()


@lru_cache(maxsize=16)
def tumbleweed(size):
    p = Pen(size, size)
    p.ellipse((0, 0, size, size), (150, 112, 62), (96, 70, 38), size * 0.03)
    for i in range(7):
        a = i * 0.9
        p.line([(size * 0.5, size * 0.5), (size * (0.5 + 0.42 * math.cos(a)), size * (0.5 + 0.42 * math.sin(a)))], (96, 70, 38), size * 0.03)
    return p.done()


@lru_cache(maxsize=16)
def weeds(size):
    p = Pen(size, size)
    for i, (dx, hh) in enumerate(((0.15, 0.6), (0.4, 0.95), (0.65, 0.7), (0.85, 0.5))):
        p.part((size * (dx - 0.07), size * (1 - hh), size * (dx + 0.07), size), (95, 165, 60))
    return p.done()


@lru_cache(maxsize=64)
def prop(kind, size):
    p = Pen(size, size)
    s = size
    if kind == "crate":
        p.part((0, 0, s, s), (176, 124, 66))
        p.rect((s * 0.1, s * 0.1, s * 0.9, s * 0.9), (176, 124, 66), 0, shade((176, 124, 66), 0.55), s * 0.05)
        p.line([(s * 0.1, s * 0.1), (s * 0.9, s * 0.9)], shade((176, 124, 66), 0.55), s * 0.05)
        p.line([(s * 0.9, s * 0.1), (s * 0.1, s * 0.9)], shade((176, 124, 66), 0.55), s * 0.05)
    elif kind == "ball":
        p.ellipse((0, 0, s, s), (225, 105, 35), (110, 45, 10), s * 0.03)
        p.line([(s * 0.5, 0), (s * 0.5, s)], (60, 25, 5), s * 0.04)
        p.line([(0, s * 0.5), (s, s * 0.5)], (60, 25, 5), s * 0.04)
        p.arc((-s * 0.45, 0, s * 0.45, s), -80, 80, (60, 25, 5), s * 0.04)
        p.arc((s * 0.55, 0, s * 1.45, s), 100, 260, (60, 25, 5), s * 0.04)
    elif kind == "cone":
        p.part((0, s * 0.85, s, s), (60, 60, 66))
        p.poly([(s * 0.15, s * 0.87), (s * 0.5, 0), (s * 0.85, s * 0.87)], (255, 120, 10), (150, 60, 0), s * 0.025)
        p.poly([(s * 0.3, s * 0.5), (s * 0.5, s * 0.12), (s * 0.7, s * 0.5)], WHITE)
        p.rect((s * 0.28, s * 0.42, s * 0.72, s * 0.58), WHITE)
        p.poly([(s * 0.5, s * 0.14), (s * 0.5, s * 0.14), (s * 0.5, s * 0.14)], WHITE)
    elif kind == "barrel":
        p.part((s * 0.12, 0, s * 0.88, s), BLUE, r=s * 0.1)
        p.rect((s * 0.12, s * 0.2, s * 0.88, s * 0.28), shade(BLUE, 0.6))
        p.rect((s * 0.12, s * 0.72, s * 0.88, s * 0.8), shade(BLUE, 0.6))
    return p.done()


@lru_cache(maxsize=32)
def icon(kind, size):
    p = Pen(size, size)
    s = size
    if kind == "school":
        p.part((s * 0.05, s * 0.35, s * 0.95, s * 0.97), TAN)
        p.poly([(s * 0.0, s * 0.37), (s * 0.5, s * 0.05), (s * 1.0, s * 0.37)], RED, shade(RED, 0.5), s * 0.02)
        p.part((s * 0.42, s * 0.62, s * 0.58, s * 0.97), BROWN)
        for wx in (0.12, 0.68):
            p.part((s * wx, s * 0.5, s * (wx + 0.2), s * 0.68), GLASS)
    elif kind == "toilet":
        p.part((s * 0.15, 0, s * 0.6, s * 0.42), WHITE, r=s * 0.04)
        p.part((s * 0.1, s * 0.4, s * 0.9, s * 0.74), WHITE, r=s * 0.14)
        p.part((s * 0.32, s * 0.72, s * 0.68, s), GREY)
        p.rect((s * 0.65, s * 0.08, s * 0.7, s * 0.22), GREY)
    elif kind == "briefcase":
        p.rect((s * 0.34, s * 0.08, s * 0.66, s * 0.34), None, 0, shade(BROWN, 0.5), s * 0.05)
        p.part((s * 0.04, s * 0.26, s * 0.96, s * 0.94), BROWN, r=s * 0.06)
        p.part((s * 0.44, s * 0.5, s * 0.56, s * 0.64), YELLOW)
    return p.done()


# --------------------------------------------------------------------------
# Scenery: sky + town baseplate
# --------------------------------------------------------------------------
SPACE_TOP, SPACE_BOT = (6, 8, 26), (22, 26, 70)


@lru_cache(maxsize=64)
def _sky_arr(top, bot):
    y = np.linspace(0, 1, H)[:, None, None]
    g = np.array(top)[None, None, :] * (1 - y) + np.array(bot)[None, None, :] * y
    return np.broadcast_to(g, (H, W, 3)).astype(np.uint8)


def sky(top, bot, space=0.0):
    """Gradient sky as a PIL image; space in [0,1] fades to a starfield-black."""
    space = max(0.0, min(1.0, space))
    t = tuple(int(v) for v in mixc(top, SPACE_TOP, space))
    b = tuple(int(v) for v in mixc(bot, SPACE_BOT, space))
    return Image.fromarray(_sky_arr(t, b))


_rng = random.Random(7)
STARS = [(_rng.random() * W, _rng.random() * H, 20 + _rng.random() * 90, 2 + _rng.random() * 4) for _ in range(90)]
CLOUDS = [(_rng.random() * (W + 600), 120 + _rng.random() * 640, 200 + _rng.random() * 240, 12 + _rng.random() * 26) for _ in range(9)]


def sky_frame(t, top, bot, space=0.0, star_dir=-1, star_speed=1.0):
    img = sky(top, bot, space)
    d = ImageDraw.Draw(img)
    if space > 0.15:
        for x, y, sp, r in STARS:
            yy = (y + star_dir * sp * star_speed * t) % H
            a = max(0.0, min(1.0, (space - 0.15) / 0.5))
            col = mixc(bot, (255, 255, 255), 0.35 + 0.65 * a)
            d.rectangle([x - r, yy - r, x + r, yy + r], fill=col)
    if space < 0.7:
        for x0, y0, w, sp in CLOUDS:
            x = (x0 + sp * t) % (W + 600) - 300
            c = cloud(int(w))
            if space > 0.25:  # fade clouds out as the sky goes dark
                continue
            img.paste(c, (int(x - c.width / 2), int(y0 - c.height / 2)), c)
    return img


def _tint(c, dusty):
    return mixc(c, (176, 150, 104), 0.33) if dusty else c


@lru_cache(maxsize=8)
def town_layer(ground, dusty=False):
    """RGBA full-frame layer: buildings, trees, sidewalk, road and the studded baseplate.
    `ground` is the y-coordinate avatars' feet touch."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = random.Random(31)
    top_walk = ground - 60
    T = lambda c: _tint(c, dusty)  # noqa: E731

    def block(box, col, e=6):
        x0, y0, x1, y1 = box
        d.rectangle([x0, y0, x1, y1], fill=shade(col, 0.6))
        d.rectangle([x0 + 3, y0 + 3, x1 - 3, y1 - 3], fill=col)
        d.rectangle([x0 + 3, y0 + 3, x1 - 3, y0 + 3 + e], fill=shade(col, 1.18))

    def building(x, w, hgt, col, glass, studs=True, door=False):
        y0 = top_walk - hgt
        block((x, y0, x + w, top_walk), col)
        d.rectangle([x - 6, y0 - 14, x + w + 6, y0 + 4], fill=shade(col, 0.72))
        if studs:
            for sx in range(int(x) + 14, int(x + w) - 14, 38):
                d.rounded_rectangle([sx, y0 - 24, sx + 22, y0 - 12], radius=4, fill=shade(col, 0.85))
        if rng.random() < 0.5:
            bx = x + rng.randint(10, max(11, int(w) - 70))
            block((bx, y0 - 52, bx + 56, y0 - 12), shade(col, 0.8))
        wy = y0 + 30
        while wy + 62 < top_walk - (80 if door else 20):
            wx = x + 20
            while wx + 40 < x + w - 14:
                d.rectangle([wx - 3, wy - 3, wx + 43, wy + 53], fill=shade(col, 0.5))
                d.rectangle([wx, wy, wx + 40, wy + 50], fill=glass)
                d.polygon([(wx + 5, wy + 45), (wx + 22, wy + 4), (wx + 32, wy + 4), (wx + 15, wy + 45)], fill=mixc(glass, (255, 255, 255), 0.45))
                wx += 64
            wy += 84
        if door:
            d.rectangle([x + w / 2 - 30, top_walk - 72, x + w / 2 + 30, top_walk], fill=shade(BROWN, 0.6))
            d.rectangle([x + w / 2 - 26, top_walk - 68, x + w / 2 + 26, top_walk], fill=BROWN)

    glass = T(GLASS)
    back_cols = [TAN, GREY, (110, 153, 202), (200, 160, 120), (230, 205, 160), (160, 185, 150)]
    x = -30
    while x < W:
        bw = rng.randint(120, 210)
        building(x, bw, rng.randint(380, 760), mixc(T(rng.choice(back_cols)), (190, 215, 245), 0.25), mixc(glass, (200, 225, 250), 0.3), studs=False)
        x += bw + rng.randint(-8, 10)
    front_cols = [(170, 62, 52), (240, 200, 80), (90, 150, 210), (232, 232, 238), (120, 170, 110), (205, 125, 72), (150, 100, 190)]
    x = -40
    while x < W:
        bw = rng.randint(150, 240)
        building(x, bw, rng.randint(230, 430), T(rng.choice(front_cols)), glass, door=True)
        x += bw + rng.randint(4, 40)
    # trees + lamp posts on the sidewalk edge
    for tx in range(90, W, 300):
        tx += rng.randint(-30, 30)
        d.rectangle([tx - 12, top_walk - 110, tx + 12, top_walk], fill=shade(BROWN, 0.6))
        d.rectangle([tx - 8, top_walk - 110, tx + 8, top_walk], fill=BROWN)
        block((tx - 70, top_walk - 190, tx + 70, top_walk - 100), T(LGREEN), 8)
        block((tx - 48, top_walk - 262, tx + 48, top_walk - 180), T((92, 168, 92)), 8)
    for lx in range(190, W, 460):
        d.rectangle([lx - 7, top_walk - 260, lx + 7, top_walk], fill=DGREY)
        block((lx - 30, top_walk - 290, lx + 30, top_walk - 252), T(YELLOW), 4)
    # sidewalk
    sw = (190, 190, 196)
    d.rectangle([0, top_walk, W, ground + 70], fill=T(sw))
    d.rectangle([0, top_walk, W, top_walk + 8], fill=T((228, 228, 234)))
    for sx in range(-20, W + 120, 110):
        d.line([sx, top_walk + 8, sx - 12, ground + 70], fill=T((160, 160, 168)), width=4)
    d.line([0, ground + 5, W, ground + 5], fill=T((160, 160, 168)), width=4)
    d.rectangle([0, ground + 70, W, ground + 90], fill=T((140, 140, 150)))
    # road
    ry0, ry1 = ground + 90, ground + 330
    d.rectangle([0, ry0, W, ry1], fill=T((66, 68, 74)))
    for sx in range(0, W, 170):
        d.rectangle([sx, (ry0 + ry1) // 2 - 7, sx + 90, (ry0 + ry1) // 2 + 7], fill=T(YELLOW))
    d.rectangle([0, ry1, W, ry1 + 18], fill=T((140, 140, 150)))
    # grass baseplate with studs
    gy = ry1 + 18
    d.rectangle([0, gy, W, H], fill=T(LGREEN))
    row = 0
    for sy in range(gy + 34, H, 58):
        for sx in range((row % 2) * 29, W + 30, 58):
            d.ellipse([sx - 15, sy - 4, sx + 15, sy + 12], fill=T((52, 118, 56)))
            d.ellipse([sx - 15, sy - 9, sx + 15, sy + 7], fill=T((96, 172, 98)))
        row += 1
    if dusty:  # cracks + a few weeds
        for _ in range(16):
            x0 = rng.randint(0, W)
            pts = [(x0, top_walk + 12)]
            for _ in range(4):
                pts.append((pts[-1][0] + rng.randint(-26, 26), pts[-1][1] + rng.randint(14, 34)))
            d.line(pts, fill=(96, 88, 74), width=4)
    return im
