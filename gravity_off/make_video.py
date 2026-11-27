#!/usr/bin/env python3
"""
"What if gravity turned OFF for 5 seconds?" -- TikTok-style explainer video generator.

Everything (voice, beat, sfx, animation, captions) is generated procedurally:
  * narration : ffmpeg's built-in flite TTS (robotic "TikTok narrator" voice)
  * audio     : numpy-synthesised beat + sound effects, ducked under the voice
  * visuals   : PIL frames (emoji sprites, big stroked captions, shake/zoom/glitch)

Usage:
  python3 make_video.py                 # full render -> gravity_off_5s.mp4
  python3 make_video.py --stills 1.0,5.5   # dump preview PNGs at those times
"""
import math, os, random, subprocess, sys, wave
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("GRAVITY_WORK", os.path.join(HERE, "_work"))
OUT = os.path.join(HERE, "gravity_off_5s.mp4")
os.makedirs(WORK, exist_ok=True)

W, H, FPS, SR = 1080, 1920, 30, 44100
FONT_BLACK = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
FONT_EMOJI = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
YELLOW = (255, 226, 0)
RED = (255, 52, 72)
GREEN = (60, 230, 120)

# --------------------------------------------------------------------------
# SCRIPT.  Each line = list of (caption, spoken) chunks.  '*' = yellow words.
# --------------------------------------------------------------------------
LINES = [
    [("WHAT IF *GRAVITY*", "What if gravity"), ("TURNED OFF", "turned off"), ("FOR *5 SECONDS?*", "for five seconds?")],
    [("EVERYONE THINKS", "Everyone thinks"), ("YOU'D LAUNCH\nINTO *SPACE*", "you'd launch into space.")],
    [("*WRONG.*", "Wrong."), ("GRAVITY ISN'T\nA ROCKET", "Gravity isn't a rocket."), ("IT JUST STOPS\n*PULLING* YOU DOWN", "It just stops pulling you down.")],
    [("SO YOU KEEP MOVING", "So you keep moving"), ("AT THE *SAME SPEED*", "at the same speed"), ("YOU ALREADY HAD", "you already had.")],
    [("EARTH SPINS YOU AT", "Earth spins you at"), ("*1,670 KM/H*", "over sixteen hundred kilometers an hour.")],
    [("BUT THE GROUND\n*CURVES AWAY*", "But the ground curves away,"), ("SO AFTER 5 SECONDS", "so after five seconds,"), ("YOU'RE ONLY\n*40 CM* UP", "you're only forty centimeters up.")],
    [("EVERYTHING *FLOATS*", "Everything just floats."), ("YOUR BACKPACK", "Your backpack."), ("YOUR CAR", "Your car."), ("YOUR WHOLE\n*SCHOOL*", "Your whole school.")],
    [("EARTH IS BASICALLY", "Earth is basically"), ("A *SQUISHED BALL*", "a squished ball"), ("HELD TOGETHER\nBY *GRAVITY*", "held together by gravity.")],
    [("LEAVE IT OFF\nLONG ENOUGH", "Leave it off long enough,"), ("AND THE\n*WHOLE PLANET*", "and the whole planet"), ("*COMES APART*", "comes apart.")],
    [("BUT 5 SECONDS?", "But five seconds?"), ("YOU'RE *FINE*", "You're fine."), ("JUST *DO NOT* JUMP", "Just do not jump.")],
    [("A NORMAL JUMP\nGOES UP", "A normal jump goes up"), ("*3 METERS*\nPER SECOND", "three meters per second."), ("WITH NO GRAVITY", "With no gravity,"), ("YOU *NEVER*\nSLOW DOWN", "you never slow down.")],
    [("*15 METERS* LATER", "Fifteen meters later,"), ("THAT'S 5 STORIES", "that's five stories,"), ("GRAVITY\n*COMES BACK*", "gravity comes back.")],
    [("*OUCH.*", "Ouch.")],
    [("FOLLOW FOR MORE", "Follow for more"), ("PHYSICS THAT\n*RUINS*", "physics that ruins"), ("YOUR DAY", "your day.")],
]
GAP = {12: 0.9, 0: 0.30, 1: 0.20, 2: 0.18, 10: 0.10, 11: 0.05}
LEAD_IN = 0.55
VOICE_NAME = os.environ.get("VOICE", "slt")  # flite voices: slt, awb, rms, kal
VOICE_SPEED = os.environ.get("VOICE_SPEED", "1.17")
PIPER_MODEL = os.environ.get("PIPER_MODEL")  # path to a piper .onnx voice -> natural voice
PIPER_PACE = os.environ.get("PIPER_PACE", "0.88")  # <1 = faster
TAIL = 1.1

# --------------------------------------------------------------------------
# Voice + timeline
# --------------------------------------------------------------------------
def read_wav(path):
    with wave.open(path) as w:
        raw = w.readframes(w.getnframes())
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    return a


def make_voice(i):
    text = " ".join(sp for _, sp in LINES[i])
    tf = os.path.join(WORK, f"line{i}.txt")
    open(tf, "w").write(text)
    out = os.path.join(WORK, f"line{i}.wav")
    if PIPER_MODEL:  # natural neural voice (piper-tts)
        raw = os.path.join(WORK, f"line{i}_raw.wav")
        subprocess.run(["python3", "-m", "piper", "-m", PIPER_MODEL, "-f", raw, "--length-scale", PIPER_PACE],
                       input=text.encode(), check=True, stderr=subprocess.DEVNULL)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", raw, "-af",
                        "aresample=44100,highpass=f=80", "-ac", "1", "-c:a", "pcm_s16le", out], check=True)
    else:  # robotic fallback: ffmpeg flite
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
             f"flite=textfile={tf}:voice={VOICE_NAME}", "-af", f"atempo={VOICE_SPEED},aresample=44100,highpass=f=150",
             "-ac", "1", "-c:a", "pcm_s16le", out], check=True)
    a = read_wav(out)
    thr = 0.012
    idx = np.where(np.abs(a) > thr)[0]
    a = a[idx[0]: idx[-1] + 1]
    return a


def silences(a, min_len=0.09):
    win = int(0.01 * SR)
    n = len(a) // win
    env = np.sqrt((a[: n * win].reshape(n, win) ** 2).mean(1))
    quiet = env < 0.012
    segs, s = [], None
    for k, q in enumerate(quiet):
        if q and s is None:
            s = k
        if (not q) and s is not None:
            if (k - s) * 0.01 >= min_len:
                segs.append(((s + k) / 2 * 0.01))
            s = None
    return segs


def build_timeline():
    global VOICE, LINE_T, CH, EV, TOTAL
    VOICE = [make_voice(i) for i in range(len(LINES))]
    LINE_T, CH = [], []
    cur = LEAD_IN
    for i, line in enumerate(LINES):
        a = VOICE[i]
        dur = len(a) / SR
        LINE_T.append((cur, cur + dur))
        w = []
        for cap, sp in line:
            wt = len(sp.replace(" ", "")) + (5 if sp[-1] in ",.?!" else 0)
            w.append(wt)
        w = np.array(w, float)
        bounds = np.concatenate([[0], np.cumsum(w) / w.sum() * dur])
        sil = silences(a)
        for k in range(1, len(line)):
            if line[k - 1][1][-1] in ",.?!" and sil:
                near = min(sil, key=lambda s: abs(s - bounds[k]))
                if abs(near - bounds[k]) < 0.4:
                    bounds[k] = near
        for k in range(1, len(bounds)):
            bounds[k] = max(bounds[k], bounds[k - 1] + 0.12)
        bounds[-1] = dur
        CH.append([(cur + bounds[k], cur + bounds[k + 1]) for k in range(len(line))])
        cur += dur + GAP.get(i, 0.15)
    TOTAL = cur + TAIL
    gon = CH[11][2][0]
    EV = dict(
        wrong=LINE_T[2][0], earth_off=LINE_T[8][0], explode=CH[8][2][0], fine=CH[9][1][0],
        warn=CH[9][2][0], jump=CH[10][1][0], gon=gon, impact=gon + 0.62, ouch=LINE_T[12][0],
        follow=LINE_T[13][0], tick0=LINE_T[0][0],
    )


# --------------------------------------------------------------------------
# Audio synthesis
# --------------------------------------------------------------------------
def tt(d):
    return np.arange(int(d * SR)) / SR


def sweep(f0, f1, d, shape="exp"):
    t = tt(d)
    f = f0 * (f1 / f0) ** (t / d) if shape == "exp" else f0 + (f1 - f0) * t / d
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def noise(d, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, int(d * SR))


def lowpass(x, fc):
    a = math.exp(-2 * math.pi * fc / SR)
    y = np.empty_like(x)
    s = 0.0
    for i in range(len(x)):
        s = (1 - a) * x[i] + a * s
        y[i] = s
    return y


def sfx_whoosh(d=0.4, up=True):
    n = noise(d, 3)
    t = tt(d)
    env = np.sin(np.pi * t / d) ** 2
    sig = lowpass(n, 1800) - lowpass(n, 200)
    return sig * env * 1.8


def sfx_boom(d=1.4):
    t = tt(d)
    body = sweep(95, 32, d) * np.exp(-t * 2.6)
    click = lowpass(noise(d, 5), 900) * np.exp(-t * 14) * 0.8
    return np.tanh((body + click) * 2.2) * 0.9


def sfx_explosion(d=1.8):
    t = tt(d)
    n = lowpass(noise(d, 8), 1400) * np.exp(-t * 2.2)
    return np.tanh((n * 2.0 + sweep(80, 28, d) * np.exp(-t * 2.2)) * 1.8) * 0.9


def sfx_pop(f=900, d=0.09):
    t = tt(d)
    return sweep(f, f * 0.4, d) * np.exp(-t * 35)


def sfx_beep(f=880, d=0.12):
    t = tt(d)
    return np.sin(2 * np.pi * f * t) * np.exp(-t * 14)


def sfx_ding(f=1318, d=0.9):
    t = tt(d)
    return (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.01 * t)) * np.exp(-t * 5) * 0.6


def sfx_riser(d=1.0):
    t = tt(d)
    n = noise(d, 9)
    hp = n - lowpass(n, 300 + 0)
    return (hp * (t / d) ** 2 * 0.6 + sweep(220, 1800, d) * (t / d) ** 1.5 * 0.5)


def sfx_boing(d=0.5):
    t = tt(d)
    f = 180 + 520 * (t / d) ** 0.6
    ph = 2 * np.pi * np.cumsum(f * (1 + 0.04 * np.sin(2 * np.pi * 18 * t))) / SR
    return np.sin(ph) * np.exp(-t * 4)


def sfx_fall(d=0.62):
    t = tt(d)
    return sweep(1500, 320, d) * (0.3 + 0.7 * t / d) * 0.6


def sfx_wah(d=1.3):
    out = np.zeros(int(d * SR))
    for k, (f, st, ln) in enumerate([(392, 0.0, 0.3), (370, 0.3, 0.3), (349, 0.6, 0.3), (330, 0.9, 0.4)]):
        t = tt(ln)
        vib = 1 + (0.02 * np.sin(2 * np.pi * 7 * t) if k == 3 else 0)
        ph = 2 * np.pi * np.cumsum(f * vib * np.ones_like(t)) / SR
        saw = ((ph / (2 * np.pi)) % 1) * 2 - 1
        sig = lowpass(saw, 1100) * np.minimum(1, t * 60) * np.exp(-t * 2.2)
        out[int(st * SR): int(st * SR) + len(sig)] += sig
    return out * 0.9


def sfx_glitch(d=0.5):
    t = tt(d)
    rng = np.random.default_rng(4)
    gate = (np.sin(2 * np.pi * 23 * t) > 0.2).astype(float)
    return (rng.uniform(-1, 1, len(t)) * gate * 0.6 + sweep(900, 60, d) * 0.5) * np.exp(-t * 3)


def mix(buf, sig, t, gain=1.0):
    i = int(t * SR)
    if i >= len(buf) or i + len(sig) <= 0:
        return
    s0 = max(0, -i)
    n = min(len(sig) - s0, len(buf) - max(i, 0))
    buf[max(i, 0): max(i, 0) + n] += sig[s0: s0 + n] * gain


def kick():
    t = tt(0.28)
    return np.sin(2 * np.pi * np.cumsum(48 + 130 * np.exp(-t * 30)) / SR) * np.exp(-t * 9) * 1.1


def hat(d=0.05, seed=1):
    n = noise(d, seed)
    return (n - np.roll(n, 1)) * np.exp(-tt(d) * 70) * 0.5


def clap():
    d = 0.2
    n = noise(d, 6)
    t = tt(d)
    sig = (n - lowpass(n, 900)) * (np.exp(-t * 28) + 0.7 * np.exp(-((t - 0.015) * 120) ** 2) * 0 + 0)
    for off in (0.0, 0.012, 0.024):
        k = int(off * SR)
        sig[k:] += (n[: len(n) - k] - lowpass(n, 900)[: len(n) - k]) * np.exp(-t[: len(n) - k] * 60) * 0.5
    return sig * 0.7


def bass(f, d=0.34):
    t = tt(d)
    ph = 2 * np.pi * np.cumsum(f * (1 + 0.5 * np.exp(-t * 30))) / SR
    return np.tanh(np.sin(ph) * 2.2) * np.exp(-t * 4) * 0.7


def pluck(f, d=0.22):
    t = tt(d)
    ph = 2 * np.pi * f * t
    return (np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph)) * np.exp(-t * 11) * 0.5


def build_audio():
    n = int((TOTAL + 0.3) * SR)
    voice = np.zeros(n, np.float32)
    for i, a in enumerate(VOICE):
        mix(voice, a, LINE_T[i][0])
    voice = voice / max(1e-6, np.abs(voice).max()) * 0.92

    # ---- music bed (140bpm, Am-F-C-G) ----
    music = np.zeros(n, np.float32)
    bpm = 140
    beat = 60 / bpm
    roots = [55.0, 43.65, 65.41, 49.0]
    arp_roots = [220.0, 174.6, 261.6, 196.0]
    arp_int = [[0, 3, 7, 12], [0, 4, 7, 12], [0, 4, 7, 12], [0, 4, 7, 12]]
    k_s, c_s = kick(), clap()
    nb = int(TOTAL / beat) + 4
    for b in range(nb):
        t0 = b * beat
        bar = (b // 4) % 4
        pos = b % 4
        mix(music, k_s, t0, 0.9)
        if pos in (1, 3):
            mix(music, c_s, t0, 0.6)
        mix(music, hat(seed=b), t0 + beat * 0.5, 0.35)
        mix(music, hat(0.04, seed=b + 100), t0, 0.18)
        mix(music, hat(0.04, seed=b + 200), t0 + beat * 0.25, 0.12)
        mix(music, hat(0.04, seed=b + 300), t0 + beat * 0.75, 0.15)
        if pos in (0, 2):
            mix(music, bass(roots[bar], 0.5 if pos == 0 else 0.3), t0, 0.8)
        if pos == 3:
            mix(music, bass(roots[bar] * 1.5, 0.2), t0 + beat * 0.5, 0.6)
        if b >= 8:
            for q in range(2):
                f = arp_roots[bar] * 2 ** (arp_int[bar][(b * 2 + q) % 4] / 12)
                mix(music, pluck(f), t0 + q * beat * 0.5, 0.16)
    music[: int(0.2 * SR)] *= np.linspace(0, 1, int(0.2 * SR))
    # sidechain duck under the voice
    win = int(0.06 * SR)
    env = np.convolve(np.abs(voice), np.ones(win) / win, mode="same")
    duck = 1 - 0.62 * np.clip(env / 0.12, 0, 1)
    music = music * duck * 0.55
    # fade out end
    fo = int(0.9 * SR)
    music[-fo:] *= np.linspace(1, 0, fo)

    # ---- sfx ----
    sfx = np.zeros(n, np.float32)
    mix(sfx, sfx_glitch(0.55), 0.0, 0.7)
    mix(sfx, sfx_riser(LINE_T[0][1] - LINE_T[0][0] + 0.2), 0.1, 0.5)
    a0, a1 = LINE_T[0]
    for k in range(5):
        mix(sfx, sfx_beep(660 + 110 * (4 - k) * 0 + 40 * k, 0.12), a0 + (a1 - a0) * k / 5 + 0.05, 0.5)
    mix(sfx, sfx_boom(), a1 + 0.02, 0.7)
    for i in (1, 3, 5, 6, 7, 9, 10, 13):
        mix(sfx, sfx_whoosh(0.35), LINE_T[i][0] - 0.12, 0.55)
    mix(sfx, sfx_boom(), EV["wrong"], 1.0)
    for k, ci in enumerate([0, 1, 2]):
        mix(sfx, sfx_pop(900 + 150 * k), CH[6][min(ci + 1, 3)][0] + 0.02, 0.6)
    mix(sfx, sfx_pop(1200), CH[6][0][0] + 0.2, 0.5)
    mix(sfx, sfx_riser(0.9), EV["explode"] - 0.8, 0.55)
    mix(sfx, sfx_explosion(), EV["explode"], 1.0)
    mix(sfx, sfx_ding(), EV["fine"], 0.8)
    mix(sfx, sfx_beep(1500, 0.3), EV["warn"] - 0.02, 0.5)
    mix(sfx, sfx_boing(), EV["jump"] + 0.05, 0.7)
    mix(sfx, sfx_boom(0.9), EV["gon"], 0.9)
    mix(sfx, sfx_fall(), EV["gon"] + 0.0, 0.8)
    mix(sfx, sfx_explosion(1.0), EV["impact"], 0.9)
    mix(sfx, sfx_wah(), EV["ouch"] + 0.7, 0.7)
    mix(sfx, sfx_ding(1568), EV["follow"] + CH[13][2][0] - EV["follow"] + 0.5, 0.7)
    mix(sfx, sfx_ding(2093, 0.8), EV["follow"] + CH[13][2][0] - EV["follow"] + 0.65, 0.5)

    mixd = voice * 1.0 + music + sfx * 0.9
    mixd = np.tanh(mixd * 1.1) / np.tanh(1.1)
    mixd = mixd / np.abs(mixd).max() * 0.92
    path = os.path.join(WORK, "mix.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        st = np.stack([mixd, mixd], 1)
        w.writeframes((st * 32767).astype(np.int16).tobytes())
    return path


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def out_cubic(x):
    return 1 - (1 - clamp(x)) ** 3


def out_back(x):
    x = clamp(x)
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def in_quad(x):
    return clamp(x) ** 2


@lru_cache(maxsize=64)
def font(size):
    return ImageFont.truetype(FONT_BLACK, int(size))


@lru_cache(maxsize=128)
def emoji_base(ch):
    f = ImageFont.truetype(FONT_EMOJI, 109)
    im = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((100, 100), ch, font=f, embedded_color=True, anchor="mm")
    return im.crop(im.getbbox())


def emo(ch, size, sy=1.0):
    b = emoji_base(ch)
    s = size / max(b.size)
    return b.resize((max(1, int(b.width * s)), max(1, int(b.height * s * sy))), Image.BILINEAR)


@lru_cache(maxsize=256)
def text_sprite(txt, size, fill=(255, 255, 255), stroke=10, sfill=(0, 0, 0)):
    f = font(size)
    lines = txt.split("\n")
    wmax = max(f.getlength(l) for l in lines)
    lh = int(size * 1.08)
    pad = stroke + 6
    im = Image.new("RGBA", (int(wmax) + pad * 2, lh * len(lines) + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k, l in enumerate(lines):
        x = (im.width - f.getlength(l)) / 2
        d.text((x, pad + k * lh), l, font=f, fill=fill, stroke_width=stroke, stroke_fill=sfill)
    return im


@lru_cache(maxsize=256)
def caption_sprite(text):
    lines = text.split("\n")

    def width(sz):
        f = font(sz)
        return max(sum(f.getlength(s) for s in l.split("*")) for l in lines)

    size = 118
    while size > 56 and width(size) > 900:
        size -= 4
    f = font(size)
    sw = max(8, size // 8)
    lh = int(size * 1.12)
    pad = sw + 10
    im = Image.new("RGBA", (int(width(size)) + pad * 2, lh * len(lines) + pad * 2 + 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k, l in enumerate(lines):
        segs = l.split("*")
        tw = sum(f.getlength(s) for s in segs)
        x = (im.width - tw) / 2
        y = pad + k * lh
        for si, s in enumerate(segs):
            col = YELLOW if si % 2 else (255, 255, 255)
            d.text((x, y + 9), s, font=f, fill=(0, 0, 0), stroke_width=sw, stroke_fill=(0, 0, 0))  # shadow
            d.text((x, y), s, font=f, fill=col, stroke_width=sw, stroke_fill=(0, 0, 0))
            x += f.getlength(s)
    return im


def place(c, spr, x, y, scale=1.0, angle=0.0, alpha=1.0):
    if spr is None:
        return
    if scale != 1.0:
        spr = spr.resize((max(1, int(spr.width * scale)), max(1, int(spr.height * scale))), Image.BILINEAR)
    if angle:
        spr = spr.rotate(angle, expand=True, resample=Image.BICUBIC)
    if alpha < 1.0:
        a = spr.getchannel("A").point(lambda v: int(v * alpha))
        spr = spr.copy()
        spr.putalpha(a)
    c.paste(spr, (int(x - spr.width / 2), int(y - spr.height / 2)), spr)


def mix_col(a, b, k):
    return tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))


@lru_cache(maxsize=16)
def bg_array(c1, c2):
    y = np.linspace(0, 1, H)[:, None, None]
    g = np.array(c1)[None, None, :] * (1 - y) + np.array(c2)[None, None, :] * y
    g = np.broadcast_to(g, (H, W, 3)).copy()
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H * 0.45) / (H * 0.7)) ** 2)
    g *= (1 - 0.45 * np.clip(r, 0, 1) ** 2)[..., None]
    return g.astype(np.uint8)


_rng = random.Random(7)
STARS = [(_rng.random() * W, _rng.random() * H, 20 + _rng.random() * 90, 2 + _rng.random() * 4) for _ in range(70)]


def make_bg(S, c1, c2, star_dir=-1, speed=1.0, tint=(255, 255, 255)):
    im = Image.fromarray(bg_array(c1, c2))
    d = ImageDraw.Draw(im)
    for x, y, sp, r in STARS:
        yy = (y + star_dir * sp * speed * S.t) % H
        col = mix_col(c2, tint, 0.55)
        d.ellipse([x - r, yy - r, x + r, yy + r], fill=col)
    return im


def draw_ground(c, y, h=260):
    d = ImageDraw.Draw(c)
    d.rectangle([0, y, W, y + h], fill=(52, 105, 66))
    d.rectangle([0, y, W, y + 22], fill=(70, 200, 100))


def arrow(d, x0, y0, x1, y1, col, w=26, head=60):
    ang = math.atan2(y1 - y0, x1 - x0)
    hx, hy = x1 - math.cos(ang) * head * 0.6, y1 - math.sin(ang) * head * 0.6
    d.line([x0, y0, hx, hy], fill=col, width=w)
    px, py = -math.sin(ang), math.cos(ang)
    d.polygon([(x1, y1), (hx + px * head * 0.7, hy + py * head * 0.7), (hx - px * head * 0.7, hy - py * head * 0.7)], fill=col)


def warning_tri(c, x, y, size, t):
    d = ImageDraw.Draw(c)
    s = size * (1 + 0.06 * math.sin(t * 14))
    pts = [(x, y - s * 0.55), (x + s * 0.62, y + s * 0.45), (x - s * 0.62, y + s * 0.45)]
    d.polygon(pts, fill=(255, 205, 0), outline=(0, 0, 0))
    d.line(pts + [pts[0]], fill=(0, 0, 0), width=int(size * 0.09), joint="curve")
    d.rounded_rectangle([x - s * 0.05, y - s * 0.22, x + s * 0.05, y + s * 0.18], radius=8, fill=(0, 0, 0))
    d.ellipse([x - s * 0.06, y + s * 0.24, x + s * 0.06, y + s * 0.36], fill=(0, 0, 0))


def rounded_label(c, text, x, y, size, fg, bg, stroke=0, pad=36, scale=1.0, angle=0.0):
    spr = text_sprite(text, size, fg, stroke)
    w, h = spr.width + pad * 2, spr.height + pad
    box = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(box).rounded_rectangle([0, 0, w - 1, h - 1], radius=h // 2 if h < 200 else 40, fill=bg)
    box.alpha_composite(spr, (pad, pad // 2))
    place(c, box, x, y, scale, angle)


# --------------------------------------------------------------------------
# Scenes.  S has: t, line, lt (time since line start), p (0..1 line progress),
# ci (chunk idx), cp (chunk progress), st (time since scene start)
# --------------------------------------------------------------------------
SCENE_OF_LINE = {0: "hook", 1: "launch", 2: "wrong", 3: "curve", 4: "curve", 5: "cm40", 6: "float",
                 7: "earth", 8: "earth", 9: "fine", 10: "jump", 11: "jump", 12: "jump", 13: "cta"}
BGS = {
    "hook": ((70, 0, 110), (6, 0, 24)), "launch": ((14, 40, 120), (0, 0, 28)), "wrong": ((150, 0, 30), (30, 0, 8)),
    "curve": ((10, 70, 100), (0, 12, 30)), "cm40": ((16, 90, 70), (0, 22, 20)), "float": ((95, 30, 150), (14, 0, 50)),
    "earth": ((110, 20, 60), (14, 0, 14)), "fine": ((20, 110, 90), (0, 24, 26)), "jump": ((25, 55, 130), (4, 4, 36)),
    "cta": ((170, 10, 110), (30, 0, 60)),
}


def sc_hook(c, S):
    t = S.t
    pulse = 1 + 0.035 * math.sin(t * 9)
    place(c, emo("🌍", 600 * pulse), 540, 800, angle=math.sin(t * 2.2) * 6)
    items = "🚗🐕🍕📱🪑🎒🏀"
    for k, e in enumerate(items):
        a = t * 0.8 + k * 2 * math.pi / len(items)
        r = 470 + 35 * math.sin(t * 1.7 + k)
        x = 540 + r * math.cos(a)
        y = 800 + r * 0.6 * math.sin(a) - 40 * S.p * 6 * 0.2
        place(c, emo(e, 140), x, y, angle=t * 70 * (1 if k % 2 else -1))
    n = max(1, 5 - int(S.p * 5))
    frac = (S.p * 5) % 1
    spr = text_sprite(str(n), 560, YELLOW, 26)
    place(c, spr, 540, 800, 1 + 0.5 * (1 - frac) ** 3)
    # glitchy title
    j = 6 if int(t * 12) % 3 == 0 else 0
    for dx, col in ((-j, (0, 255, 255)), (j, (255, 0, 120)), (0, RED)):
        place(c, text_sprite("GRAVITY\nOFF", 170, col, 16 if col == RED else 0), 540 + dx, 330)


def sc_launch(c, S):
    ground = 1090
    draw_ground(c, ground)
    p = S.p
    launch = 0.52
    px, base = 540, ground - 140
    d = ImageDraw.Draw(c)
    if p < launch:
        sq = 1 - 0.12 * clamp((p - 0.3) / 0.2) * (1 if p < 0.5 else 0)
        place(c, emo("🧍", 270, sq), px, ground - 135 * sq)
        # thought bubble
        for (bx, by, r) in ((650, 880, 16), (700, 800, 26), (770, 700, 40)):
            d.ellipse([bx - r, by - r, bx + r, by + r], fill=(255, 255, 255))
        d.ellipse([640, 330, 940, 590], fill=(255, 255, 255))
        d.ellipse([610, 420, 790, 620], fill=(255, 255, 255))
        place(c, emo("🚀", 210), 790, 460, angle=math.sin(S.t * 5) * 8)
        place(c, emo("🤯", 60), 880, 360)
    else:
        q = (p - launch) / (1 - launch)
        y = base - 3200 * q ** 2
        place(c, emo("🔥", 150), px, y + 210, angle=0)
        place(c, emo("🚀", 300), px, y + 110, angle=45)
        place(c, emo("🧍", 270), px, y - 60)
        rng = random.Random(5)
        for _ in range(16):
            lx = rng.randint(60, 1020)
            ly = (rng.randint(0, H) + q * 3000 * rng.uniform(0.6, 1.4)) % H
            d.line([lx, ly, lx, ly + 150 * q + 20], fill=(255, 255, 255), width=5)


def sc_wrong(c, S):
    ground = 1090
    draw_ground(c, ground)
    d = ImageDraw.Draw(c)
    lt = S.lt
    place(c, emo("🧍", 270), 700, ground - 135)
    # rocket crossed out
    place(c, emo("🚀", 260), 290, 780, angle=0)
    place(c, emo("❌", 300), 290, 780, scale=1 + 0.05 * math.sin(S.t * 10))
    # gravity arrow shrinking away
    k = clamp((S.p - 0.45) / 0.5)
    L = 260 * (1 - out_cubic(k))
    if L > 20:
        arrow(d, 700, 420, 700, 420 + L, RED, w=34, head=90)
    else:
        place(c, text_sprite("0", 150, GREEN, 14), 700, 560, scale=1 + 0.2 * math.sin(S.t * 10))
    place(c, text_sprite("GRAVITY", 80, (255, 255, 255), 10), 700, 340)
    if lt < 1.05:
        sc = out_back(lt / 0.18) if lt < 0.4 else 1 + 0.4 * clamp((lt - 0.85) / 0.2)
        al = 1 - clamp((lt - 0.85) / 0.2)
        place(c, text_sprite("WRONG", 250, (255, 255, 255), 20, (200, 0, 20)), 540, 800, sc, angle=-9, alpha=al)


def sc_curve(c, S):
    R = 1000
    C = (540, 2000)
    th0 = -0.35
    w = 0.12
    st = S.st
    d = ImageDraw.Draw(c)
    d.ellipse([C[0] - R - 26, C[1] - R - 26, C[0] + R + 26, C[1] + R + 26], fill=(110, 190, 255))
    d.ellipse([C[0] - R, C[1] - R, C[0] + R, C[1] + R], fill=(34, 90, 190))
    for k in range(-30, 31):
        th = ((k * 0.17 + w * st + math.pi) % (2 * math.pi)) - math.pi
        if abs(th) > 0.78:
            continue
        rr = R - 40
        px, py = C[0] + rr * math.sin(th), C[1] - rr * math.cos(th)
        d.ellipse([px - 55, py - 20, px + 55, py + 20], fill=(46, 140, 80))
    # buildings on the surface
    objs = "🏠🌳🏢🏠🌳🌳🏢"
    for k in range(-30, 31):
        th = ((k * 0.2 + w * st + math.pi) % (2 * math.pi)) - math.pi
        if abs(th) > 0.78:
            continue
        e = objs[k % len(objs)]
        sz = 120 if e != "🏢" else 150
        px, py = C[0] + (R + sz * 0.42) * math.sin(th), C[1] - (R + sz * 0.42) * math.cos(th)
        place(c, emo(e, sz), px, py, angle=-math.degrees(th))
    # person flying off along the tangent
    P0 = (C[0] + R * math.sin(th0), C[1] - R * math.cos(th0))
    s = R * w * st
    dirv = (math.cos(th0), math.sin(th0))
    nrm = (math.sin(th0), -math.cos(th0))
    px = P0[0] + s * dirv[0] + nrm[0] * 100
    py = P0[1] + s * dirv[1] + nrm[1] * 100
    # dashed trajectory
    for k in range(0, 60):
        a0 = k * 40
        if a0 > s:
            break
        d.line([P0[0] + a0 * dirv[0] + nrm[0] * 100, P0[1] + a0 * dirv[1] + nrm[1] * 100,
                P0[0] + (a0 + 22) * dirv[0] + nrm[0] * 100, P0[1] + (a0 + 22) * dirv[1] + nrm[1] * 100], fill=YELLOW, width=8)
    place(c, emo("🧍", 200), px, py, angle=-S.st * 12)
    if S.line == 3:
        place(c, text_sprite("SAME SPEED →", 70, YELLOW, 10), 540, 460)
    else:
        sp = int(1670 * out_cubic(S.lt / 1.6))
        place(c, text_sprite(f"{sp:,} km/h", 150, YELLOW, 16), 540, 430, scale=1 + 0.03 * math.sin(S.t * 14))
        place(c, text_sprite("(at the equator)", 54, (255, 255, 255), 8), 540, 580)
        place(c, emo("✈️", 120), 870, 760, angle=-10)
        place(c, text_sprite("jet: 900", 44, (255, 255, 255), 7), 870, 840)


def sc_cm40(c, S):
    ground = 1090
    draw_ground(c, ground)
    d = ImageDraw.Draw(c)
    rise = 85 * out_cubic(S.p / 0.8)
    py = ground - 190 - rise
    place(c, emo("🧍", 380), 540, py)
    # ground reference line
    for x in range(0, W, 50):
        d.line([x, ground, x + 28, ground], fill=(255, 255, 255), width=5)
    # measure arrow
    x = 780
    d.line([x, ground, x, ground - rise], fill=YELLOW, width=10)
    d.line([x - 24, ground - rise, x + 24, ground - rise], fill=YELLOW, width=10)
    d.line([x - 24, ground, x + 24, ground], fill=YELLOW, width=10)
    cm = int(40 * out_cubic(S.p / 0.8))
    place(c, text_sprite(f"+{cm} cm", 130, YELLOW, 14), 540, 400, scale=1 + 0.04 * math.sin(S.t * 12))
    place(c, emo("🪑", 150), 220, ground - 75)
    place(c, text_sprite("about a\nchair high", 50, (255, 255, 255), 8), 220, ground + 60)
    if S.ci == 2:
        place(c, text_sprite("THAT'S IT 😭".replace(" 😭", ""), 90, (255, 255, 255), 10), 540, 560, angle=-3)
        place(c, emo("😭", 110), 800, 560)


FLOAT_ITEMS = [("☕", 150, 250, 560, 0), ("📱", 130, 810, 520, 0), ("🍕", 150, 840, 900, 0), ("🐶", 160, 200, 880, 0),
               ("🎒", 260, 300, 700, 1), ("🚗", 330, 770, 720, 2), ("🏫", 380, 540, 1010, 3)]


def sc_float(c, S):
    place(c, text_sprite("WEIGHTLESS", 130, (255, 255, 255), 14), 540, 330, scale=1 + 0.03 * math.sin(S.t * 8), angle=math.sin(S.t * 3) * 3)
    for k, (e, sz, x, y, ci) in enumerate(FLOAT_ITEMS):
        t0 = CH[6][ci][0] + (0.0 if ci else 0.12 * k)
        if S.t < t0:
            continue
        sc = out_back((S.t - t0) / 0.35)
        fx = x + 30 * math.sin(S.t * 1.3 + k)
        fy = y - 25 * (S.t - t0) + 25 * math.sin(S.t * 1.7 + k * 2) - 5 * k
        place(c, emo(e, sz * sc if sc > 0.05 else 4), fx, fy, angle=(S.t - t0) * 25 * (1 if k % 2 else -1))


def sc_earth(c, S):
    d = ImageDraw.Draw(c)
    cx, cy = 540, 700
    t = S.t
    off = EV["earth_off"]
    if t < off:
        # squished by gravity
        k = S.lt
        place(c, emo("🌍", 520, 0.9), cx, cy + 20, scale=1 + 0.02 * math.sin(t * 12))
        for j in range(8):
            a = j * math.pi / 4 + 0.4
            rr = 390 - 22 * (1 + math.sin(t * 9 + j))
            x0, y0 = cx + (rr + 130) * math.cos(a), cy + (rr + 130) * math.sin(a)
            x1, y1 = cx + rr * math.cos(a), cy + rr * math.sin(a)
            arrow(d, x0, y0, x1, y1, RED, w=22, head=54)
        place(c, text_sprite("GRAVITY SQUEEZE", 70, RED, 10), 540, 330)
    else:
        e = t - off
        ex = out_cubic(e / 2.4)
        boom = EV["explode"]
        if t < boom:
            size = 520 * (1 + 0.55 * ex)
            sh = (random.Random(int(t * 30)).uniform(-1, 1) * 8 * ex, random.Random(int(t * 31)).uniform(-1, 1) * 8 * ex)
            place(c, emo("🌍", size), cx + sh[0], cy + sh[1])
            for r_i in range(3):
                rr = ((e * 380 + r_i * 130) % 400) + 280
                d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(255, 255, 255), width=6)
            if S.ci >= 1:
                rng = random.Random(2)
                for _ in range(9):
                    a = rng.uniform(0, 6.28)
                    r0 = size * 0.1
                    r1 = size * rng.uniform(0.3, 0.5) * clamp((t - CH[8][1][0]) / 0.6 + 0.1)
                    d.line([cx + r0 * math.cos(a), cy + r0 * math.sin(a), cx + r1 * math.cos(a + 0.1), cy + r1 * math.sin(a + 0.1)],
                           fill=(255, 190, 40), width=10)
            place(c, text_sprite("NO GRAVITY", 78, YELLOW, 10), 540, 330)
            place(c, text_sprite("PRESSURE: 💥".replace(" 💥", " ↑↑↑"), 60, (255, 255, 255), 8), 540, 1060)
        else:
            q = t - boom
            place(c, emo("💥", 700 * out_back(q / 0.3) + 10), cx, cy, alpha=1 - clamp((q - 0.5) / 0.8))
            rng = random.Random(11)
            for k in range(16):
                a = rng.uniform(0, 6.28)
                v = rng.uniform(350, 900)
                place(c, emo("🪨", rng.uniform(70, 160)), cx + v * q * math.cos(a), cy + v * q * math.sin(a), angle=q * 300 * (1 if k % 2 else -1))
            place(c, text_sprite("EARTH:\nGONE", 150, RED, 16), 540, 1000, scale=out_back(q / 0.4) , angle=-4)


def sc_fine(c, S):
    if S.ci < 2:
        k = out_back(S.lt / 0.4)
        place(c, emo("🌍", 520 * k), 540, 700, angle=math.sin(S.t * 2) * 4)
        place(c, text_sprite("5 SECONDS", 120, YELLOW, 14), 540, 360, scale=k)
        if S.ci == 1:
            kk = out_back((S.t - EV["fine"]) / 0.3)
            place(c, emo("✅", 250 * kk + 4), 810, 960, angle=-8)
            place(c, emo("😌", 150 * kk + 4), 260, 980)
    else:
        ground = 1090
        draw_ground(c, ground)
        q = S.t - EV["warn"]
        crouch = 1 - 0.1 * (0.5 + 0.5 * math.sin(q * 16))
        jit = math.sin(q * 40) * 4
        place(c, emo("🧍", 380, crouch), 540 + jit, ground - 190 * crouch)
        d = ImageDraw.Draw(c)
        flash = 0.5 + 0.5 * math.sin(q * 14)
        warning_tri(c, 170, 480, 230, q)
        warning_tri(c, 910, 480, 230, q)
        place(c, text_sprite("DO NOT\nJUMP", 190, mix_col((255, 255, 255), RED, flash), 18), 540, 470, scale=out_back(q / 0.25) if q < 0.3 else 1)


G_PX = 62  # px per metre in the jump scene
GROUND_J = 1150


def height_at(t):
    t0, t1 = EV["jump"], EV["gon"]
    if t < t0:
        return 0.0
    tau = clamp((t - t0) / (t1 - t0))
    return 15.0 * tau


def sc_jump(c, S):
    d = ImageDraw.Draw(c)
    draw_ground(c, GROUND_J, 200)
    t = S.t
    # building
    bx0, bx1 = 70, 330
    fl = 3 * G_PX
    for f in range(5):
        y1 = GROUND_J - f * fl
        d.rectangle([bx0, y1 - fl, bx1, y1], fill=(120, 130, 160), outline=(30, 30, 50), width=6)
        for wx in (bx0 + 28, bx0 + 98, bx0 + 168):
            d.rectangle([wx, y1 - fl + 40, wx + 56, y1 - 40], fill=(255, 224, 120))
        place(c, text_sprite(str(f + 1), 40, (30, 30, 50), 0), bx1 + 30, y1 - fl / 2)
    # height ruler on right
    rx = 960
    d.line([rx, GROUND_J, rx, GROUND_J - 15 * G_PX], fill=(255, 255, 255), width=5)
    for m in (0, 5, 10, 15):
        yy = GROUND_J - m * G_PX
        d.line([rx - 16, yy, rx + 16, yy], fill=(255, 255, 255), width=5)
        place(c, text_sprite(f"{m}m", 38, (255, 255, 255), 6), rx - 20 if False else rx - 55, yy)
    gon, imp = EV["gon"], EV["impact"]
    px = 640
    size = 190
    if t < EV["jump"]:
        crouch = 1 - 0.14 * clamp((t - (EV["jump"] - 0.5)) / 0.4) if t > EV["jump"] - 0.5 else 1
        place(c, emo("🧍", size, crouch), px, GROUND_J - size / 2 * crouch)
    elif t < gon:
        h = height_at(t)
        place(c, emo("🧍", size), px, GROUND_J - h * G_PX - size / 2, angle=math.sin(t * 3) * 6)
        # velocity arrow (constant!)
        arrow(d, px + 150, GROUND_J - h * G_PX - 40, px + 150, GROUND_J - h * G_PX - 40 - 150, YELLOW, w=18, head=50)
        place(c, text_sprite("3 m/s", 56, YELLOW, 8), px + 250, GROUND_J - h * G_PX - 110)
        tau = (t - EV["jump"]) / (gon - EV["jump"]) * 5
        place(c, text_sprite(f"T+{tau:0.1f}s", 80, (255, 255, 255), 10), 540, 290)
        # trail
        for k in range(1, 8):
            hh = max(0, h - k * 0.9)
            place(c, emo("🧍", size * 0.9), px, GROUND_J - hh * G_PX - size / 2, alpha=0.09 * (8 - k) / 2)
    elif t < imp:
        q = (t - gon) / (imp - gon)
        h = 15.0 * (1 - in_quad(q)) + 0.4 * math.sin(clamp(q * 1.5) * math.pi) * (1 - q)
        place(c, emo("🧍", size), px, GROUND_J - h * G_PX - size / 2, angle=q * 40)
    else:
        q = t - imp
        # impact crater / crack
        d.polygon([(px - 160, GROUND_J), (px - 60, GROUND_J + 60), (px, GROUND_J + 20), (px + 70, GROUND_J + 70), (px + 170, GROUND_J)], fill=(30, 50, 35))
        place(c, emo("😵", 190), px, GROUND_J - 60, angle=90)
        for k in range(3):
            a = q * 6 + k * 2.1
            place(c, emo("💫", 70), px + 90 * math.cos(a), GROUND_J - 190 + 25 * math.sin(a))
        place(c, emo("💨", 160), px - 190, GROUND_J - 60, alpha=1 - clamp(q / 1.0))
        place(c, emo("💨", 160), px + 190, GROUND_J - 60, alpha=1 - clamp(q / 1.0))
        place(c, text_sprite("SPLAT", 260, RED, 22), 540, 700, scale=out_back(q / 0.25), angle=-7)


def sc_cta(c, S):
    q = S.lt
    place(c, emo("🔔", 420), 540, 600, angle=math.sin(S.t * 9) * 22 * (1 if int(S.t * 2) % 2 else 1))
    k = 1 + 0.07 * math.sin(S.t * 8)
    rounded_label(c, "+ FOLLOW", 540, 1000, 120, (255, 255, 255), (255, 40, 90), 0, 60, scale=k)
    place(c, text_sprite("COMMENT WHAT\nTO BREAK NEXT", 66, YELLOW, 9), 540, 1160)
    rng = random.Random(9)
    for i in range(10):
        x = rng.randint(80, 1000)
        y = (1900 - ((S.t * 220 * rng.uniform(0.6, 1.3) + rng.randint(0, 1800)) % 1900))
        place(c, emo("💖", 80), x + 25 * math.sin(S.t * 2 + i), y)


SCENES = dict(hook=sc_hook, launch=sc_launch, wrong=sc_wrong, curve=sc_curve, cm40=sc_cm40, float=sc_float,
              earth=sc_earth, fine=sc_fine, jump=sc_jump, cta=sc_cta)

# --------------------------------------------------------------------------
# Per-frame composition
# --------------------------------------------------------------------------
class S:  # simple namespace
    pass


def find_state(t):
    s = S()
    s.t = t
    li = 0
    for i, (a, b) in enumerate(LINE_T):
        if t >= a - 0.02:
            li = i
    s.line = li
    a, b = LINE_T[li]
    s.lt = max(0.0, t - a)
    s.p = clamp((t - a) / (b - a))
    s.ci = 0
    s.cp = 0.0
    s.in_chunk = a <= t <= b + 0.12
    for k, (c0, c1) in enumerate(CH[li]):
        if t >= c0 - 1e-6:
            s.ci = k
            s.cp = clamp((t - c0) / (c1 - c0))
    s.cs = CH[li][s.ci][0]
    scene = SCENE_OF_LINE[li]
    first = min(i for i, v in SCENE_OF_LINE.items() if v == scene)
    s.scene = scene
    s.st = max(0.0, t - LINE_T[first][0])
    return s


HITS = None


def build_hits():
    global HITS
    HITS = []  # (time, shake_amp, shake_dur, flash_amt, chroma_px)
    for i in range(1, len(LINES)):
        if SCENE_OF_LINE[i] != SCENE_OF_LINE[i - 1]:
            HITS.append((LINE_T[i][0] - 0.05, 4, 0.2, 0.55, 0))
    HITS += [
        (EV["wrong"], 26, 0.55, 0.7, 12), (EV["explode"], 38, 0.9, 0.95, 16), (EV["gon"], 30, 0.6, 0.8, 14),
        (EV["impact"], 46, 0.8, 0.9, 18), (LINE_T[0][0] + 0.0, 12, 0.4, 0.4, 10),
        (LINE_T[0][1] + 0.0, 20, 0.5, 0.6, 12), (EV["fine"], 6, 0.3, 0.0, 0), (EV["warn"], 14, 0.4, 0.4, 6),
        (EV["jump"] + 0.05, 8, 0.3, 0.0, 0),
    ]


def camera(img, zoom, dx, dy):
    if zoom == 1.0 and dx == 0 and dy == 0:
        return img
    x0 = (W - W / zoom) / 2 - dx
    y0 = (H - H / zoom) / 2 - dy
    return img.transform((W, H), Image.AFFINE, (1 / zoom, 0, x0, 0, 1 / zoom, y0), resample=Image.BILINEAR)


def render_frame(i):
    t = i / FPS
    s = find_state(t)
    c1, c2 = BGS[s.scene]
    img = make_bg(s, c1, c2, star_dir=-1 if s.scene not in ("jump",) else 1)
    SCENES[s.scene](img, s)

    # camera fx
    zoom, shx, shy, flash, chroma = 1.0, 0.0, 0.0, 0.0, 0
    for (t0, amp, dur, fl, ch) in HITS:
        if t0 <= t < t0 + dur:
            k = 1 - (t - t0) / dur
            shx += amp * k * math.sin(t * 90 + t0)
            shy += amp * k * math.cos(t * 77 + t0 * 2)
            zoom = max(zoom, 1 + amp * 0.0016 * k)
            flash = max(flash, fl * k ** 2)
            chroma = max(chroma, int(ch * k))
    # idle zoom pulse on the beat
    beat = 60 / 140
    zoom *= 1 + 0.012 * (1 - ((t % beat) / beat)) ** 3
    img = camera(img, zoom, shx, shy)
    if chroma > 1:
        a = np.array(img)
        a[..., 0] = np.roll(a[..., 0], chroma, axis=1)
        a[..., 2] = np.roll(a[..., 2], -chroma, axis=1)
        img = Image.fromarray(a)
    if flash > 0.02:
        img = Image.blend(img, Image.new("RGB", (W, H), (255, 255, 255)), min(1, flash))
    d = ImageDraw.Draw(img)

    # status pill (gravity state)
    if s.line >= 1 and t < LINE_T[13][0]:
        on = t >= EV["gon"] and t < EV["ouch"] + 99
        txt = "GRAVITY: ON" if on else "GRAVITY: OFF"
        col = (30, 170, 90) if on else (225, 30, 55)
        pulse = 1 + 0.03 * math.sin(t * 10)
        rounded_label(img, txt, 540, 150, 54, (255, 255, 255), col, 0, 44, scale=pulse)

    # captions
    if s.in_chunk and t < LINE_T[s.line][1] + 0.12:
        cap = LINES[s.line][s.ci][0]
        spr = caption_sprite(cap)
        age = t - s.cs
        sc = 1.0 if age > 0.2 else (0.55 + 0.6 * out_back(age / 0.2) * 0.75)
        place(img, spr, 520, 1340, scale=min(1.12, sc) if age < 0.2 else 1.0)

    # progress bar
    d.rectangle([0, 0, W * clamp(t / TOTAL), 10], fill=(255, 255, 255))
    return img.tobytes()


def render_video(audio_path):
    nframes = int(TOTAL * FPS)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", audio_path,
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", OUT]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(4) as pool:
        for n, fr in enumerate(pool.imap(render_frame, range(nframes), chunksize=6)):
            p.stdin.write(fr)
            if n % 100 == 0:
                print(f"frame {n}/{nframes}", flush=True)
    p.stdin.close()
    p.wait()
    print("wrote", OUT)


if __name__ == "__main__":
    build_timeline()
    build_hits()
    print(f"total {TOTAL:.1f}s")
    for i, (a, b) in enumerate(LINE_T):
        print(f"L{i:02d} {a:5.2f}-{b:5.2f}", [f"{x:.2f}" for x, _ in CH[i]])
    if "--stills" in sys.argv:
        ts = [float(x) for x in sys.argv[sys.argv.index("--stills") + 1].split(",")]
        for tm in ts:
            fr = render_frame(int(tm * FPS))
            Image.frombytes("RGB", (W, H), fr).resize((540, 960)).save(os.path.join(WORK, f"still_{tm:.1f}.png"))
        sys.exit()
    audio = build_audio()
    if "--audio-only" in sys.argv:
        sys.exit()
    render_video(audio)
