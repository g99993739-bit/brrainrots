#!/usr/bin/env python3
"""
"Gravity turns off every time someone walks" -- TikTok-style story short generator.

Premise: in Hoverville every footstep switches gravity off for the whole town, so
nobody walks.  Everyone rides flying cars and planes.  Then one guy (Gary) breaks
the rules.

Same recipe as ../gravity_off/make_video.py (and it re-uses that file's drawing and
sound-effect helpers):
  * narration : piper neural voice if PIPER_MODEL is set, otherwise ffmpeg's flite
  * audio     : numpy-synthesised beat + sfx, ducked under the voice, chopped
                whenever gravity is off
  * visuals   : PIL frames (emoji sprites, big stroked captions, shake/zoom/glitch)

Usage:
  PIPER_MODEL=/path/en_US-ryan-high.onnx python3 make_video.py      # -> no_walking.mp4
  python3 make_video.py --stills 1.0,5.5                            # preview PNGs
  python3 make_video.py --audio-only
"""
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import wave
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("NOWALK_WORK", os.path.join(HERE, "_work"))
OUT = os.path.join(HERE, "no_walking.mp4")
os.makedirs(WORK, exist_ok=True)

# Re-use the toolkit from the gravity_off short (loaded by path: both files are called make_video.py).
os.environ["GRAVITY_WORK"] = WORK
_spec = importlib.util.spec_from_file_location("gravity_base", os.path.join(HERE, "..", "gravity_off", "make_video.py"))
base = importlib.util.module_from_spec(_spec)
sys.dont_write_bytecode = True  # don't leave a __pycache__ inside gravity_off/
_spec.loader.exec_module(base)

W, H, FPS, SR = base.W, base.H, base.FPS, base.SR
YELLOW, RED, GREEN = base.YELLOW, base.RED, base.GREEN
CYAN = (60, 220, 255)
clamp, out_cubic, out_back, in_quad = base.clamp, base.out_cubic, base.out_back, base.in_quad
tt, sweep, noise, lowpass, mix = base.tt, base.sweep, base.noise, base.lowpass, base.mix
emo, text_sprite, caption_sprite, place = base.emo, base.text_sprite, base.caption_sprite, base.place
mix_col, make_bg, arrow, rounded_label, camera = base.mix_col, base.make_bg, base.arrow, base.rounded_label, base.camera

BPM = 132
BEAT = 60 / BPM

# --------------------------------------------------------------------------
# SCRIPT.  Each line = list of (caption, spoken) chunks.  '*' = yellow words.
# --------------------------------------------------------------------------
LINES = [
    # 0  hook
    [("IN THIS TOWN", "In this town,"), ("*GRAVITY* TURNS OFF", "gravity turns off"),
     ("EVERY TIME SOMEONE\n*WALKS*", "every time someone walks.")],
    # 1  the rule's consequence
    [("SO NOBODY\n*WALKS.*", "So nobody walks."), ("*EVER.*", "Ever.")],
    # 2  flying everything
    [("EVERYONE RIDES\n*FLYING CARS*", "Everyone rides flying cars"), ("AND *PLANES*", "and planes"),
     ("TO LITERALLY\n*EVERYTHING*", "to literally everything.")],
    # 3  the rule
    [("THE ONE RULE:", "The one rule:"), ("*NEVER* WALK.", "Never walk.")],
    # 4  30 years
    [("30 YEARS.", "Thirty years."), ("*ZERO* STEPS.", "Zero steps.")],
    # 5  enter Gary
    [("THEN ONE GUY,", "Then one guy,"), ("*GARY*,", "Gary,"), ("WANTED HIS\n*MAIL*", "wanted his mail.")],
    # 6  the step
    [("HE LOOKED LEFT.", "He looked left."), ("HE LOOKED RIGHT.", "He looked right."),
     ("AND TOOK\n*ONE STEP.*", "And took one step.")],
    # 7  gravity off
    [("*GRAVITY*", "Gravity"), ("*OFF.*", "off.")],
    # 8  physics of flying cars
    [("CARS ARE BUILT\nTO FIGHT *GRAVITY*", "Flying cars are built to fight gravity."), ("WITH *NO GRAVITY*", "With no gravity,"),
     ("THEY SHOOT\nINTO *SPACE*", "they shoot into space.")],
    # 9  launch montage
    [("*PLANES.*", "Planes."), ("*CARS.*", "Cars."), ("THE *MAYOR.*", "The mayor.")],
    # 10 gravity returns
    [("GRAVITY\nCAME *BACK*", "Gravity came back."), ("EVERYONE\n*FELL*", "Everyone fell."),
     ("GARY TOOK\n*ANOTHER* STEP", "Gary took another step.")],
    # 11 yo-yo
    [("*OFF.*", "Off."), ("*ON.*", "On."), ("*OFF.*", "Off."), ("*ON.*", "On."),
     ("GARY THINKS\nIT'S A *GAME*", "Gary thinks it's a game.")],
    # 12 arrest
    [("THE MAYOR:\n*\"ARREST HIM!\"*", "The mayor yelled, arrest him!"),
     ("BUT ARRESTING HIM\nMEANS *WALKING*", "But arresting him means walking."),
     ("SO *NOBODY*\nCAN TOUCH HIM", "So nobody can touch him.")],
    # 13 Gary wins
    [("GARY IS NOW\nTHE *MAYOR*", "Gary is now the mayor."),
     ("THE *ONLY* GUY IN TOWN\nALLOWED TO *WALK*", "The only guy in town allowed to walk.")],
    # 14 CTA
    [("FOLLOW FOR\n*PART 2*", "Follow for part two."), ("COMMENT WHAT\nGARY *BREAKS NEXT*", "Comment what Gary breaks next.")],
]
GAP = {0: 0.30, 1: 0.15, 5: 0.10, 6: 0.12, 7: 0.12, 9: 0.10, 10: 0.05, 11: 0.10, 13: 0.25}
LEAD_IN = 0.55
TAIL = 1.2

VOICE_NAME = os.environ.get("VOICE", "slt")  # flite fallback voices: slt, awb, rms, kal
VOICE_SPEED = os.environ.get("VOICE_SPEED", "1.17")
PIPER_MODEL = os.environ.get("PIPER_MODEL")  # path to a piper .onnx voice -> natural voice
PIPER_PACE = os.environ.get("PIPER_PACE", "0.88")  # <1 = faster

SCENE_OF_LINE = {0: "hook", 1: "nowalk", 2: "traffic", 3: "rule", 4: "sidewalk", 5: "gary", 6: "step",
                 7: "off", 8: "physics", 9: "launch", 10: "fall", 11: "yoyo", 12: "arrest", 13: "mayor", 14: "cta"}
BGS = {
    "hook": ((78, 26, 130), (8, 4, 44)), "nowalk": ((150, 0, 30), (30, 0, 8)), "traffic": ((22, 84, 170), (6, 10, 52)),
    "rule": ((200, 100, 10), (44, 12, 0)), "sidewalk": ((104, 88, 62), (22, 18, 14)), "gary": ((20, 104, 112), (2, 20, 34)),
    "step": ((90, 8, 14), (6, 0, 0)), "off": ((96, 34, 168), (10, 0, 54)), "physics": ((10, 64, 128), (0, 6, 32)),
    "launch": ((40, 90, 200), (6, 0, 40)), "fall": ((150, 44, 20), (32, 6, 0)), "arrest": ((120, 20, 44), (22, 0, 16)),
    "mayor": ((236, 168, 0), (96, 34, 0)), "cta": ((170, 10, 110), (30, 0, 60)),
}
BG_YOYO = {True: ((70, 26, 176), (10, 0, 56)), False: ((210, 36, 64), (44, 0, 12))}  # gravity OFF / ON
STAR_FX = {"launch": (1, 7.0), "physics": (-1, 1.0), "off": (-1, 0.5)}  # (direction, speed multiplier)

# --------------------------------------------------------------------------
# Voice + timeline
# --------------------------------------------------------------------------
SENT_GAP = {1: 0.22, 4: 0.30, 6: 0.32, 9: 0.26, 11: 0.30, 12: 0.15}  # pause between sentences inside a line
SENT_GAP_DEFAULT = 0.12
_PIPER = None


def split_sentences(text):
    return [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x]


def piper_sentence(text):
    """-> float32 mono audio at the voice's sample rate (one sentence), sample rate."""
    global _PIPER
    if _PIPER is None:
        from piper import PiperVoice, SynthesisConfig
        _PIPER = (PiperVoice.load(PIPER_MODEL), SynthesisConfig(length_scale=float(PIPER_PACE)))
    voice, cfg = _PIPER
    chunks = list(voice.synthesize(text, syn_config=cfg))
    return np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32), chunks[0].sample_rate


def make_voice(i):
    """-> (audio @ 44.1k, sentence end times in seconds).  Sentences are synthesised one by one so their
    boundaries are known exactly; chunks inside a sentence are interpolated later."""
    text = " ".join(sp for _, sp in LINES[i])
    gap = SENT_GAP.get(i, SENT_GAP_DEFAULT)
    out = os.path.join(WORK, f"line{i}.wav")
    meta = os.path.join(WORK, f"line{i}.json")
    key = hashlib.md5(f"{text}|{PIPER_MODEL}|{PIPER_PACE}|{VOICE_NAME}|{VOICE_SPEED}|{gap}".encode()).hexdigest()
    ends_raw = None
    if os.path.exists(out) and os.path.exists(meta):
        m = json.load(open(meta))
        if m["key"] == key:
            ends_raw = m["ends"]
    if ends_raw is None:
        if PIPER_MODEL:  # natural neural voice (piper-tts)
            parts, ends, cur, rate = [], [], 0.0, 22050
            for sent in split_sentences(text):
                a, rate = piper_sentence(sent)
                idx = np.where(np.abs(a) > 0.012)[0]
                a = a[idx[0]: idx[-1] + 1]  # trim each sentence so the gap is exactly what we ask for
                parts += [a, np.zeros(int(gap * rate), np.float32)]
                cur += len(a) / rate
                ends.append(cur)
                cur += gap
            raw = os.path.join(WORK, f"line{i}_raw.wav")
            with wave.open(raw, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes((np.concatenate(parts[:-1]) * 32767).astype(np.int16).tobytes())
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", raw, "-af",
                            "aresample=44100,highpass=f=80", "-ac", "1", "-c:a", "pcm_s16le", out], check=True)
            ends_raw = ends
        else:  # robotic fallback: ffmpeg flite, whole line at once (chunks get interpolated)
            tf = os.path.join(WORK, f"line{i}.txt")
            open(tf, "w").write(text)
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                 f"flite=textfile={tf}:voice={VOICE_NAME}", "-af", f"atempo={VOICE_SPEED},aresample=44100,highpass=f=150",
                 "-ac", "1", "-c:a", "pcm_s16le", out], check=True)
            ends_raw = [len(base.read_wav(out)) / SR]
        json.dump({"key": key, "ends": ends_raw}, open(meta, "w"))
    a = base.read_wav(out)
    idx = np.where(np.abs(a) > 0.012)[0]
    lead = idx[0] / SR
    a = a[idx[0]: idx[-1] + 1]
    ends = [max(0.05, e - lead) for e in ends_raw]
    ends[-1] = len(a) / SR
    return a, ends


def pauses(a, min_len=0.08):
    """[(middle, length)] of quiet stretches in a clip."""
    win = int(0.01 * SR)
    n = len(a) // win
    env = np.sqrt((a[: n * win].reshape(n, win) ** 2).mean(1))
    quiet = env < 0.012
    segs, s0 = [], None
    for k, q in enumerate(list(quiet) + [False]):
        if q and s0 is None:
            s0 = k
        if (not q) and s0 is not None:
            if (k - s0) * 0.01 >= min_len:
                segs.append(((s0 + k) / 2 * 0.01, (k - s0) * 0.01))
            s0 = None
    return segs


def chunk_bounds(i, a, ends):
    """Start time of each caption chunk (+ end) relative to the line start."""
    line = LINES[i]
    gap = SENT_GAP.get(i, SENT_GAP_DEFAULT) if len(ends) > 1 else 0.0
    bounds = [0.0] * (len(line) + 1)
    pz = [(m, l) for m, l in pauses(a, 0.05) if l >= 0.06]
    j, s_start = 0, 0.0
    for s, end in enumerate(ends):
        group = []
        while j < len(line):
            group.append(j)
            term = line[j][1].rstrip()[-1] in ".?!"
            j += 1
            if term:
                break
        w = np.array([len(line[g][1].replace(" ", "")) for g in group], float)
        pos = s_start + np.cumsum(w) / w.sum() * (end - s_start)
        prev = s_start
        for g in range(len(group) - 1):  # inside a sentence: snap to the nearest real pause (never reuse one)
            near = [m for m, l in pz if abs(m - pos[g]) < 0.3 and prev + 0.25 < m < end - 0.2]
            prev = min(near, key=lambda m: abs(m - pos[g])) if near else max(pos[g], prev + 0.25)
            bounds[group[g] + 1] = prev
        bounds[group[-1] + 1] = end + gap / 2
        s_start = end + gap
    bounds[-1] = len(a) / SR
    for k in range(1, len(bounds)):
        bounds[k] = max(bounds[k], bounds[k - 1] + 0.12)
    return bounds


def build_timeline():
    global VOICE, LINE_T, CH, EV, TOTAL, GOFF
    VOICE = []
    LINE_T, CH = [], []
    cur = LEAD_IN
    for i in range(len(LINES)):
        a, ends = make_voice(i)
        VOICE.append(a)
        dur = len(a) / SR
        LINE_T.append((cur, cur + dur))
        b = chunk_bounds(i, a, ends)
        CH.append([(cur + b[k], cur + b[k + 1]) for k in range(len(LINES[i]))])
        cur += dur + GAP.get(i, 0.15)
    TOTAL = cur + TAIL

    EV = dict(
        rule=CH[3][1][0], step=LINE_T[7][0] - 0.06, shoot=CH[8][2][0],
        plane=CH[9][0][0], cars=CH[9][1][0], mayor=CH[9][2][0], moon=CH[9][2][0] + 0.85,
        fall=CH[10][0][0] + 0.55, crash=CH[10][1][0], step2=LINE_T[11][0] - 0.05,
    )
    # gravity timeline: (time, is_off)
    GOFF = [(EV["step"], True), (EV["fall"], False), (EV["step2"], True),
            (CH[11][1][0], False), (CH[11][2][0], True), (CH[11][3][0], False)]
    t, state = CH[11][3][0], False
    while t + 0.42 < LINE_T[11][1] + 0.1:  # keep yo-yoing through "Gary thinks it's a game"
        t += 0.42
        state = not state
        GOFF.append((t, state))
    GOFF.append((LINE_T[12][0], False))


def grav_off(t):
    """True while gravity is off."""
    if LINE_T[13][0] <= t < LINE_T[13][1] + 0.3:  # Gary strolls: every step flickers it
        return ((t - LINE_T[13][0]) % BEAT) < BEAT * 0.45
    st = False
    for te, v in GOFF:
        if te <= t:
            st = v
        else:
            break
    return st


# --------------------------------------------------------------------------
# Extra sound effects (the rest come from gravity_off)
# --------------------------------------------------------------------------
def sfx_thud(d=0.3, f=120):
    t = tt(d)
    return np.sin(2 * np.pi * np.cumsum(f * np.exp(-t * 18) + 38) / SR) * np.exp(-t * 14)


def sfx_heartbeat():
    out = np.zeros(int(0.5 * SR))
    mix(out, sfx_thud(0.2, 95), 0.0, 1.0)
    mix(out, sfx_thud(0.2, 80), 0.17, 0.8)
    return out


def sfx_buzz(d=0.5):
    t = tt(d)
    saw = ((t * 140) % 1) * 2 - 1
    gate = (np.sin(2 * np.pi * 14 * t) > -0.3).astype(float)
    return np.tanh(saw * 2.5) * gate * np.minimum(1, t * 80) * np.exp(-t * 3) * 0.6


def sfx_siren(d=1.2, f0=650, f1=1050, rate=2.2):
    t = tt(d)
    f = (f0 + f1) / 2 + (f1 - f0) / 2 * np.sin(2 * np.pi * rate * t)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.minimum(1, t * 20) * np.minimum(1, (d - t) * 20) * 0.4


def sfx_wind(d=2.0, seed=12):
    t = tt(d)
    return lowpass(noise(d, seed), 700) * np.sin(np.pi * t / d) ** 2 * 2.0


def sfx_powerdown(d=0.9):
    t = tt(d)
    return sweep(900, 35, d) * np.exp(-t * 2.2) * 0.8 + lowpass(noise(d, 21), 1200) * np.exp(-t * 6) * 0.5


def sfx_engine(d=1.5, f0=70, f1=340):
    t = tt(d)
    f = f0 * (f1 / f0) ** (t / d)
    ph = 2 * np.pi * np.cumsum(f) / SR
    saw = ((ph / (2 * np.pi)) % 1) * 2 - 1
    return np.tanh(lowpass(saw, 1400) * 2.2) * np.minimum(1, t * 20) * 0.55


def sfx_crash(d=0.8, seed=0):
    t = tt(d)
    n = np.random.default_rng(seed).uniform(-1, 1, len(t))
    clang = sum(np.sin(2 * np.pi * f * t) for f in (310, 523, 811, 1190)) * np.exp(-t * 9) * 0.18
    return np.tanh(lowpass(n, 2400) * np.exp(-t * 10) * 1.6 + clang + sweep(110, 35, d) * np.exp(-t * 6)) * 0.9


def sfx_sparkle():
    out = np.zeros(int(1.0 * SR))
    for k, f in enumerate((2093, 2637, 3136, 4186)):
        mix(out, base.sfx_ding(f, 0.5), k * 0.07, 0.35)
    return out


def sfx_fall_long(d=0.9):
    t = tt(d)
    return sweep(1800, 260, d) * (0.25 + 0.75 * t / d) * 0.6


# --------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------
def build_audio():
    n = int((TOTAL + 0.3) * SR)
    voice = np.zeros(n, np.float32)
    for i, a in enumerate(VOICE):
        mix(voice, a, LINE_T[i][0])
    voice = voice / max(1e-6, np.abs(voice).max()) * 0.92

    # ---- music bed (132bpm, Dm-Bb-F-C) ----
    music = np.zeros(n, np.float32)
    roots = [73.42, 58.27, 87.31, 65.41]
    arp_roots = [293.66, 233.08, 349.23, 261.63]
    arp_int = [[0, 3, 7, 12], [0, 4, 7, 12], [0, 4, 7, 12], [0, 4, 7, 12]]
    k_s, c_s = base.kick(), base.clap()
    nb = int(TOTAL / BEAT) + 4
    for b in range(nb):
        t0 = b * BEAT
        bar, pos = (b // 4) % 4, b % 4
        mix(music, k_s, t0, 0.9)
        if pos in (1, 3):
            mix(music, c_s, t0, 0.6)
        mix(music, base.hat(seed=b), t0 + BEAT * 0.5, 0.35)
        mix(music, base.hat(0.04, seed=b + 100), t0, 0.18)
        mix(music, base.hat(0.04, seed=b + 200), t0 + BEAT * 0.25, 0.12)
        mix(music, base.hat(0.04, seed=b + 300), t0 + BEAT * 0.75, 0.15)
        if pos in (0, 2):
            mix(music, base.bass(roots[bar], 0.5 if pos == 0 else 0.3), t0, 0.8)
        if pos == 3:
            mix(music, base.bass(roots[bar] * 1.5, 0.2), t0 + BEAT * 0.5, 0.6)
        if b >= 6:
            for q in range(2):
                f = arp_roots[bar] * 2 ** (arp_int[bar][(b * 2 + q) % 4] / 12)
                mix(music, base.pluck(f), t0 + q * BEAT * 0.5, 0.16)
    music[: int(0.2 * SR)] *= np.linspace(0, 1, int(0.2 * SR))

    # sidechain duck under the voice
    win = int(0.06 * SR)
    env = np.convolve(np.abs(voice), np.ones(win) / win, mode="same")
    music = music * (1 - 0.62 * np.clip(env / 0.12, 0, 1)) * 0.55

    # gravity off => the beat drops out and a lonely space pad takes over (chops in the yo-yo)
    gate = np.ones(n, np.float32)
    for k, (te, off) in enumerate(GOFF):
        te_end = GOFF[k + 1][0] if k + 1 < len(GOFF) else te
        if off:
            gate[int(te * SR): int(te_end * SR)] = 0.1
    sm = int(0.012 * SR)
    gate = np.convolve(gate, np.ones(sm) / sm, mode="same").astype(np.float32)
    tn = np.arange(n) / SR
    pad = (np.sin(2 * np.pi * 196 * tn) + np.sin(2 * np.pi * 197.2 * tn) + 0.5 * np.sin(2 * np.pi * 392 * tn)) * 0.05
    music = music * gate + pad * (1 - gate) / 0.9
    fo = int(0.9 * SR)
    music[-fo:] *= np.linspace(1, 0, fo)

    # ---- sfx ----
    sfx = np.zeros(n, np.float32)
    L0, L1 = LINE_T[0]
    mix(sfx, base.sfx_glitch(0.55), 0.0, 0.7)
    mix(sfx, base.sfx_riser(L1 - L0 + 0.2), 0.1, 0.45)
    for k in range(5):  # footsteps in the hook
        mix(sfx, sfx_thud(0.25, 100), CH[0][2][0] + 0.1 + k * BEAT, 0.8)
    # 1: banned
    mix(sfx, base.sfx_boom(), CH[1][0][0], 0.9)
    mix(sfx, sfx_buzz(0.55), CH[1][1][0] - 0.05, 0.8)
    # 2: traffic
    for i in (0, 1, 2):
        mix(sfx, base.sfx_whoosh(0.45), CH[2][i][0] - 0.1, 0.55)
    # 3: the rule gets stamped
    mix(sfx, sfx_siren(1.1), CH[3][0][0], 0.35)
    mix(sfx, base.sfx_boom(0.9), EV["rule"], 1.0)
    mix(sfx, sfx_crash(0.5, 3), EV["rule"], 0.4)
    # 4: dusty
    mix(sfx, sfx_wind(LINE_T[4][1] - LINE_T[4][0] + 0.3), LINE_T[4][0] - 0.1, 0.6)
    mix(sfx, base.sfx_boom(0.8), CH[4][1][0], 0.7)
    # 5: Gary
    mix(sfx, base.sfx_whoosh(0.3), LINE_T[5][0] - 0.1, 0.5)
    mix(sfx, base.sfx_pop(1100), CH[5][1][0] + 0.02, 0.7)
    mix(sfx, sfx_sparkle(), CH[5][2][0] + 0.3, 0.7)
    # 6: tension -> step
    for k in range(5):
        mix(sfx, sfx_heartbeat(), LINE_T[6][0] + 0.2 + k * 0.62, 0.55 + 0.12 * k)
    mix(sfx, base.sfx_whoosh(0.25), CH[6][0][0] + 0.15, 0.5)
    mix(sfx, base.sfx_whoosh(0.25), CH[6][1][0] + 0.15, 0.5)
    mix(sfx, base.sfx_riser(CH[6][2][1] - CH[6][2][0] + 0.1), CH[6][2][0] - 0.05, 0.55)
    # 7: gravity off
    mix(sfx, sfx_thud(0.5, 140), EV["step"], 1.0)
    mix(sfx, sfx_powerdown(1.4), EV["step"] + 0.02, 0.9)
    mix(sfx, base.sfx_boom(), EV["step"], 0.8)
    # 8: physics
    mix(sfx, sfx_engine(LINE_T[8][1] - LINE_T[8][0] + 0.2, 70, 380), LINE_T[8][0], 0.4)
    mix(sfx, base.sfx_ding(), CH[8][1][0], 0.6)
    mix(sfx, base.sfx_riser(0.7), EV["shoot"] - 0.6, 0.5)
    mix(sfx, base.sfx_whoosh(0.6), EV["shoot"], 0.9)
    mix(sfx, base.sfx_boom(0.9), EV["shoot"], 0.7)
    # 9: launches + moon
    mix(sfx, base.sfx_whoosh(0.5), EV["plane"] - 0.05, 0.8)
    mix(sfx, base.sfx_whoosh(0.5), EV["cars"] - 0.05, 0.8)
    mix(sfx, base.sfx_whoosh(0.5), EV["mayor"] - 0.05, 0.8)
    mix(sfx, base.sfx_explosion(1.4), EV["moon"], 0.9)
    mix(sfx, base.sfx_boing(), EV["moon"] + 0.1, 0.6)
    # 10: gravity returns
    mix(sfx, sfx_fall_long(EV["fall"] - CH[10][0][0] + 0.4), CH[10][0][0], 0.7)
    for k, hit in enumerate(sorted(h for _, _, _, h in fall_objects())):
        mix(sfx, sfx_crash(0.7, k), hit, 0.45)
    mix(sfx, base.sfx_explosion(1.4), EV["fall"] + 0.3, 0.9)
    mix(sfx, base.sfx_wah(), CH[10][1][0] + 0.3, 0.45)
    mix(sfx, sfx_heartbeat(), CH[10][2][0] + 0.2, 0.8)
    mix(sfx, sfx_thud(0.4, 130), EV["step2"], 0.9)
    # 11: yo-yo
    for te, off in GOFF:
        if CH[11][0][0] - 0.1 <= te <= LINE_T[11][1] + 0.2:
            mix(sfx, sfx_powerdown(0.35) if off else sfx_crash(0.3, int(te * 7)), te, 0.8 if off else 0.5)
            mix(sfx, base.sfx_pop(700 if off else 400), te, 0.5)
    mix(sfx, base.sfx_boing(), CH[11][4][0] + 0.1, 0.5)
    # 12: arrest
    mix(sfx, sfx_siren(LINE_T[12][1] - LINE_T[12][0] + 0.3, 700, 1100, 2.6), LINE_T[12][0] - 0.1, 0.3)
    mix(sfx, base.sfx_boom(0.6), CH[12][0][0], 0.7)
    mix(sfx, base.sfx_beep(900, 0.2), CH[12][1][0] + 0.9, 0.4)
    mix(sfx, base.sfx_wah(), CH[12][2][0] + 0.2, 0.55)
    # 13: Gary wins
    mix(sfx, base.sfx_whoosh(0.4), LINE_T[13][0] - 0.1, 0.5)
    mix(sfx, sfx_sparkle(), CH[13][0][0] + 0.9, 0.8)
    for k, f in enumerate((523, 659, 784, 1047)):  # little fanfare
        mix(sfx, base.pluck(f, 0.4), CH[13][0][0] + 0.9 + k * 0.11, 0.55)
    for k in range(int((LINE_T[13][1] - CH[13][1][0]) / BEAT)):
        mix(sfx, sfx_thud(0.2, 110), CH[13][1][0] + k * BEAT, 0.5)
    # 14: CTA
    mix(sfx, base.sfx_whoosh(0.35), LINE_T[14][0] - 0.1, 0.55)
    mix(sfx, base.sfx_ding(1568), CH[14][0][0] + 0.9, 0.7)
    mix(sfx, base.sfx_ding(2093, 0.8), CH[14][0][0] + 1.05, 0.5)

    mixd = voice + music + sfx * 0.9
    mixd = np.tanh(mixd * 1.1) / np.tanh(1.1)
    mixd = mixd / np.abs(mixd).max() * 0.92
    path = os.path.join(WORK, "mix.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.stack([mixd, mixd], 1) * 32767).astype(np.int16).tobytes())
    return path


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------
GROUND = 1090
PLANES = {"✈️", "🛩️"}


@lru_cache(maxsize=512)
def esp(ch, size, flip=False):
    spr = emo(ch, int(size))
    return spr.transpose(Image.FLIP_LEFT_RIGHT) if flip else spr


@lru_cache(maxsize=512)
def vsprite(ch, size, d=1):
    """Vehicle sprite facing right (d=1) or left (d=-1); planes are levelled out."""
    spr = emo(ch, int(size))
    if ch in PLANES:
        spr = spr.rotate(-45, expand=True, resample=Image.BICUBIC)  # nose NE -> E
    if d < 0:
        spr = spr.transpose(Image.FLIP_LEFT_RIGHT)
    return spr


@lru_cache(maxsize=64)
def shadow_sprite(ch, size):
    spr = esp(ch, size)
    blk = Image.new("RGBA", spr.size, (8, 8, 22, 255))
    blk.putalpha(spr.getchannel("A"))
    return blk


@lru_cache(maxsize=16)
def skyline_img(ground, seed, body, win, hmin, hmax, win_p):
    rng = random.Random(seed)
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = -20
    while x < W:
        bw, bh = rng.randint(90, 190), rng.randint(hmin, hmax)
        d.rectangle([x, ground - bh, x + bw, ground + 4], fill=body)
        if rng.random() < 0.4:
            d.rectangle([x + bw // 2 - 6, ground - bh - 60, x + bw // 2 + 6, ground - bh], fill=body)
        for wy in range(ground - bh + 24, ground - 30, 44):
            for wx in range(x + 16, x + bw - 24, 36):
                if rng.random() < win_p:
                    d.rectangle([wx, wy, wx + 16, wy + 22], fill=win)
        x += bw + rng.randint(-10, 14)
    return im


def town(c, ground=GROUND, street=True, dusty=False):
    back = skyline_img(ground, 3, (40, 38, 92, 255), (255, 214, 120, 255), 300, 720, 0.35)
    front = skyline_img(ground, 11, (22, 20, 58, 255), (255, 232, 140, 255), 170, 420, 0.5)
    c.paste(back, (0, 0), back)
    c.paste(front, (0, 0), front)
    if street:
        d = ImageDraw.Draw(c)
        top = (130, 120, 100) if dusty else (140, 142, 158)
        mid = (96, 88, 72) if dusty else (88, 90, 104)
        d.rectangle([0, ground, W, H], fill=(44, 42, 54))
        d.rectangle([0, ground, W, ground + 300], fill=mid)
        d.rectangle([0, ground, W, ground + 16], fill=top)
        for x in range(0, W + 180, 180):
            d.line([x, ground + 16, x - 40, ground + 300], fill=(60, 58, 70), width=5)


def make_traffic(seed, n, lanes, kinds, sizes, speeds):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        out.append((rng.choice(kinds), rng.choice(lanes) + rng.randint(-30, 30), rng.randint(*sizes),
                    rng.uniform(*speeds), rng.uniform(0, W + 500), rng.choice((1, -1))))
    return out


CARS = ["🚗", "🚕", "🚙", "🚌", "🚓", "🚑", "🚒"]
SKY_CARS = make_traffic(4, 11, [330, 480, 640, 800, 930], CARS + ["🚁"], (120, 190), (90, 190))
SKY_PLANES = make_traffic(8, 5, [380, 560, 760, 900], ["✈️", "🛩️"], (190, 290), (260, 420))
SKY_SMALL = make_traffic(2, 9, [560, 680, 800, 900, 980], CARS, (90, 120), (60, 140))


def fly_traffic(c, t, specs, ghost=False):
    d = ImageDraw.Draw(c)
    span = W + 500
    for ch, lane, size, speed, x0, dr in specs:
        x = (x0 + dr * speed * t) % span - 250
        y = lane + 14 * math.sin(t * 2.3 + x0)
        d.line([x - dr * size * 0.5, y + 6, x - dr * (size * 0.5 + 90), y + 6], fill=(220, 240, 255), width=5)
        place(c, vsprite(ch, size, dr), x, y)


def bubble(c, x, y, w, h, tail_to, fill=(255, 255, 255), outline=(20, 20, 30)):
    d = ImageDraw.Draw(c)
    d.rounded_rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], radius=44, fill=fill, outline=outline, width=8)
    tx, ty = tail_to
    bx = clamp(tx, x - w / 2 + 70, x + w / 2 - 70)
    edge = y - h / 2 if ty < y else y + h / 2  # tail leaves from the top or the bottom edge
    sgn = 1 if ty < y else -1
    tri = [(bx - 32, edge + sgn * 4), (tx, ty), (bx + 32, edge + sgn * 4)]
    d.polygon(tri, fill=fill)
    d.line([tri[0], tri[1], tri[2]], fill=outline, width=8)
    d.rectangle([bx - 26, edge - 10 if sgn < 0 else edge - 2, bx + 26, edge + 2 if sgn < 0 else edge + 10], fill=fill)  # hide the seam


@lru_cache(maxsize=8)
def no_sign_parts(r):
    pad = 24
    sz = 2 * r + 2 * pad
    cx = cy = r + pad
    back = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    ImageDraw.Draw(back).ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 255, 255, 240))
    front = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(front)
    wd = int(r * 0.17)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(235, 25, 45, 255), width=wd)
    d.line([cx - r * 0.7, cy - r * 0.7, cx + r * 0.7, cy + r * 0.7], fill=(235, 25, 45, 255), width=wd)
    return back, front


def reticle(c, x, y, t, r=110):
    d = ImageDraw.Draw(c)
    k = 0.5 + 0.5 * math.sin(t * 16)
    col = mix_col((255, 255, 255), RED, k)
    d.ellipse([x - r * 1.6, y - r * 0.4, x + r * 1.6, y + r * 0.4], outline=col, width=8)
    d.ellipse([x - r * 0.8, y - r * 0.2, x + r * 0.8, y + r * 0.2], outline=col, width=6)


def shock_ring(c, x, y, q, maxr=1400, width=10, col=(255, 255, 255)):
    if q < 0:
        return
    r = q * maxr
    d = ImageDraw.Draw(c)
    d.ellipse([x - r, y - r * 0.28, x + r, y + r * 0.28], outline=col, width=max(2, int(width * (1 - clamp(q)))))


# --------------------------------------------------------------------------
# Scenes.  S has: t, line, lt (time since line start), p (0..1 line progress),
# ci (chunk idx), cp (chunk progress), st (time since scene start)
# --------------------------------------------------------------------------
def sc_hook(c, S):
    t = S.t
    town(c)
    fly_traffic(c, t, SKY_CARS[:7])
    j = 6 if int(t * 12) % 3 == 0 else 0
    for dx, col in ((-j, (0, 255, 255)), (j, (255, 0, 120)), (0, YELLOW)):
        place(c, text_sprite("HOVERVILLE", 126, col, 12 if col == YELLOW else 0), 540 + dx, 270)
    place(c, text_sprite("POP. 8,402", 54, (255, 255, 255), 8), 540, 380)
    floaters = [("☕", 150, 250, 780), ("🍕", 150, 860, 700), ("📱", 130, 800, 900), ("🐕", 160, 200, 940)]
    if S.ci >= 1:
        t0 = CH[0][1][0]
        for k, (e, sz, x, y) in enumerate(floaters):
            sc = out_back((t - t0 - 0.12 * k) / 0.3)
            if sc > 0.05:
                place(c, esp(e, int(sz * sc)), x + 25 * math.sin(t * 1.4 + k), y - 40 * (t - t0) + 20 * math.sin(t * 2 + k),
                      angle=(t - t0) * 30 * (1 if k % 2 else -1))
    if S.ci == 2:
        q = t - CH[0][2][0]
        for k in range(5):
            shock_ring(c, 540, GROUND + 30, ((q - 0.1 - k * BEAT) / 0.7), 900)
        step = (q % BEAT) / BEAT
        place(c, esp("🚶", 330), 540, GROUND - 165 - 22 * abs(math.sin(math.pi * step)), scale=out_back(q / 0.25))


def sc_nowalk(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    k = out_back((t - CH[1][0][0]) / 0.25)
    back, front = no_sign_parts(330)
    pulse = 1 + 0.025 * math.sin(t * 10)
    place(c, back, 540, 640, k * pulse)
    place(c, esp("🚶", 330), 540, 640, k * pulse)
    place(c, front, 540, 640, k * pulse)
    if S.ci >= 1:
        kk = out_back((t - CH[1][1][0]) / 0.25)
        rounded_label(c, "FINE: $5,000,000", 540, 1060, 76, (255, 255, 255), (20, 20, 30), 0, 50, scale=max(0.01, kk), angle=-4)


def sc_traffic(c, S):
    t = S.t
    town(c)
    fly_traffic(c, t, SKY_CARS)
    if S.ci >= 1:
        k = clamp((t - CH[2][1][0]) / 0.5)
        fly_traffic(c, t, [(ch, lane, int(sz * k) + 1, sp, x0 - 400 * (1 - k), dr) for ch, lane, sz, sp, x0, dr in SKY_PLANES])
    if S.ci == 2:
        t0 = CH[2][2][0]
        rows = [("🚌", "SCHOOL", "🏫", 470), ("✈️", "BATHROOM", "🚽", 700), ("🚁", "WORK", "💼", 930)]
        d = ImageDraw.Draw(c)
        d.rectangle([0, 330, W, 1060], fill=(10, 14, 40))
        for k, (veh, lab, ico, y) in enumerate(rows):
            sc = out_back((t - t0 - 0.28 * k) / 0.28)
            if sc <= 0.02:
                continue
            place(c, vsprite(veh, 210, 1), 230, y, sc)
            place(c, text_sprite("→", 110, (255, 255, 255), 10), 440, y, sc)
            place(c, esp(ico, 140), 560, y, sc)
            place(c, text_sprite(lab, 58, YELLOW, 8), 850, y, sc)


def sc_rule(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, street=True)
    # sign post + board
    k = out_back((t - CH[3][0][0] + 0.05) / 0.3)
    d.rectangle([500, 760, 580, GROUND + 80], fill=(110, 72, 40), outline=(40, 26, 14), width=6)
    bw, bh, by = 860 * clamp(k), 520, 480
    if bw > 10:
        d.rounded_rectangle([540 - bw / 2, by - bh / 2, 540 + bw / 2, by + bh / 2], radius=36, fill=(246, 246, 240),
                            outline=(28, 28, 36), width=14)
        d.rounded_rectangle([540 - bw / 2 + 14, by - bh / 2 + 14, 540 + bw / 2 - 14, by - bh / 2 + 130], radius=24, fill=(220, 30, 50))
    if k > 0.95:
        place(c, text_sprite("THE ONE RULE", 92, (255, 255, 255), 0), 540, by - bh / 2 + 72)
        if S.ci >= 1:
            q = t - EV["rule"]
            sc = 1 + 2.2 * (1 - out_cubic(q / 0.18)) if q < 0.18 else 1.0
            place(c, text_sprite("NEVER\nWALK", 150, (225, 30, 50), 0), 540, by + 70, sc, angle=-5)
            place(c, esp("🚶", 150), 190, by + 70, sc)
            place(c, esp("🚶", 150), 890, by + 70, sc)
            place(c, no_sign_parts(75)[1], 190, by + 70, sc)
            place(c, no_sign_parts(75)[1], 890, by + 70, sc)
    # flashing sirens
    flash = int(t * 6) % 2
    place(c, esp("🚨", 150), 110, 250, angle=8 if flash else -8)
    place(c, esp("🚨", 150), 970, 250, angle=-8 if flash else 8)


TUMBLE = [(0.0, 1020, 140), (1.6, 1160, 100), (3.1, 940, 120)]


def sc_sidewalk(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, dusty=True)
    rng = random.Random(6)
    for _ in range(14):  # weeds in the cracks
        place(c, esp("🌿", rng.randint(60, 110)), rng.randint(40, 1040), GROUND + 28 + rng.randint(0, 60))
    for k, (off, y, sz) in enumerate(TUMBLE):  # tumbleweeds
        x = ((t - off) * 260) % (W + 400) - 200
        place(c, esp("🍂", sz), x, y + 12 * abs(math.sin(t * 4 + k)), angle=-t * 260)
    place(c, esp("🕸️", 230), 90, 520)
    place(c, esp("🕸️", 230), 990, 520)
    # LED counter
    d.rounded_rectangle([110, 330, 970, 730], radius=36, fill=(12, 12, 20), outline=(90, 90, 110), width=12)
    place(c, text_sprite("DAYS SINCE LAST STEP", 58, (255, 255, 255), 0), 540, 395)
    q = clamp((S.t - LINE_T[4][0]) / (CH[4][0][1] - LINE_T[4][0]))
    days = int(10950 * out_cubic(q))
    blink = 1 if (S.ci == 0 or int(t * 3) % 2 == 0) else 0
    place(c, text_sprite(f"{days:,}", 190, (255, 60, 50) if blink else (110, 30, 30), 0), 540, 560)
    if S.ci >= 1:
        z = out_back((t - CH[4][1][0]) / 0.25)
        place(c, text_sprite("0 STEPS", 124, RED, 14), 540, 880, z, angle=-5)
        place(c, esp("👣", 110), 110, 880, z)
        place(c, esp("👣", 110), 970, 880, z)


def sc_gary(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, dusty=True)
    gx, gy, gs = 330, GROUND - 235, 470
    ci = S.ci
    if ci == 0:
        wob = math.sin(t * 7) * 3
        place(c, shadow_sprite("🧍", gs), gx + wob, gy)
        place(c, text_sprite("?", 240, YELLOW, 18), gx, gy - 340, 1 + 0.08 * math.sin(t * 9), angle=math.sin(t * 5) * 8)
    else:
        k = out_back((t - CH[5][1][0]) / 0.3) if ci == 1 else 1
        place(c, esp("🧍", gs), gx, gy)
        if k > 0.02:
            rounded_label(c, "GARY", gx, gy - 330, 90, (255, 255, 255), (36, 90, 230), 0, 56, scale=k, angle=-4)
            if ci == 1:
                place(c, esp("😐", 110 * k), gx, gy - 220, 1)
    if ci == 2:
        t0 = CH[5][2][0]
        k = out_back((t - t0) / 0.3)
        place(c, esp("📬", 330), 850, GROUND - 150, k)
        place(c, esp("✨", 120), 700, GROUND - 330 + 12 * math.sin(t * 6), k, angle=t * 60)
        place(c, esp("✨", 90), 980, GROUND - 330 + 12 * math.cos(t * 6), k, angle=-t * 60)
        for (bx, by, r) in ((470, 640, 16), (530, 580, 26)):
            d.ellipse([bx - r, by - r, bx + r, by + r], fill=(255, 255, 255))
        d.ellipse([600, 270, 930, 530], fill=(255, 255, 255))
        d.ellipse([570, 340, 770, 560], fill=(255, 255, 255))
        place(c, esp("✉️", 150), 765, 405, angle=math.sin(t * 5) * 8)


def sc_step(c, S):
    t = S.t
    town(c, dusty=True)
    # tiny worried faces in hovering cars
    fly_traffic(c, t * 0.12, SKY_SMALL)
    rng = random.Random(13)
    for k in range(9):
        place(c, esp("😨", 80), 90 + rng.random() * 900 + 8 * math.sin(t * 6 + k), 300 + rng.random() * 330 + 6 * math.cos(t * 5 + k))
    gx, gs = 540, 520
    gy = GROUND - gs / 2 + 12
    if S.ci == 0:
        eye = -1
    elif S.ci == 1:
        eye = 1
    else:
        eye = 0
    if S.ci < 2:
        place(c, esp("🧍", gs), gx, gy)
        k = out_back(S.cp / 0.3)
        sx = gx + eye * 140 * (1 - 0.0)
        place(c, esp("👀", 140), sx, gy - gs / 2 - 70, k)
    else:
        q = S.cp
        place(c, esp("🚶", gs), gx + 4 * math.sin(t * 40) * q, gy, angle=-4 * q)
        reticle(c, gx + 120, GROUND + 40, t)
        place(c, text_sprite("ONE STEP", 100, (255, 255, 255), 10), 540, 500, 1 + 0.25 * q ** 3)


@lru_cache(maxsize=1)
def off_items():
    rng = random.Random(21)
    items = ["🐕", "🍕", "☕", "📱", "🪴", "🎒", "🏀", "🪑", "🧸", "📦", "🐈", "🍔"]
    return [(rng.choice(items), rng.randint(90, 170), rng.randint(70, 1010), GROUND - rng.randint(30, 160), rng.uniform(70, 230),
             rng.uniform(-90, 90)) for _ in range(16)]


def sc_off(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    q = t - EV["step"]
    town(c, dusty=True)
    # the cars up top start to shake / drift as their engines rev
    fly_traffic(c, t * 0.3, SKY_CARS[:6])
    # gary frozen mid-step, starting to float
    place(c, esp("🚶", 430), 540, GROUND - 215 - 18 * clamp(q) ** 2 * 6, angle=-3 * q)
    for k in range(4):
        shock_ring(c, 540, GROUND + 30, (q - k * 0.12) / 1.3, 1500, 12, (255, 255, 255))
    for e, sz, x, y, vy, rot in off_items():
        qq = max(0.0, q - 0.05)
        place(c, esp(e, sz), x + 12 * math.sin(t * 2 + x), y - vy * qq * 1.6 - 40 * qq ** 2, angle=rot * qq)
    # callback sign
    d.rounded_rectangle([140, 300, 940, 560], radius=34, fill=(12, 12, 20), outline=(90, 90, 110), width=12)
    place(c, text_sprite("DAYS SINCE LAST STEP", 52, (255, 255, 255), 0), 540, 360)
    place(c, text_sprite("0", 190, (255, 60, 50), 0), 540, 480, 1 + 0.07 * math.sin(t * 12))
    if S.ci == 1:
        k = out_back((t - CH[7][1][0]) / 0.2)
        place(c, text_sprite("OFF", 380, YELLOW, 26), 540, 880, k, angle=-6)


def sc_physics(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    cx, cy = 540, 700
    shoot = EV["shoot"]
    if t < shoot:
        bob = 10 * math.sin(t * 4)
        jit = 0.0
        if S.ci == 2:
            jit = 5 * math.sin(t * 60)
        place(c, esp("🚗", 440), cx + jit, cy + bob)
        # force diagram
        eng = 220
        grav = 220
        if S.ci >= 1:
            k = clamp((t - CH[8][1][0]) / 0.5)
            grav = 220 * (1 - out_cubic(k))
        arrow(d, cx, cy - 180 + bob, cx, cy - 180 - eng + bob, GREEN, w=30, head=80)
        place(c, text_sprite("ENGINE", 66, GREEN, 9), cx + 250, cy - 300)
        if grav > 24:
            arrow(d, cx, cy + 150 + bob, cx, cy + 150 + grav + bob, RED, w=30, head=80)
            place(c, text_sprite("GRAVITY", 66, RED, 9), cx + 250, cy + 300)
        else:
            place(c, text_sprite("GRAVITY: 0", 78, YELLOW, 10), cx, cy + 300, 1 + 0.06 * math.sin(t * 12))
        if S.ci == 2:
            place(c, text_sprite("NOTHING TO FIGHT", 54, (255, 255, 255), 8), cx, cy + 430)
    else:
        q = t - shoot
        y = cy - 3200 * q ** 2 - 40 * q
        ang = 90 * out_cubic(q / 0.18)
        place(c, esp("🔥", 260), cx, y + 250, angle=0)
        place(c, esp("🚗", 440), cx, y, angle=ang)
        rng = random.Random(3)
        for _ in range(16):
            lx = rng.randint(60, 1020)
            ly = (rng.randint(0, H) + q * 3600 * rng.uniform(0.6, 1.4)) % H
            d.line([lx, ly, lx, ly + 190 * q + 20], fill=(255, 255, 255), width=5)


def sc_launch(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    rng = random.Random(17)
    # moon looms at the top
    ms = 520 + 160 * clamp((t - EV["shoot"]) / 3.0)
    place(c, esp("🌙", int(ms)), 800, 380)
    sat = ((t * 140) % (W + 400)) - 200
    place(c, esp("🛰️", 150), sat, 760, angle=-t * 40)
    pl, ca, ma = EV["plane"], EV["cars"], EV["mayor"]
    # planes
    for k in range(6):
        q = t - pl - 0.07 * k
        if q > 0:
            x = 120 + 150 * k
            place(c, esp("✈️", 220), x + 30 * q, H + 150 - 3200 * q ** 1.7, angle=0)
    # cars
    for k in range(12):
        q = t - ca - 0.05 * k
        if q > 0:
            x = 90 + (k * 83) % 900
            y = H + 150 - 3000 * q ** 1.7
            place(c, esp("🔥", 90), x, y + 80)
            place(c, vsprite(CARS[k % len(CARS)], 170, 1), x, y, angle=90)
    # mayor
    q = t - ma
    if q > 0:
        hit = EV["moon"] - ma
        if q < hit:
            u = q / hit
            x, y = 540 + 250 * u, H + 100 - (H + 100 - 440) * (u ** 1.4)
            place(c, esp("🔥", 160), x - 50 * u, y + 160, angle=0)
            place(c, vsprite("🚗", 300, 1), x, y, angle=70)
            rounded_label(c, "MAYOR", x - 190, y + 10, 52, (255, 255, 255), (36, 90, 230), 0, 36, angle=8)
        else:
            qq = q - hit
            place(c, esp("💥", int(620 * out_back(qq / 0.3) + 10)), 790, 440, alpha=1 - clamp((qq - 0.5) / 0.7))
            place(c, vsprite("🚗", 300, 1), 790 + 200 * qq, 440 + 900 * qq ** 2 - 200 * qq, angle=70 - 700 * qq)
            place(c, esp("😵", 90), 790 + 200 * qq, 440 + 900 * qq ** 2 - 200 * qq)
    if t >= EV["shoot"]:
        alt = int(((t - EV["shoot"]) ** 1.5) * 4000)
        rounded_label(c, f"ALTITUDE: {alt:,} m", 540, 290, 54, (255, 255, 255), (20, 20, 30), 0, 40)
    if S.ci == 2 and q > 0 and q < hit:
        place(c, text_sprite("AAAAAAH", 90, (255, 255, 255), 10), 330, 760 + 10 * math.sin(t * 30), angle=-8)


@lru_cache(maxsize=1)
def fall_objects():
    """(emoji, size, x, hit_time) -- wreckage that rains down when gravity returns."""
    rng = random.Random(5)
    kinds = CARS + ["🚁", "✈️", "🛩️", "🚌", "🚗", "🚕", "✈️", "🚙"]
    return [(rng.choice(kinds), rng.randint(150, 250), rng.randint(90, 990), EV["fall"] + 0.4 + 0.12 * k + rng.random() * 0.25)
            for k in range(14)]


def sc_fall(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, dusty=True)
    objs = fall_objects()
    fall = EV["fall"]
    # objects: hang in the air, then drop
    for k, (e, sz, x, hit) in enumerate(objs):
        y_hang = 200 + (k * 53) % 560
        y_land = GROUND + 60 - sz * 0.15 - (k % 3) * 18
        sp = vsprite(e, sz, 1 if k % 2 else -1)
        if t < fall:
            y = y_hang + 12 * math.sin(t * 2 + k)
            ang = 14 * math.sin(t + k)
            place(c, sp, x, y, angle=ang)
        elif t < hit:
            u = (t - fall) / (hit - fall)
            y = y_hang + (y_land - y_hang) * u * u
            place(c, sp, x, y, angle=ang_fall(k) * u)
        else:
            q = t - hit
            bounce = 26 * abs(math.sin(q * 11)) * math.exp(-q * 4)
            place(c, sp, x, y_land - bounce, angle=ang_fall(k))
            if q < 0.55:
                place(c, esp("💥", int(260 * out_back(q / 0.18) + 10)), x, y_land - 30, alpha=1 - clamp((q - 0.25) / 0.3))
            elif q < 1.4:
                place(c, esp("💨", 150), x - 90 * (q - 0.55), y_land - 60, alpha=1 - clamp((q - 0.55) / 0.8))
    # Gary stands there in the middle of the carnage
    gx, gs = 540, 400
    if S.ci < 2:
        place(c, esp("🧍", gs), gx, GROUND - gs / 2 + 18)
        if t > fall + 0.2:
            place(c, esp("😬", 100), gx, GROUND - gs - 10, 1)
    else:
        q = S.cp
        place(c, esp("🚶", gs), gx + 3 * math.sin(t * 40) * q, GROUND - gs / 2 + 18, angle=-3 * q)
        reticle(c, gx + 100, GROUND + 50, t)
    if S.ci == 1:
        k = out_back((t - CH[10][1][0]) / 0.2)
        place(c, text_sprite("EVERYONE\nFELL", 150, (255, 255, 255), 16), 540, 520, k, angle=-5)
    if t < fall:
        place(c, text_sprite("...", 140, (255, 255, 255), 14), 540, 500 + 10 * math.sin(t * 14))


def ang_fall(k):
    return ((k * 97) % 160) - 80 + (180 if k % 4 == 0 else 0)


@lru_cache(maxsize=1)
def yoyo_setup():
    rng = random.Random(9)
    kinds = ["🚗", "🚕", "🚙", "🚓", "🚌", "🚑", "✈️", "🛩️", "🚁", "🚒", "🚗", "🚕"]
    return [(k, 80 + (k * 86) % 920, rng.randint(150, 230), rng.uniform(3200, 5200), rng.randint(0, 1)) for k in range(len(kinds))], kinds


def yoyo_heights(t):
    """Closed-loop sim of how high (px) every vehicle is at time t."""
    meta, _ = yoyo_setup()
    t0 = LINE_T[11][0] - 0.05
    n = len(meta)
    y = np.zeros(n)
    v = np.zeros(n)
    up = np.array([m[3] for m in meta])
    dt = 1 / 240
    tc = t0
    while tc < t:
        off = grav_off(tc)
        a = up if off else np.full(n, -2800.0)
        v = v + a * dt
        y = y + v * dt
        hit = y < 0
        y[hit] = 0
        v[hit] = np.where(v[hit] < -300, -v[hit] * 0.3, 0)
        y = np.minimum(y, 640)  # stay under the status pill
        tc += dt
    return y


def sc_yoyo(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    off = grav_off(t)
    town(c, dusty=True)
    meta, kinds = yoyo_setup()
    hs = yoyo_heights(t)
    for (k, x, sz, _, flip), h in zip(meta, hs):
        sp = vsprite(kinds[k], sz, 1 if flip else -1)
        place(c, sp, x, GROUND + 40 - sz * 0.2 - h, angle=12 * math.sin(h * 0.01 + k) + (4 if k % 2 else -4))
    # Gary dancing like it's a rave
    bounce = 30 * abs(math.sin(t * 9))
    place(c, esp("🕺", 440), 540, GROUND - 190 - (0 if not off else 50) - bounce, angle=math.sin(t * 9) * 6)
    word = "OFF" if off else "ON"
    # word slams on each toggle
    last = max([te for te, _ in GOFF if te <= t] or [0])
    k = out_back((t - last) / 0.16)
    if S.ci < 4:
        place(c, text_sprite(word, 440, YELLOW if off else (255, 255, 255), 30), 540, 520, max(0.01, k), angle=-6 if off else 6)
    else:
        place(c, text_sprite("GAME", 200, YELLOW, 20), 540, 520, 1 + 0.05 * math.sin(t * 10), angle=-5)
        place(c, esp("🎮", 200), 800, 700, angle=math.sin(t * 8) * 10)


def sc_arrest(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, dusty=True)
    # cops hovering with sirens
    cols = [(255, 40, 40), (40, 100, 255)]
    for k, (x, y) in enumerate([(230, 400), (540, 330), (850, 400)]):
        yb = y + 12 * math.sin(t * 3 + k)
        flash = (int(t * 8) + k) % 2
        d.ellipse([x - 125, yb - 125, x + 125, yb + 125], fill=mix_col((20, 10, 30), cols[flash], 0.35))
        place(c, vsprite("🚓", 200, 1 if k != 1 else -1), x, yb)
        place(c, esp("🚨", 66), x, yb - 88, angle=(15 if flash else -15))
    # wrecked mayor car + mayor
    place(c, vsprite("🚗", 230, 1), 220, GROUND + 10, angle=170)
    place(c, esp("💨", 120), 140, GROUND - 120 - 20 * math.sin(t * 3))
    place(c, esp("🤕", 150), 290, GROUND - 70 + 4 * math.sin(t * 12))
    # gary, chilling (sunglasses on for the last beat)
    gs, gx = 340, 760
    gy = GROUND - gs / 2 + 10
    place(c, esp("🧍", gs), gx, gy)
    if S.ci >= 2:
        k = out_back((t - CH[12][2][0]) / 0.25)
        place(c, esp("😎", int(100 * k) + 2), gx, gy - gs / 2 + 52)
    # speech bubbles
    if S.ci == 0:
        k = out_back((t - CH[12][0][0]) / 0.2)
        bubble(c, 340, 690, 580, 190, (290, GROUND - 190))
        place(c, text_sprite("ARREST HIM!", 70, (200, 20, 40), 0), 340, 690, max(0.01, k), angle=math.sin(t * 30) * 2)
    elif S.ci == 1:
        k = out_back((t - CH[12][1][0]) / 0.25)
        bubble(c, 540, 650, 820, 200, (540, 480))
        place(c, esp("🚶", 150), 290, 650, k)
        place(c, no_sign_parts(75)[1], 290, 650, k)
        place(c, text_sprite("= WALKING", 90, (20, 20, 30), 0), 650, 650, k)
        place(c, esp("😰", 100), 540, 250 + 6 * math.sin(t * 20), k)
    else:
        k = out_back((t - CH[12][2][0]) / 0.25)
        bubble(c, 540, 650, 600, 190, (540, 480))
        place(c, text_sprite("...", 150, (20, 20, 30), 0), 540, 660, max(0.01, k))
        place(c, esp("😰", 100), 540, 250 + 6 * math.sin(t * 20))


def sc_mayor(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, dusty=False)
    ph = ((t - LINE_T[13][0]) % BEAT) / BEAT
    lift = math.sin(math.pi * min(1, ph / 0.45)) if ph < 0.45 else 0.0
    # red carpet
    d.polygon([(380, GROUND + 20), (700, GROUND + 20), (900, H), (180, H)], fill=(200, 24, 44))
    for yy in range(GROUND + 60, H, 110):
        d.line([(300, yy), (780, yy)], fill=(230, 60, 80), width=5)
    # crowd in hovering cars, bobbing with every step
    specs = [("🚗", 130, 520), ("🚕", 330, 500), ("🚁", 540, 480), ("🚌", 750, 500), ("🚙", 950, 520), ("🚑", 170, 720), ("🚓", 910, 720)]
    faces = ["😭", "🙏", "😍", "😭", "🥹", "🙏", "😭"]
    for k, ((e, x, y), f) in enumerate(zip(specs, faces)):
        yy = y - 40 * lift - 8 * math.sin(t * 2 + k)
        place(c, vsprite(e, 170, 1 if k % 2 else -1), x, yy)
        place(c, esp(f, 76), x, yy - 98)
    # Gary struts
    gs = 440
    gx, gy = 540, GROUND - gs / 2 + 40 - 24 * lift
    place(c, esp("🚶", gs), gx, gy, angle=-4 * (1 if ph < 0.5 else -1))
    place(c, esp("👑", 160), gx - 8, gy - gs / 2 - 20 + 4 * math.sin(t * 6), angle=-8)
    # banner
    k = out_back((t - CH[13][0][0] - 0.1) / 0.3)
    rounded_label(c, "MAYOR GARY", 540, 320, 104, (255, 255, 255), (36, 90, 230), 0, 70, scale=max(0.01, k) * (1 + 0.03 * math.sin(t * 8)), angle=-3)
    rng = random.Random(14)
    for i in range(34):  # confetti
        x = rng.randint(30, 1050)
        y = ((t * rng.uniform(160, 340) + rng.randint(0, 1900)) % 1900) - 100
        col = rng.choice([(255, 226, 0), (255, 52, 100), (60, 230, 160), (80, 160, 255), (255, 255, 255)])
        sx = x + 36 * math.sin(t * 3 + i)
        d.rectangle([sx, y, sx + 18, y + 10], fill=col)


def sc_cta(c, S):
    t = S.t
    place(c, esp("👟", 520), 540, 560, angle=math.sin(t * 6) * 14, scale=1 + 0.04 * math.sin(t * 9))
    k = 1 + 0.07 * math.sin(t * 8)
    rounded_label(c, "+ FOLLOW", 540, 1000, 120, (255, 255, 255), (255, 40, 90), 0, 60, scale=k)
    rng = random.Random(9)
    for i in range(10):
        x = rng.randint(80, 1000)
        y = 1900 - ((t * 220 * rng.uniform(0.6, 1.3) + rng.randint(0, 1800)) % 1900)
        place(c, esp("💖", 80), x + 25 * math.sin(t * 2 + i), y)


SCENES = dict(hook=sc_hook, nowalk=sc_nowalk, traffic=sc_traffic, rule=sc_rule, sidewalk=sc_sidewalk, gary=sc_gary,
              step=sc_step, off=sc_off, physics=sc_physics, launch=sc_launch, fall=sc_fall, yoyo=sc_yoyo,
              arrest=sc_arrest, mayor=sc_mayor, cta=sc_cta)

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
    s.ci, s.cp = 0, 0.0
    s.in_chunk = a <= t <= b + 0.12
    for k, (c0, c1) in enumerate(CH[li]):
        if t >= c0 - 1e-6:
            s.ci = k
            s.cp = clamp((t - c0) / (c1 - c0))
    s.cs = CH[li][s.ci][0]
    s.scene = SCENE_OF_LINE[li]
    first = min(i for i, v in SCENE_OF_LINE.items() if v == s.scene)
    s.st = max(0.0, t - LINE_T[first][0])
    return s


HITS = None


def build_hits():
    global HITS
    HITS = []  # (time, shake_amp, shake_dur, flash_amt, chroma_px)
    for i in range(1, len(LINES)):
        if SCENE_OF_LINE[i] != SCENE_OF_LINE[i - 1]:
            HITS.append((LINE_T[i][0] - 0.05, 4, 0.2, 0.5, 0))
    HITS += [
        (LINE_T[0][0], 12, 0.4, 0.4, 10), (CH[1][0][0], 26, 0.55, 0.7, 12), (EV["rule"], 24, 0.5, 0.6, 10),
        (CH[4][1][0], 12, 0.35, 0.3, 6), (EV["step"], 40, 0.9, 0.95, 18), (EV["shoot"], 20, 0.6, 0.5, 10),
        (EV["moon"], 36, 0.9, 0.9, 16), (EV["fall"], 44, 0.9, 0.95, 18), (EV["crash"], 24, 0.5, 0.4, 10),
        (EV["step2"], 22, 0.4, 0.5, 8), (CH[12][0][0], 12, 0.3, 0.3, 6),
    ]
    for te, off in GOFF:
        if CH[11][0][0] - 0.1 <= te <= LINE_T[11][1] + 0.2:
            HITS.append((te, 14, 0.25, 0.5, 8))


def scene_zoom(s):
    if s.scene == "step" and s.ci == 2:
        return 1 + 0.22 * out_cubic(s.cp)
    if s.scene == "gary" and s.ci == 1:
        return 1 + 0.05 * s.cp
    return 1.0


def render_frame(i):
    t = i / FPS
    s = find_state(t)
    if s.scene == "yoyo":
        c1, c2 = BG_YOYO[grav_off(t)]
    else:
        c1, c2 = BGS[s.scene]
    sd, sp = STAR_FX.get(s.scene, (-1, 1.0))
    if s.scene == "physics" and t >= EV["shoot"]:
        sd, sp = 1, 1 + 14 * clamp((t - EV["shoot"]) / 0.8)
    img = make_bg(s, c1, c2, star_dir=sd, speed=sp)
    SCENES[s.scene](img, s)

    zoom, shx, shy, flash, chroma = scene_zoom(s), 0.0, 0.0, 0.0, 0
    for (t0, amp, dur, fl, ch) in HITS:
        if t0 <= t < t0 + dur:
            k = 1 - (t - t0) / dur
            shx += amp * k * math.sin(t * 90 + t0)
            shy += amp * k * math.cos(t * 77 + t0 * 2)
            zoom = max(zoom, 1 + amp * 0.0016 * k)
            flash = max(flash, fl * k ** 2)
            chroma = max(chroma, int(ch * k))
    zoom *= 1 + 0.012 * (1 - ((t % BEAT) / BEAT)) ** 3  # idle zoom pulse on the beat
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
    if 1 <= s.line <= 13:
        off = grav_off(t)
        col = (225, 30, 55) if off else (30, 170, 90)
        rounded_label(img, "GRAVITY: OFF" if off else "GRAVITY: ON", 540, 150, 54, (255, 255, 255), col, 0, 44,
                      scale=1 + 0.03 * math.sin(t * 10))

    # captions
    if s.in_chunk and t < LINE_T[s.line][1] + 0.12:
        spr = caption_sprite(LINES[s.line][s.ci][0])
        age = t - s.cs
        sc = 1.0 if age > 0.2 else min(1.12, 0.55 + 0.6 * out_back(age / 0.2) * 0.75)
        place(img, spr, 540, 1340, scale=sc)

    d.rectangle([0, 0, W * clamp(t / TOTAL), 10], fill=(255, 255, 255))  # progress bar
    return img.tobytes()


def render_video(audio_path):
    nframes = int(TOTAL * FPS)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", audio_path,
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", OUT]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(os.cpu_count() or 4) as pool:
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
