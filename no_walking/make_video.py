#!/usr/bin/env python3
"""
"Gravity turns off every time someone walks" -- TikTok-style story short generator,
set in a Roblox-looking town (blocky buildings, studded baseplate, noob avatars, boxy hover-cars).

Premise: in Hoverville every footstep switches gravity off for the whole town, so
nobody walks.  Everyone rides flying cars and planes.  Then one guy (Gary) breaks
the rules.

Same recipe as ../gravity_off/make_video.py (and it re-uses that file's drawing and
sound-effect helpers):
  * narration : YOUR recordings from ./voice (or VOICE_DIR) -- see SCRIPT.md; otherwise piper neural voice if
                PIPER_MODEL is set, otherwise ffmpeg's flite
  * audio     : numpy-synthesised beat + sfx, ducked under the voice, chopped
                whenever gravity is off
  * visuals   : PIL frames (procedural Roblox-style sprites from blocky.py, big stroked captions,
                shake/zoom/glitch)

Usage:
  python3 make_video.py --script                                    # print the narration to record
  python3 make_video.py                                             # -> no_walking.mp4 (uses ./voice if present)
  PIPER_MODEL=/path/en_US-ryan-high.onnx python3 make_video.py      # text-to-speech with a natural piper voice
  python3 make_video.py --stills 1.0,5.5                            # preview PNGs
  python3 make_video.py --audio-only
"""
import hashlib
import importlib.util
import itertools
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

sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # no __pycache__ clutter (also inside gravity_off/)
import blocky as B  # noqa: E402  (Roblox-style sprites)

# Re-use the toolkit from the gravity_off short (loaded by path: both files are called make_video.py).
os.environ["GRAVITY_WORK"] = WORK
_spec = importlib.util.spec_from_file_location("gravity_base", os.path.join(HERE, "..", "gravity_off", "make_video.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

W, H, FPS, SR = base.W, base.H, base.FPS, base.SR
YELLOW, RED, GREEN = base.YELLOW, base.RED, base.GREEN
CYAN = (60, 220, 255)
clamp, out_cubic, out_back, in_quad = base.clamp, base.out_cubic, base.out_back, base.in_quad
tt, sweep, noise, lowpass, mix = base.tt, base.sweep, base.noise, base.lowpass, base.mix
text_sprite, caption_sprite, place = base.text_sprite, base.caption_sprite, base.place
mix_col, arrow, rounded_label, camera = base.mix_col, base.arrow, base.rounded_label, base.camera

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
# Your own narration: a folder with line00..line14 audio files (any format), or one full take.  Defaults to ./voice
VOICE_DIR = os.environ.get("VOICE_DIR") or os.path.join(HERE, "voice")

SCENE_OF_LINE = {0: "hook", 1: "nowalk", 2: "traffic", 3: "rule", 4: "sidewalk", 5: "gary", 6: "step",
                 7: "off", 8: "physics", 9: "launch", 10: "fall", 11: "yoyo", 12: "arrest", 13: "mayor", 14: "cta"}
DAY = ((86, 160, 235), (170, 215, 250))
SKY = {  # (top, bottom) sky colours per scene: the mood changes, the Roblox daylight stays
    "hook": DAY, "nowalk": ((200, 50, 60), (250, 140, 130)), "traffic": DAY, "rule": ((235, 150, 50), (255, 210, 140)),
    "sidewalk": ((196, 170, 120), (228, 208, 168)), "gary": ((80, 150, 215), (165, 210, 240)), "step": ((110, 28, 40), (190, 90, 80)),
    "off": ((120, 70, 200), (200, 150, 240)), "physics": DAY, "launch": DAY, "fall": ((200, 100, 60), (245, 175, 120)),
    "arrest": ((150, 50, 80), (225, 120, 130)), "mayor": ((255, 196, 60), (255, 236, 160)), "cta": ((235, 70, 150), (255, 170, 215)),
}
SKY_YOYO = {True: ((110, 60, 210), (190, 140, 245)), False: ((220, 50, 80), (250, 140, 150))}  # gravity OFF / ON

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
    """-> (audio @ 44.1k, [(start, end)] of every sentence in seconds).

    Sources, in priority order: your own recording (VOICE_DIR / ./voice), piper, flite.  Piper sentences are
    synthesised one by one so their boundaries are exact; for recordings and flite they are found from pauses."""
    text = " ".join(sp for _, sp in LINES[i])
    sents = split_sentences(text)
    gap = SENT_GAP.get(i, SENT_GAP_DEFAULT)
    out = os.path.join(WORK, f"line{i}.wav")
    meta = os.path.join(WORK, f"line{i}.json")
    src = recorded_voice().get(i)
    if src:
        st = os.stat(src)
        key = hashlib.md5(f"rec|{src}|{st.st_mtime}|{st.st_size}".encode()).hexdigest()
    else:
        key = hashlib.md5(f"{text}|{PIPER_MODEL}|{PIPER_PACE}|{VOICE_NAME}|{VOICE_SPEED}|{gap}".encode()).hexdigest()
    ends_raw = None
    if os.path.exists(out) and os.path.exists(meta):
        m = json.load(open(meta))
        if m["key"] == key:
            ends_raw = m["ends"]
    if ends_raw is None:
        if src:  # your own voice
            to_wav(src, out)
            ends_raw = []
        elif PIPER_MODEL:  # natural neural voice (piper-tts)
            parts, ends, cur, rate = [], [], 0.0, 22050
            for sent in sents:
                a, rate = piper_sentence(sent)
                idx = np.where(np.abs(a) > 0.012)[0]
                a = a[idx[0]: idx[-1] + 1]  # trim each sentence so the gap is exactly what we ask for
                parts += [a, np.zeros(int(gap * rate), np.float32)]
                cur += len(a) / rate
                ends.append(cur)
                cur += gap
            raw = os.path.join(WORK, f"line{i}_raw.wav")
            write_wav(raw, np.concatenate(parts[:-1]), rate)
            to_wav(raw, out, "highpass=f=80")
            ends_raw = ends
        else:  # robotic fallback: ffmpeg flite, whole line at once
            tf = os.path.join(WORK, f"line{i}.txt")
            open(tf, "w").write(text)
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                 f"flite=textfile={tf}:voice={VOICE_NAME}", "-af", f"atempo={VOICE_SPEED},aresample=44100,highpass=f=150",
                 "-ac", "1", "-c:a", "pcm_s16le", out], check=True)
            ends_raw = []
        json.dump({"key": key, "ends": ends_raw}, open(meta, "w"))
    a = base.read_wav(out)
    if src:  # real recordings: trim on the loudness envelope (room noise is never digital silence), even out levels
        thr = quiet_level(a)
        env = envelope(a)
        loud = np.where(env > thr)[0]
        if not len(loud):
            sys.exit(f"voice: {os.path.basename(src)} looks silent")
        a = a[max(0, int((loud[0] * 0.01 - 0.03) * SR)): int((loud[-1] * 0.01 + 0.04) * SR)]
        mask = np.repeat(envelope(a) > thr, int(0.01 * SR))
        speech = a[: len(mask)][mask]
        a = a * min(10.0, 0.1 / max(1e-4, float(np.sqrt(np.mean(speech ** 2))) if len(speech) else 0.1))
        return a, estimate_spans(a, sents, thr)
    idx = np.where(np.abs(a) > 0.012)[0]
    lead = idx[0] / SR
    a = a[idx[0]: idx[-1] + 1]
    dur = len(a) / SR
    if len(ends_raw) != len(sents):
        return a, estimate_spans(a, sents, 0.012)
    ends = [max(0.05, e - lead) for e in ends_raw]
    ends[-1] = dur
    return a, [(0.0 if k == 0 else ends[k - 1] + gap, ends[k]) for k in range(len(ends))]


def write_wav(path, a, rate=SR):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())


def to_wav(src, dst, extra="highpass=f=70"):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-vn", "-af", f"aresample=44100,{extra}",
                    "-ac", "1", "-c:a", "pcm_s16le", dst], check=True)


def envelope(a):
    win = int(0.01 * SR)
    n = len(a) // win
    return np.sqrt((a[: n * win].reshape(n, win) ** 2).mean(1))


def quiet_level(a):
    """Silence threshold that adapts to a recording's level and room noise."""
    env = envelope(a)
    return max(0.012, 0.1 * float(np.percentile(env, 95))) if len(env) else 0.012


AUDIO_EXT = (".wav", ".mp3", ".m4a", ".ogg", ".oga", ".flac", ".aac", ".opus", ".webm", ".mp4", ".mov")


@lru_cache(maxsize=1)
def recorded_voice():
    """{line index: audio file} for your own narration, or {} to use text-to-speech."""
    if not VOICE_DIR or not os.path.isdir(VOICE_DIR):
        return {}
    files = sorted(os.path.join(VOICE_DIR, f) for f in os.listdir(VOICE_DIR) if f.lower().endswith(AUDIO_EXT))
    per = {}
    for f in files:
        m = re.match(r"line[ _-]?(\d+)", os.path.basename(f), re.I)
        if m and int(m.group(1)) < len(LINES):
            per[int(m.group(1))] = f
    if per:
        missing = [i for i in range(len(LINES)) if i not in per]
        if missing:
            print(f"voice: no recording for lines {missing} -- using text-to-speech for those", flush=True)
        return per
    if len(files) == 1:
        return split_take(files[0])
    if files:
        sys.exit(f"voice: {len(files)} audio files in {VOICE_DIR} but none named line00..line{len(LINES) - 1:02d}. "
                 "Name them like line00.mp3, or leave just one full take in the folder.")
    return {}


def split_take(path):
    """Cut a single full narration take into the script's lines at its longest pauses."""
    full = os.path.join(WORK, "take_full.wav")
    to_wav(path, full)
    a = base.read_wav(full)
    dur = len(a) / SR
    gaps = [(m, l) for m, l in pauses(a, 0.3, quiet_level(a)) if m - l / 2 > 0.05 and m + l / 2 < dur - 0.05]
    gaps = sorted(gaps, key=lambda x: -x[1])[: len(LINES) - 1]
    if len(gaps) < len(LINES) - 1:
        sys.exit(f"voice: could only find {len(gaps) + 1} separate lines in {os.path.basename(path)} (need {len(LINES)}). "
                 "Leave about a one-second pause between lines, or record one file per line.")
    edges = [0.0] + sorted(m for m, _ in gaps) + [dur]
    out = {}
    for i in range(len(LINES)):
        f = os.path.join(WORK, f"take_line{i:02d}.wav")
        write_wav(f, a[int(edges[i] * SR): int(edges[i + 1] * SR)])
        out[i] = f
    print(f"voice: split {os.path.basename(path)} into {len(LINES)} lines at",
          ", ".join(f"{e:.1f}s" for e in edges[1:-1]), flush=True)
    return out


def estimate_spans(a, sents, thr):
    """Sentence (start, end) times inside a clip whose sentence boundaries are unknown.  Picks the set of pauses
    that best explains the line: long pauses near where the text says each sentence should end."""
    dur = len(a) / SR
    n = len(sents) - 1
    if n == 0:
        return [(0.0, dur)]
    w = np.array([len(s.replace(" ", "")) for s in sents], float)
    expected = np.cumsum(w)[:-1] / w.sum() * dur
    pz = [(m, l) for m, l in pauses(a, 0.1, thr) if l >= 0.1 and m - l / 2 > 0.15 and m + l / 2 < dur - 0.15]
    if len(pz) >= n:
        pz = sorted(sorted(pz, key=lambda x: -x[1])[:16])  # the 16 longest, back in time order
        best = max(itertools.combinations(pz, n),
                   key=lambda combo: sum(l for _, l in combo) - 0.35 * sum(abs(m - e) for (m, _), e in zip(combo, expected)))
        cuts = [(m - l / 2, m + l / 2) for m, l in best]
    else:  # not enough pauses: use the ones we have where they fit, text length for the rest
        cuts, start = [], 0.0
        for e in expected:
            cands = [(m, l) for m, l in pz if start + 0.15 < m - l / 2]
            m, l = min(cands, key=lambda x: abs(x[0] - e)) if cands else (max(e, start + 0.2), 0.0)
            if cands:
                pz.remove((m, l))
            cuts.append((m - l / 2, m + l / 2))
            start = m + l / 2
    spans, start = [], 0.0
    for end, nxt in cuts:
        spans.append((start, end))
        start = nxt
    spans.append((start, dur))
    return spans


def pauses(a, min_len=0.08, thr=0.012):
    """[(middle, length)] of quiet stretches in a clip."""
    quiet = envelope(a) < thr
    segs, s0 = [], None
    for k, q in enumerate(list(quiet) + [False]):
        if q and s0 is None:
            s0 = k
        if (not q) and s0 is not None:
            if (k - s0) * 0.01 >= min_len:
                segs.append(((s0 + k) / 2 * 0.01, (k - s0) * 0.01))
            s0 = None
    return segs


def chunk_bounds(i, a, spans):
    """Start time of each caption chunk (+ end) relative to the line start."""
    line = LINES[i]
    dur = len(a) / SR
    bounds = [0.0] * (len(line) + 1)
    pz = [(m, l) for m, l in pauses(a, 0.05) if l >= 0.06]
    j = 0
    for s, (s0, s1) in enumerate(spans):
        group = []
        while j < len(line):
            group.append(j)
            term = line[j][1].rstrip()[-1] in ".?!"
            j += 1
            if term and s < len(spans) - 1:
                break
        if not group:
            continue
        w = np.array([len(line[g][1].replace(" ", "")) for g in group], float)
        pos = s0 + np.cumsum(w) / w.sum() * (s1 - s0)
        prev = s0
        for g in range(len(group) - 1):  # inside a sentence: snap to the nearest real pause (never reuse one)
            near = [m for m, l in pz if abs(m - pos[g]) < 0.3 and prev + 0.25 < m < s1 - 0.2]
            prev = min(near, key=lambda m: abs(m - pos[g])) if near else max(pos[g], prev + 0.25)
            bounds[group[g] + 1] = prev
        nxt = spans[s + 1][0] if s + 1 < len(spans) else dur
        bounds[group[-1] + 1] = (s1 + nxt) / 2
    bounds[-1] = dur
    for k in range(1, len(bounds)):
        bounds[k] = max(bounds[k], bounds[k - 1] + 0.12)
    return bounds


def build_timeline():
    global VOICE, LINE_T, CH, EV, TOTAL, GOFF
    VOICE = []
    LINE_T, CH = [], []
    cur = LEAD_IN
    for i in range(len(LINES)):
        a, spans = make_voice(i)
        VOICE.append(a)
        dur = len(a) / SR
        LINE_T.append((cur, cur + dur))
        b = chunk_bounds(i, a, spans)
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


def sfx_oof(d=0.4):
    """A short falling grunt with a breathy tail: the universal sound of getting hit."""
    t = tt(d)
    ph = 2 * np.pi * np.cumsum(230 * np.exp(-t * 3.0) + 105) / SR
    saw = ((ph / (2 * np.pi)) % 1) * 2 - 1
    body = lowpass(saw, 900) * np.minimum(1, t * 90) * np.exp(-t * 6.5)
    n = noise(d, 33)
    puff = (n - lowpass(n, 2500)) * np.clip((t - 0.18) / 0.04, 0, 1) * np.exp(-(t - 0.18).clip(0) * 20) * 0.5
    return np.tanh(body * 2.2 + puff) * 0.8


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
    mix(sfx, sfx_oof(0.5), EV["moon"] + 0.3, 0.8)
    # 10: gravity returns
    mix(sfx, sfx_fall_long(EV["fall"] - CH[10][0][0] + 0.4), CH[10][0][0], 0.7)
    for k, hit in enumerate(sorted(h for _, _, _, h in fall_objects())):
        mix(sfx, sfx_crash(0.7, k), hit, 0.45)
    mix(sfx, base.sfx_explosion(1.4), EV["fall"] + 0.3, 0.9)
    mix(sfx, base.sfx_wah(), CH[10][1][0] + 0.3, 0.45)
    for k, dt_ in enumerate((0.05, 0.28, 0.52)):
        mix(sfx, sfx_oof(), CH[10][1][0] + dt_, 0.55 - 0.1 * k)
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
# Drawing helpers  (all the Roblox-style sprites live in blocky.py)
# --------------------------------------------------------------------------
GROUND = 1140  # y where avatars' feet touch the sidewalk
DARK = (10, 10, 24)
GROUND_KINDS = ["car", "taxi", "police", "ambulance", "bus", "fire"]


def q(v, step):
    return round(v / step) * step


def pose_kw(pose, ph=0.0):
    """Avatar limb angles for a named pose (quantised so the sprite cache stays small)."""
    s = math.sin(ph)
    if pose == "walk":
        return dict(la=q(28 * s, 7), ra=q(-28 * s, 7), lift_l=q(0.6 * max(0, s), 0.15), lift_r=q(0.6 * max(0, -s), 0.15))
    if pose == "step":  # frozen mid-stride
        return dict(la=20, ra=-20, lift_r=0.75)
    if pose == "float":
        return dict(la=70, ra=70, ll=18, rl=18)
    if pose == "dance":
        return dict(la=q(100 + 55 * s, 7), ra=q(100 - 55 * s, 7), ll=q(12 * s, 6), rl=q(12 * s, 6),
                    lift_l=q(0.5 * max(0, s), 0.25), lift_r=q(0.5 * max(0, -s), 0.25))
    return {}


# The cast.  Everyone else in town gets a seeded random outfit (B.random_look).
GARY = B.Look(skin=(238, 190, 150), shirt=(255, 140, 30), shirt2=(255, 255, 255), pants=(40, 70, 160), hair="spiky",
              hair_col=(110, 62, 30), pattern="hoodie", logo="G", shoes=(245, 245, 245), sleeves="long")
GARY_KING = GARY._replace(hat="crown")
GARY_DARK = B.Look(skin=DARK, shirt=DARK, shirt2=DARK, pants=DARK, hair="spiky", hair_col=DARK, shoes=DARK)  # reveal silhouette
MAYOR = B.Look(skin=(255, 220, 185), shirt=(36, 36, 44), pants=(36, 36, 44), hair="short", hair_col=(205, 205, 210),
               hat="tophat", pattern="suit", shoes=(20, 20, 24), sleeves="long", stache=(205, 205, 210))


def townie(seed):
    return B.random_look(seed)


def avatar(c, x, feet_y, h, pose="stand", ph=0.0, face="smile", look=None, angle=0.0, scale=1.0, alpha=1.0):
    """Draw a Roblox avatar standing with its feet at (x, feet_y).  Default look: Gary."""
    h = int(h)
    spr = B.noob(h, look or GARY, face, **pose_kw(pose, ph))
    place(c, spr, x, feet_y - (B.NOOB_HEADROOM * h / 5.2 + h) + spr.height / 2, scale, angle, alpha)


@lru_cache(maxsize=2048)
def veh(kind, w, color=0, pilot="", d=1, siren=0, who=None):
    """Vehicle sprite; `who` = the driver's Look, or a seed for a random townie (default: derived from colour)."""
    look = who if isinstance(who, B.Look) else townie(color * 37 + len(kind) if who is None else who)
    spr = B.vehicle(kind, int(w), color, pilot, siren, look)
    return spr.transpose(Image.FLIP_LEFT_RIGHT) if d < 0 else spr


def rocket(c, spr, x, y, a, length, fh):
    """Vehicle pointing `a` degrees CCW from east with a flame trailing out the back."""
    dx, dy = math.cos(math.radians(a)), -math.sin(math.radians(a))
    place(c, B.flame(int(fh)), x - dx * (length / 2 + fh * 0.4), y - dy * (length / 2 + fh * 0.4), angle=a - 90)
    place(c, spr, x, y, angle=a)


def panel(c, box, fill=(20, 22, 28), alpha=0.82, r=30, outline=None):
    x0, y0, x1, y1 = [int(v) for v in box]
    ov = Image.new("RGB", (x1 - x0, y1 - y0), fill)
    m = Image.new("L", ov.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, ov.width - 1, ov.height - 1], radius=r, fill=int(255 * alpha))
    c.paste(ov, (x0, y0), m)
    if outline:
        ImageDraw.Draw(c).rounded_rectangle([x0, y0, x1, y1], radius=r, outline=outline, width=4)


def sparkle(c, x, y, s, t):
    r = s * (0.7 + 0.3 * math.sin(t * 9 + x))
    ImageDraw.Draw(c).polygon([(x, y - r), (x + r * 0.28, y - r * 0.28), (x + r, y), (x + r * 0.28, y + r * 0.28), (x, y + r),
                               (x - r * 0.28, y + r * 0.28), (x - r, y), (x - r * 0.28, y - r * 0.28)], fill=(255, 235, 90))


def town(c, dusty=False):
    layer = B.town_layer(GROUND, dusty)
    c.paste(layer, (0, 0), layer)


def make_traffic(seed, n, lanes, kinds, sizes, speeds, faces=("smile",)):
    rng = random.Random(seed)
    return [(rng.choice(kinds), rng.choice(lanes) + rng.randint(-30, 30), rng.randint(*sizes), rng.uniform(*speeds),
             rng.uniform(0, W + 500), rng.choice((1, -1)), rng.randint(0, 7), rng.choice(faces), seed * 100 + i) for i in range(n)]


SKY_CARS = make_traffic(4, 10, [330, 470, 620, 770, 900], GROUND_KINDS + ["heli"], (150, 215), (90, 190))
SKY_PLANES = make_traffic(8, 5, [360, 540, 740, 880], ["plane"], (280, 380), (260, 420))
SKY_SMALL = make_traffic(2, 9, [520, 640, 760, 860], GROUND_KINDS, (110, 150), (60, 140), ("scared", "sweat"))


def fly_traffic(c, t, specs):
    span = W + 500
    for kind, lane, size, speed, x0, dr, col, face, who in specs:
        x = (x0 + dr * speed * t) % span - 250
        y = lane + 14 * math.sin(t * 2.3 + x0)
        place(c, veh(kind, size, col, face, dr, int(t * 6 + x0) % 2, who), x, y)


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
    col = mix_col((255, 255, 255), RED, 0.5 + 0.5 * math.sin(t * 16))
    d.ellipse([x - r * 1.6, y - r * 0.4, x + r * 1.6, y + r * 0.4], outline=col, width=8)
    d.ellipse([x - r * 0.8, y - r * 0.2, x + r * 0.8, y + r * 0.2], outline=col, width=6)


def shock_ring(c, x, y, q_, maxr=1400, width=10, col=(255, 255, 255)):
    if q_ < 0:
        return
    r = q_ * maxr
    ImageDraw.Draw(c).ellipse([x - r, y - r * 0.28, x + r, y + r * 0.28], outline=col, width=max(2, int(width * (1 - clamp(q_)))))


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
    floaters = [("crate", 130, 250, 780), ("ball", 120, 860, 700), ("cone", 120, 800, 900), ("barrel", 130, 200, 940)]
    if S.ci >= 1:
        t0 = CH[0][1][0]
        for k, (e, sz, x, y) in enumerate(floaters):
            sc = out_back((t - t0 - 0.12 * k) / 0.3)
            if sc > 0.05:
                place(c, B.prop(e, sz), x + 25 * math.sin(t * 1.4 + k), y - 40 * (t - t0) + 20 * math.sin(t * 2 + k),
                      scale=sc, angle=(t - t0) * 30 * (1 if k % 2 else -1))
    if S.ci == 2:
        qq = t - CH[0][2][0]
        for k in range(5):
            shock_ring(c, 540, GROUND + 30, (qq - 0.1 - k * BEAT) / 0.7, 900)
        step = (qq % BEAT) / BEAT
        avatar(c, 540, GROUND + 10 - 22 * abs(math.sin(math.pi * step)), 330, "walk", ph=math.pi * qq / BEAT,
               look=townie(3), scale=out_back(qq / 0.25))


def sc_nowalk(c, S):
    t = S.t
    k = out_back((t - CH[1][0][0]) / 0.25)
    back, front = no_sign_parts(330)
    pulse = k * (1 + 0.025 * math.sin(t * 10))
    place(c, back, 540, 640, pulse)
    place(c, B.noob(440, townie(5), "smile", **pose_kw("walk", math.pi * (t - CH[1][0][0]) / BEAT)), 540, 660, pulse)
    place(c, front, 540, 640, pulse)
    if S.ci >= 1:
        kk = out_back((t - CH[1][1][0]) / 0.25)
        rounded_label(c, "FINE: 5M ROBUX", 540, 1060, 76, (255, 255, 255), (20, 22, 28), 0, 50, scale=max(0.01, kk), angle=-4)


def sc_traffic(c, S):
    t = S.t
    town(c)
    fly_traffic(c, t, SKY_CARS)
    if S.ci >= 1:
        k = clamp((t - CH[2][1][0]) / 0.5)
        fly_traffic(c, t, [(kd, lane, max(60, int(sz * k / 20) * 20), sp, x0 - 400 * (1 - k), dr, col, face, who)
                           for kd, lane, sz, sp, x0, dr, col, face, who in SKY_PLANES])
    if S.ci == 2:
        t0 = CH[2][2][0]
        panel(c, (30, 330, 1050, 1070), alpha=0.9)
        rows = [("bus", "SCHOOL", "school", 470), ("plane", "BATHROOM", "toilet", 700), ("heli", "WORK", "briefcase", 930)]
        for k, (kind, lab, ico, y) in enumerate(rows):
            sc = out_back((t - t0 - 0.28 * k) / 0.28)
            if sc <= 0.02:
                continue
            place(c, veh(kind, 250, k + 3, "smile", 1), 240, y, sc)
            place(c, text_sprite("→", 110, (255, 255, 255), 10), 460, y, sc)
            place(c, B.icon(ico, 140), 590, y, sc)
            place(c, text_sprite(lab, 58, YELLOW, 8), 850, y, sc)


def sc_rule(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c)
    k = out_back((t - CH[3][0][0] + 0.05) / 0.3)
    d.rectangle([498, 760, 582, GROUND + 20], fill=B.shade(B.BROWN, 0.6))
    d.rectangle([504, 760, 576, GROUND + 20], fill=B.BROWN)
    bw, bh, by = 860 * clamp(k), 520, 480
    if bw > 10:
        d.rounded_rectangle([540 - bw / 2, by - bh / 2, 540 + bw / 2, by + bh / 2], radius=30, fill=(246, 246, 240), outline=(110, 72, 40), width=20)
        d.rounded_rectangle([540 - bw / 2 + 20, by - bh / 2 + 20, 540 + bw / 2 - 20, by - bh / 2 + 130], radius=20, fill=(220, 30, 50))
    if k > 0.95:
        place(c, text_sprite("THE ONE RULE", 92, (255, 255, 255), 0), 540, by - bh / 2 + 76)
        if S.ci >= 1:
            qq = t - EV["rule"]
            sc = 1 + 2.2 * (1 - out_cubic(qq / 0.18)) if qq < 0.18 else 1.0
            place(c, text_sprite("NEVER\nWALK", 150, (225, 30, 50), 0), 540, by + 74, sc, angle=-5)
            for sx in (190, 890):
                place(c, B.noob(120, townie(sx)), sx, by + 80, sc)
                place(c, no_sign_parts(75)[1], sx, by + 74, sc)
    flash = int(t * 6) % 2
    place(c, B.siren_light(150, flash, "red"), 110, 250, angle=8 if flash else -8)
    place(c, B.siren_light(150, 1 - flash, "blue"), 970, 250, angle=-8 if flash else 8)


TUMBLE = [(0.0, GROUND + 10, 140), (1.6, GROUND + 120, 100), (3.1, GROUND - 40, 120)]


def sc_sidewalk(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, dusty=True)
    rng = random.Random(6)
    for _ in range(12):
        place(c, B.weeds(rng.randint(50, 90)), rng.randint(40, 1040), GROUND + rng.randint(-20, 50))
    for k, (off, y, sz) in enumerate(TUMBLE):  # tumbleweeds
        x = ((t - off) * 260) % (W + 400) - 200
        place(c, B.tumbleweed(sz), x, y + 12 * abs(math.sin(t * 4 + k)), angle=-t * 260)
    panel(c, (110, 330, 970, 730), fill=(12, 12, 20), alpha=1.0, r=26, outline=(90, 90, 110))
    place(c, B.cobweb(230), 225, 445)
    place(c, B.cobweb(230).transpose(Image.FLIP_LEFT_RIGHT), 855, 445)
    place(c, text_sprite("DAYS SINCE LAST STEP", 58, (255, 255, 255), 0), 540, 395)
    qq = clamp((S.t - LINE_T[4][0]) / (CH[4][0][1] - LINE_T[4][0]))
    days = int(10950 * out_cubic(qq))
    blink = 1 if (S.ci == 0 or int(t * 3) % 2 == 0) else 0
    place(c, text_sprite(f"{days:,}", 190, (255, 60, 50) if blink else (110, 30, 30), 0), 540, 560)
    if S.ci >= 1:
        z = out_back((t - CH[4][1][0]) / 0.25)
        place(c, text_sprite("0 STEPS", 124, RED, 14), 540, 880, z, angle=-5)
        place(c, B.footprints(130), 110, 880, z)
        place(c, B.footprints(130), 970, 880, z)


def sc_gary(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, dusty=True)
    gx, gh = 330, 470
    top = GROUND + 10 - gh
    if S.ci == 0:
        avatar(c, gx + math.sin(t * 7) * 3, GROUND + 10, gh, face="", look=GARY_DARK)
        place(c, text_sprite("?", 240, YELLOW, 18), gx, top - 110, 1 + 0.08 * math.sin(t * 9), angle=math.sin(t * 5) * 8)
    else:
        avatar(c, gx, GROUND + 10, gh, "stand", face="smile")
        k = out_back((t - CH[5][1][0]) / 0.3) if S.ci == 1 else 1
        if k > 0.02:
            rounded_label(c, "GARY", gx, top - 50, 90, (255, 255, 255), (36, 90, 230), 0, 56, scale=k, angle=-4)
    if S.ci == 2:
        k = out_back((t - CH[5][2][0]) / 0.3)
        place(c, B.mailbox(330), 850, GROUND - 155, k)
        sparkle(c, 700, GROUND - 330 + 12 * math.sin(t * 6), 50 * k, t)
        sparkle(c, 985, GROUND - 330 + 12 * math.cos(t * 6), 36 * k, t)
        for (bx, by, r) in ((548, 588, 14), (592, 546, 22)):
            d.ellipse([bx - r, by - r, bx + r, by + r], fill=(255, 255, 255))
        d.ellipse([600, 270, 930, 530], fill=(255, 255, 255))
        d.ellipse([570, 340, 770, 560], fill=(255, 255, 255))
        place(c, B.envelope(150), 765, 405, angle=math.sin(t * 5) * 8)


def sc_step(c, S):
    t = S.t
    town(c, dusty=True)
    fly_traffic(c, t * 0.12, SKY_SMALL)  # hovering cars full of nervous drivers
    gx, gh = 540, 520
    top = GROUND + 10 - gh
    if S.ci < 2:
        avatar(c, gx, GROUND + 10, gh, "stand", face="blank")
        k = out_back(S.cp / 0.3)
        eye = -1 if S.ci == 0 else 1
        place(c, B.eyes(150, eye), gx + eye * 140, top - 50, k)
    else:
        qq = S.cp
        avatar(c, gx + 4 * math.sin(t * 40) * qq, GROUND + 10, gh, "step", face="sweat", angle=-4 * qq)
        reticle(c, gx + 120, GROUND + 50, t)
        place(c, text_sprite("ONE STEP", 100, (255, 255, 255), 10), 540, 500, 1 + 0.25 * qq ** 3)


@lru_cache(maxsize=1)
def off_items():
    rng = random.Random(21)
    kinds = ["crate", "ball", "cone", "barrel"]
    return [(rng.choice(kinds), rng.randint(90, 170), rng.randint(70, 1010), GROUND - rng.randint(30, 160), rng.uniform(70, 230),
             rng.uniform(-90, 90)) for _ in range(16)]


def sc_off(c, S):
    t = S.t
    qq = t - EV["step"]
    town(c, dusty=True)
    fly_traffic(c, t * 0.3, SKY_CARS[:6])
    avatar(c, 540, GROUND + 10 - 108 * clamp(qq) ** 2, 430, "float", face="scared", angle=-3 * qq)
    for k in range(4):
        shock_ring(c, 540, GROUND + 30, (qq - k * 0.12) / 1.3, 1500, 12, (255, 255, 255))
    for kind, sz, x, y, vy, rot in off_items():
        q2 = max(0.0, qq - 0.05)
        place(c, B.prop(kind, sz), x + 12 * math.sin(t * 2 + x), y - vy * q2 * 1.6 - 40 * q2 ** 2, angle=rot * q2)
    panel(c, (140, 300, 940, 560), fill=(12, 12, 20), alpha=1.0, r=26, outline=(90, 90, 110))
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
        jit = 5 * math.sin(t * 60) if S.ci == 2 else 0.0
        place(c, veh("car", 500, 0, "scared" if S.ci == 2 else "smile", 1), cx + jit, cy + bob)
        eng, grav = 220, 220
        if S.ci >= 1:
            grav = 220 * (1 - out_cubic(clamp((t - CH[8][1][0]) / 0.5)))
        arrow(d, cx, cy - 175 + bob, cx, cy - 175 - eng + bob, GREEN, w=30, head=80)
        place(c, text_sprite("ENGINE", 66, GREEN, 9), cx + 250, cy - 300)
        if grav > 24:
            arrow(d, cx, cy + 215 + bob, cx, cy + 215 + grav + bob, RED, w=30, head=80)
            place(c, text_sprite("GRAVITY", 66, RED, 9), cx + 250, cy + 340)
        else:
            place(c, text_sprite("GRAVITY: 0", 78, YELLOW, 10), cx, cy + 340, 1 + 0.06 * math.sin(t * 12))
        if S.ci == 2:
            place(c, text_sprite("NOTHING TO FIGHT", 54, (255, 255, 255), 8), cx, cy + 470)
    else:
        qq = t - shoot
        y = cy - 3200 * qq ** 2 - 40 * qq
        rocket(c, veh("car", 500, 0, "shout", 1), cx, y, 90 * out_cubic(qq / 0.18), 500, 300)
        rng = random.Random(3)
        for _ in range(16):
            lx = rng.randint(60, 1020)
            ly = (rng.randint(0, H) + qq * 3600 * rng.uniform(0.6, 1.4)) % H
            d.line([lx, ly, lx, ly + 190 * qq + 20], fill=(255, 255, 255), width=5)


def sc_launch(c, S):
    t = S.t
    ms = int((520 + 160 * clamp((t - EV["shoot"]) / 3.0)) / 20) * 20
    place(c, B.moon(ms), 800, 380)
    place(c, B.satellite(150), ((t * 140) % (W + 400)) - 200, 760, angle=-t * 20)
    pl, ca, ma = EV["plane"], EV["cars"], EV["mayor"]
    for k in range(6):  # planes
        qq = t - pl - 0.07 * k
        if qq > 0:
            rocket(c, veh("plane", 250, k, "scared", 1), 120 + 150 * k + 30 * qq, H + 150 - 3200 * qq ** 1.7, 78, 250, 150)
    for k in range(12):  # cars
        qq = t - ca - 0.05 * k
        if qq > 0:
            rocket(c, veh(GROUND_KINDS[k % 6], 190, k, "scared", 1), 90 + (k * 83) % 900, H + 150 - 3000 * qq ** 1.7, 90, 190, 120)
    qq = t - ma  # the mayor
    hit = EV["moon"] - ma
    if qq > 0:
        if qq < hit:
            u = qq / hit
            x, y = 540 + 250 * u, H + 100 - (H + 100 - 440) * (u ** 1.4)
            rocket(c, veh("car", 300, 1, "shout", 1, who=MAYOR), x, y, 70, 300, 180)
            rounded_label(c, "MAYOR", x - 200, y + 10, 52, (255, 255, 255), (36, 90, 230), 0, 36, angle=8)
            place(c, text_sprite("AAAAAAH", 90, (255, 255, 255), 10), 330, 760 + 10 * math.sin(t * 30), angle=-8)
        else:
            q2 = qq - hit
            place(c, B.boom(int(620 * out_back(q2 / 0.3) / 40) * 40 + 40, 1), 790, 440, alpha=1 - clamp((q2 - 0.5) / 0.7))
            place(c, veh("car", 300, 1, "dead", 1, who=MAYOR), 790 + 200 * q2, 440 + 900 * q2 ** 2 - 200 * q2, angle=70 - 700 * q2)
    if t >= EV["shoot"]:
        alt = int(((t - EV["shoot"]) ** 1.5) * 4000)
        rounded_label(c, f"ALTITUDE: {alt:,} m", 540, 290, 54, (255, 255, 255), (20, 22, 28), 0, 40)


@lru_cache(maxsize=1)
def fall_objects():
    """(kind, size, x, hit_time) -- wreckage that rains down when gravity returns."""
    rng = random.Random(5)
    kinds = GROUND_KINDS + ["heli", "plane", "plane", "bus", "car", "taxi", "police", "fire"]
    return [(rng.choice(kinds), rng.randint(190, 280), rng.randint(90, 990), EV["fall"] + 0.4 + 0.12 * k + rng.random() * 0.25)
            for k in range(14)]


def ang_fall(k):
    return ((k * 97) % 160) - 80 + (180 if k % 4 == 0 else 0)


def sc_fall(c, S):
    t = S.t
    town(c, dusty=True)
    fall = EV["fall"]
    for k, (kind, sz, x, hit) in enumerate(fall_objects()):
        y_hang = 200 + (k * 53) % 560
        y_land = GROUND + 10 - sz * 0.22 - (k % 3) * 18
        d = 1 if k % 2 else -1
        if t < fall:
            place(c, veh(kind, sz, k, "scared", d), x, y_hang + 12 * math.sin(t * 2 + k), angle=14 * math.sin(t + k))
        elif t < hit:
            u = (t - fall) / (hit - fall)
            place(c, veh(kind, sz, k, "scared", d), x, y_hang + (y_land - y_hang) * u * u, angle=ang_fall(k) * u)
        else:
            qq = t - hit
            bounce = 26 * abs(math.sin(qq * 11)) * math.exp(-qq * 4)
            place(c, veh(kind, sz, k, "dead", d), x, y_land - bounce, angle=ang_fall(k))
            if qq < 0.55:
                place(c, B.boom(int(260 * out_back(qq / 0.18) / 20) * 20 + 20, k), x, y_land - 30, alpha=1 - clamp((qq - 0.25) / 0.3))
            elif qq < 1.4:
                place(c, B.puff(150), x - 90 * (qq - 0.55), y_land - 60, alpha=1 - clamp((qq - 0.55) / 0.8))
    gx, gh = 540, 400
    if S.ci < 2:
        avatar(c, gx, GROUND + 10, gh, "stand", face="sweat" if t > fall + 0.2 else "blank")
    else:
        qq = S.cp
        avatar(c, gx + 3 * math.sin(t * 40) * qq, GROUND + 10, gh, "step", face="sweat", angle=-3 * qq)
        reticle(c, gx + 100, GROUND + 50, t)
    if S.ci == 1:
        k = out_back((t - CH[10][1][0]) / 0.2)
        place(c, text_sprite("EVERYONE\nFELL", 150, (255, 255, 255), 16), 540, 520, k, angle=-5)
    if t < fall:
        place(c, text_sprite("...", 140, (255, 255, 255), 14), 540, 500 + 10 * math.sin(t * 14))


@lru_cache(maxsize=1)
def yoyo_setup():
    rng = random.Random(9)
    kinds = ["car", "taxi", "police", "ambulance", "bus", "fire", "plane", "heli", "car", "taxi", "police", "fire"]
    return [(k, 80 + (k * 86) % 920, rng.randint(190, 260), rng.uniform(3200, 5200), rng.randint(0, 1)) for k in range(len(kinds))], kinds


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
        a = up if grav_off(tc) else np.full(n, -2800.0)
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
    off = grav_off(t)
    town(c, dusty=True)
    meta, kinds = yoyo_setup()
    for (k, x, sz, _, flip), h in zip(meta, yoyo_heights(t)):
        place(c, veh(kinds[k], sz, k, "shout", 1 if flip else -1, int(t * 8) % 2), x, GROUND + 20 - sz * 0.22 - h,
              angle=12 * math.sin(h * 0.01 + k) + (4 if k % 2 else -4))
    bounce = 30 * abs(math.sin(t * 9))
    avatar(c, 540, GROUND + 10 - (50 if off else 0) - bounce, 440, "dance", ph=t * 9, face="smile")
    last = max([te for te, _ in GOFF if te <= t] or [0])
    k = out_back((t - last) / 0.16)
    if S.ci < 4:
        place(c, text_sprite("OFF" if off else "ON", 440, YELLOW if off else (255, 255, 255), 30), 540, 520, max(0.01, k), angle=-6 if off else 6)
    else:
        place(c, text_sprite("GAME", 200, YELLOW, 20), 540, 520, 1 + 0.05 * math.sin(t * 10), angle=-5)


def sc_arrest(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, dusty=True)
    cols = [(255, 40, 40), (40, 100, 255)]
    faces = ["angry", "sweat", "angry"]
    for k, (x, y) in enumerate([(230, 400), (540, 330), (850, 400)]):
        yb = y + 12 * math.sin(t * 3 + k)
        flash = (int(t * 8) + k) % 2
        d.ellipse([x - 135, yb - 135, x + 135, yb + 135], fill=mix_col((120, 150, 190), cols[flash], 0.3))
        place(c, veh("police", 220, 0, faces[k], 1 if k != 1 else -1, flash, 70 + k), x, yb)
    # wrecked mayor car + bandaged mayor
    place(c, veh("car", 260, 1, "", 1), 190, GROUND - 20, angle=170)  # the mayor's (now empty) car
    place(c, B.puff(130), 120, GROUND - 130 - 20 * math.sin(t * 3))
    avatar(c, 340, GROUND + 10, 270, "stand", face="bandage", look=MAYOR)
    place(c, text_sprite("MAYOR", 44, (255, 255, 255), 8), 340, GROUND - 330)
    gs, gx = 340, 770
    avatar(c, gx, GROUND + 10, gs, "stand", face="shades" if S.ci >= 2 else "smile")
    if S.ci == 0:
        k = out_back((t - CH[12][0][0]) / 0.2)
        bubble(c, 340, 620, 580, 190, (340, GROUND - 375))
        place(c, text_sprite("ARREST HIM!", 70, (200, 20, 40), 0), 340, 620, max(0.01, k), angle=math.sin(t * 30) * 2)
    elif S.ci == 1:
        k = out_back((t - CH[12][1][0]) / 0.25)
        bubble(c, 540, 650, 820, 200, (540, 480))
        place(c, B.noob(150, townie(77)), 290, 650, k)
        place(c, no_sign_parts(75)[1], 290, 650, k)
        place(c, text_sprite("= WALKING", 90, (20, 20, 30), 0), 650, 650, k)
    else:
        k = out_back((t - CH[12][2][0]) / 0.25)
        bubble(c, 540, 650, 600, 190, (540, 480))
        place(c, text_sprite("...", 150, (20, 20, 30), 0), 540, 660, max(0.01, k))


def sc_mayor(c, S):
    t = S.t
    d = ImageDraw.Draw(c)
    town(c, dusty=False)
    ph = ((t - LINE_T[13][0]) % BEAT) / BEAT
    lift = math.sin(math.pi * min(1, ph / 0.45)) if ph < 0.45 else 0.0
    d.polygon([(390, GROUND - 20), (690, GROUND - 20), (930, H), (150, H)], fill=(200, 24, 44))
    for yy in range(GROUND + 20, H, 110):
        d.line([(300, yy), (780, yy)], fill=(230, 60, 80), width=5)
    specs = [("car", 130, 520), ("taxi", 330, 500), ("heli", 540, 470), ("bus", 750, 500), ("police", 950, 520),
             ("ambulance", 170, 720), ("fire", 910, 720)]
    faces = ["cry", "heart", "cry", "heart", "cry", "heart", "cry"]
    for k, ((kind, x, y), f) in enumerate(zip(specs, faces)):
        place(c, veh(kind, 190, k, f, 1 if k % 2 else -1, 0, townie(50 + k)._replace(hat="party")),
              x, y - 40 * lift - 8 * math.sin(t * 2 + k))
    avatar(c, 540, GROUND + 10 - 24 * lift, 450, "walk", ph=math.pi * (t - LINE_T[13][0]) / BEAT, face="smile", look=GARY_KING)
    k = out_back((t - CH[13][0][0] - 0.1) / 0.3)
    rounded_label(c, "MAYOR GARY", 540, 320, 104, (255, 255, 255), (36, 90, 230), 0, 70,
                  scale=max(0.01, k) * (1 + 0.03 * math.sin(t * 8)), angle=-3)
    rng = random.Random(14)
    for i in range(34):  # confetti
        x = rng.randint(30, 1050)
        y = ((t * rng.uniform(160, 340) + rng.randint(0, 1900)) % 1900) - 100
        col = rng.choice([(255, 226, 0), (255, 52, 100), (60, 230, 160), (80, 160, 255), (255, 255, 255)])
        sx = x + 36 * math.sin(t * 3 + i)
        d.rectangle([sx, y, sx + 18, y + 10], fill=col)


def sc_cta(c, S):
    t = S.t
    avatar(c, 540, 880, 560, "dance", ph=t * 7, face="shades", look=GARY_KING, angle=math.sin(t * 6) * 4)
    rounded_label(c, "+ FOLLOW", 540, 1040, 120, (255, 255, 255), (255, 40, 90), 0, 60, scale=1 + 0.07 * math.sin(t * 8))
    rng = random.Random(9)
    for i in range(10):
        x = rng.randint(80, 1000)
        y = 1900 - ((t * 220 * rng.uniform(0.6, 1.3) + rng.randint(0, 1800)) % 1900)
        place(c, B.heart(80), x + 25 * math.sin(t * 2 + i), y)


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
    top, bot = SKY_YOYO[grav_off(t)] if s.scene == "yoyo" else SKY[s.scene]
    space, sd, sp = 0.0, -1, 1.0
    if s.scene == "physics" and t >= EV["shoot"]:  # the car punches out of the atmosphere
        space, sd, sp = clamp((t - EV["shoot"]) / 0.5), 1, 1 + 14 * clamp((t - EV["shoot"]) / 0.8)
    elif s.scene == "launch":
        space, sd, sp = 1.0, 1, 7.0
    img = B.sky_frame(t, top, bot, space, sd, sp)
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
        a = text_sprite("GRAVITY:", 50, (255, 255, 255), 0)
        b = text_sprite("OFF" if off else "ON", 50, (255, 80, 90) if off else (90, 230, 130), 0)
        pill = Image.new("RGBA", (a.width + b.width + 96, 92), (0, 0, 0, 0))
        pd = ImageDraw.Draw(pill)
        pd.rounded_rectangle([0, 0, pill.width - 1, 91], radius=18, fill=(26, 28, 34, 235), outline=(255, 255, 255, 70), width=3)
        pd.rounded_rectangle([14, 22, 40, 70], radius=6, fill=(225, 30, 55) if off else (40, 180, 90))
        pill.alpha_composite(a, (52, 22))
        pill.alpha_composite(b, (52 + a.width, 22))
        place(img, pill, 540, 150, 1 + 0.03 * math.sin(t * 10))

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


def print_script():
    for i, line in enumerate(LINES):
        print(f"line{i:02d}: " + " ".join(sp for _, sp in line))


if __name__ == "__main__":
    if "--script" in sys.argv:  # the narration, for recording your own voice
        print_script()
        sys.exit()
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
