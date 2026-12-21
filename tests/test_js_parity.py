"""Python 版の pitch_accuracy が、JS 原本（reference/scoring.js）と同じ値を返すか。

Node で原本を動かし、結果の小数が完全に一致すること（== で比べる）を確かめる。
- 段階1の全ケース
- 乱数で作ったケース 300 個（境目ちょうどの時刻、±50セントちょうど、
  オクターブ違い、0Hz・負・NaN、いろいろな設定を混ぜる）
Node が無い環境では飛ばす。
"""

import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from karaoke_scoring.cases import CASES, midi_to_hz
from karaoke_scoring.melody import melody_notes
from karaoke_scoring.scoring import Frame, Note, pitch_accuracy

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "reference" / "run_scoring.cjs"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node が見つからない")

JS_OPTION_NAMES = {
    "key_shift": "keyShift",
    "latency": "latency",
    "tolerance": "tolerance",
    "octave_free": "octaveFree",
}


def _hz_to_json(hz):
    if hz is None:
        return None
    if math.isnan(hz):
        return "NaN"
    if math.isinf(hz):
        return "Infinity" if hz > 0 else "-Infinity"
    return hz


def _to_js_case(frames, notes, options):
    return {
        "frames": [{"t": f.t, "hz": _hz_to_json(f.hz)} for f in frames],
        "notes": [{"start": n.start, "end": n.end, "note": n.note} for n in notes],
        "options": {JS_OPTION_NAMES[k]: v for k, v in options.items()},
    }


def run_js(cases):
    payload = json.dumps([_to_js_case(*c) for c in cases])
    out = subprocess.run(
        [NODE, str(RUNNER)], input=payload, capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


def test_stage1_cases_match_js():
    notes = melody_notes()
    cases = [(c.frames(), notes, c.options) for c in CASES]
    js = run_js(cases)
    py = [pitch_accuracy(f, n, **o) for f, n, o in cases]
    assert py == js


def test_default_options_match_js():
    notes = melody_notes()
    cases = [(c.frames(), notes, {}) for c in CASES]
    assert [pitch_accuracy(f, n) for f, n, _ in cases] == run_js(cases)


def _random_case(rng: random.Random):
    notes = []
    t = rng.choice([0.0, 0.05, 0.1])
    for _ in range(rng.randint(1, 5)):
        dur = rng.choice([0.1, 0.25, 0.5, rng.uniform(0.05, 0.6)])
        notes.append(Note(t, t + dur, rng.choice([rng.randint(40, 84), rng.uniform(40, 84)])))
        t += dur + rng.choice([0.0, 0.0, 0.1, rng.uniform(0, 0.2)])
    end = t + 0.2

    options = {}
    if rng.random() < 0.7:
        options["latency"] = rng.choice([0.0, 0.08, 0.05, rng.uniform(-0.05, 0.2)])
    if rng.random() < 0.5:
        options["key_shift"] = rng.choice([0, 2, -3, rng.uniform(-5, 5)])
    if rng.random() < 0.5:
        options["tolerance"] = rng.choice([25, 50, 100, rng.uniform(0, 120)])
    if rng.random() < 0.5:
        options["octave_free"] = rng.random() < 0.5

    key = options.get("key_shift", 0)
    frames = []
    grid = rng.random() < 0.5
    k = 0
    while True:
        ft = round(k * 0.01, 10) if grid else rng.uniform(0, end)
        k += 1
        if ft > end or k > 300:
            break
        r = rng.random()
        base = rng.choice(notes).note + key
        if r < 0.1:
            hz = None
        elif r < 0.13:
            hz = rng.choice([0.0, -50.0, math.nan])
        elif r < 0.35:
            hz = midi_to_hz(base + rng.choice([-24, -12, 12, 24, -13, 11.5]))
        elif r < 0.5:
            hz = midi_to_hz(base + rng.choice([-0.5, 0.5, -1.0, 1.0, 6.0, -6.0]))
        elif r < 0.75:
            hz = midi_to_hz(base + rng.uniform(-1, 1))
        else:
            hz = rng.uniform(30, 3000)
        frames.append(Frame(ft, hz))
    return frames, notes, options


def test_random_cases_match_js():
    rng = random.Random(1234)
    cases = [_random_case(rng) for _ in range(300)]
    js = run_js(cases)
    py = [pitch_accuracy(f, n, **o) for f, n, o in cases]
    mismatches = [(i, p, j) for i, (p, j) in enumerate(zip(py, js)) if p != j]
    assert not mismatches
