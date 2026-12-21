"""段階1・2で試すケース。

各ケースは「歌い手が、時刻 t（ミリ秒）にどの高さ（MIDI 番号、小数つき）を
出しているか」を返す関数で表す。声なしは None。

段階1では、この関数を 10ミリ秒ごとに読んでそのまま frames にする。
段階2では、同じ関数から音を作り、ピッチ検出に通す予定。

フレームの時刻は 5, 15, 25, … ミリ秒（10ミリ秒の区間の真ん中）にする。
音符の境目（10ミリ秒の倍数）にフレームがちょうど乗ると、0.37 − 0.08 のような
小数の引き算の誤差で、境目のどちら側に入るかが変わってしまうため。

期待値はすべて手計算。根拠は各ケースの why に書いた。
お手本の音符の区間に入るフレームは、どのケースも 700 個：
  500ms の音符 8 つ × 50 フレーム ＋ 1000ms × 1 × 100 ＋ 2000ms × 1 × 200 = 700
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

from .melody import MELODY_END_MS, MELODY_MS, note_at_ms
from .scoring import Frame

FRAME_MS = 10
FRAME_OFFSET_MS = 5
FRAMES_END_MS = MELODY_END_MS + 300  # 遅れのケースでも最後の音符を覆えるように
FRAMES_IN_NOTES = 700

PitchFn = Callable[[int], float | None]


def midi_to_hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def frame_times_ms() -> range:
    return range(FRAME_OFFSET_MS, FRAMES_END_MS, FRAME_MS)


def frames_from_pitch(pitch: PitchFn) -> list[Frame]:
    frames = []
    for t_ms in frame_times_ms():
        midi = pitch(t_ms)
        frames.append(Frame(t=t_ms / 1000, hz=None if midi is None else midi_to_hz(midi)))
    return frames


# ---------------------------------------------------------------------------
# 歌い手の高さの関数
# ---------------------------------------------------------------------------


def exact(t_ms: int) -> float | None:
    """お手本どおり。"""
    n = note_at_ms(t_ms)
    return None if n is None else float(n[2])


def shifted(cents: float) -> PitchFn:
    def pitch(t_ms: int) -> float | None:
        m = exact(t_ms)
        return None if m is None else m + cents / 100

    return pitch


def delayed(delay_ms: int) -> PitchFn:
    def pitch(t_ms: int) -> float | None:
        return exact(t_ms - delay_ms)

    return pitch


DROPOUT_MS = (2500, 4000)  # G4 の後半 ＋ 休み ＋ F4 全部


def dropout(t_ms: int) -> float | None:
    if DROPOUT_MS[0] <= t_ms < DROPOUT_MS[1]:
        return None
    return exact(t_ms)


VIBRATO_START_MS = 6500  # 最後の D4（6000〜8000）の、頭から 500ms 後に揺らし始める
VIBRATO_RATE_HZ = 5
VIBRATO_DEPTH_CENTS = 60


def vibrato(t_ms: int) -> float | None:
    m = exact(t_ms)
    if m is None or t_ms < VIBRATO_START_MS:
        return m
    phase = 2 * math.pi * VIBRATO_RATE_HZ * (t_ms - VIBRATO_START_MS) / 1000
    return m + VIBRATO_DEPTH_CENTS * math.sin(phase) / 100


SCOOP_NOTE_INDEXES = (0, 3, 4, 9)  # フレーズの頭と長い音：E4, G4(長), F4, D4(長)
SCOOP_MS = 150
SCOOP_FROM_CENTS = -200


def scoop(t_ms: int) -> float | None:
    """しゃくり：音符の頭で 200セント下から 150ms かけてまっすぐ正解へ上がる。"""
    n = note_at_ms(t_ms)
    if n is None:
        return None
    idx = MELODY_MS.index(n)
    tau = t_ms - n[0]
    if idx in SCOOP_NOTE_INDEXES and tau < SCOOP_MS:
        cents = SCOOP_FROM_CENTS * (1 - tau / SCOOP_MS)
        return n[2] + cents / 100
    return float(n[2])


NOISE_SEED = 20261221
NOISE_CENTS = 15


def noisy() -> PitchFn:
    """雑音（段階1では高さの細かい揺れ）：±15セントの一様な乱数。種は固定。"""
    rng = random.Random(NOISE_SEED)
    table = {t: rng.uniform(-NOISE_CENTS, NOISE_CENTS) for t in frame_times_ms()}

    def pitch(t_ms: int) -> float | None:
        m = exact(t_ms)
        return None if m is None else m + table[t_ms] / 100

    return pitch


# ---------------------------------------------------------------------------
# ケースの一覧
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Expected:
    hits: int
    total: int = FRAMES_IN_NOTES
    median_abs_cents: float | None = None  # None なら確かめない
    median_range: tuple[float, float] | None = None  # 乱数のケースは幅で確かめる
    mean_abs_cents: float | None = None

    @property
    def accuracy(self) -> float:
        return self.hits / self.total


@dataclass(frozen=True)
class Case:
    id: str
    label: str
    pitch: PitchFn
    expected: Expected
    why: str
    # pitch_accuracy に渡す設定。段階1は遅れを足していないので latency=0 が基本
    options: dict = field(default_factory=lambda: {"latency": 0.0})

    def frames(self) -> list[Frame]:
        return frames_from_pitch(self.pitch)

    def options_label(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.options.items())


def _scoop_misses_per_note() -> int:
    # τ = 5, 15, …, 145ms のフレームのずれ = −200 × (1 − τ/150)
    # −50 より下（外れ）になるのは τ < 112.5 → τ = 5〜105 の 11 フレーム
    return sum(1 for tau in range(5, SCOOP_MS, 10) if SCOOP_FROM_CENTS * (1 - tau / 150) < -50)


CASES: list[Case] = [
    Case(
        "exact", "お手本どおり", exact,
        Expected(hits=700, median_abs_cents=0.0, mean_abs_cents=0.0),
        "全フレームがずれ 0 → 700/700",
    ),
    Case(
        "plus20", "全体 +20セント", shifted(20),
        Expected(hits=700, median_abs_cents=20.0, mean_abs_cents=20.0),
        "20 ≤ 50 なので全部当たり → 700/700。点数は変わらず、ずれ 20 にだけ出る",
    ),
    Case(
        "plus30", "全体 +30セント", shifted(30),
        Expected(hits=700, median_abs_cents=30.0, mean_abs_cents=30.0),
        "30 ≤ 50 → 700/700",
    ),
    Case(
        "plus70", "全体 +70セント", shifted(70),
        Expected(hits=0, median_abs_cents=70.0, mean_abs_cents=70.0),
        "70 > 50 → 0/700",
    ),
    Case(
        "octave_down", "1オクターブ下", shifted(-1200),
        Expected(hits=700, median_abs_cents=0.0),
        "octaveFree=true なので −1200 は 0 に折りたたまれる → 700/700",
    ),
    Case(
        "octave_down_strict", "1オクターブ下", shifted(-1200),
        Expected(hits=0, median_abs_cents=1200.0, mean_abs_cents=1200.0),
        "octaveFree=false ではずれ 1200 のまま → 0/700",
        options={"latency": 0.0, "octave_free": False},
    ),
    Case(
        "delay80", "0.08秒遅れ（補正なし）", delayed(80),
        Expected(hits=620, median_abs_cents=0.0, mean_abs_cents=14400 / 684),
        "各音符の頭 8 フレーム（τ=5〜75ms）が前の音か無音のまま → 10音符×8 = 80 外れ → 620/700。"
        "うち最初の E4 と休み明けの F4 の頭 16 フレームは声なし。"
        "ずれの平均 = 8×(300+200+200+100+200+200+400+200) / 684",
    ),
    Case(
        "delay80_comp", "0.08秒遅れ（補正あり）", delayed(80),
        Expected(hits=700, median_abs_cents=0.0, mean_abs_cents=0.0),
        "latency=0.08 で遅れを引くとお手本どおりに戻る → 700/700",
        options={"latency": 0.08},
    ),
    Case(
        "dropout", "途中で無音", dropout,
        Expected(hits=600, median_abs_cents=0.0, mean_abs_cents=0.0),
        "2.5〜4.0秒が無音：G4 の後半 50 ＋ F4 全部 50 が外れ。休み（3.0〜3.5秒）は数えない → 600/700",
    ),
    Case(
        "vibrato", "ビブラート（±60セント・5Hz）", vibrato,
        Expected(hits=640, median_abs_cents=0.0),
        "1周期 200ms = 20 フレーム、位相 9°, 27°, … のうち |60·sin| > 50 は"
        " 63°, 81°, 99°, 117° と 243°〜297° の 8 フレーム。"
        "6.5〜8.0秒 = 7 周期（56 外れ）＋ 半周期 10 フレーム（4 外れ）= 60 外れ → 640/700",
    ),
    Case(
        "scoop", "しゃくり（4音符・−200セントから150ms）", scoop,
        Expected(hits=700 - 4 * _scoop_misses_per_note(), median_abs_cents=0.0),
        "ずれ −200×(1−τ/150) が −50 より下になるのは τ=5〜105ms の 11 フレーム。"
        "4 音符 × 11 = 44 外れ → 656/700",
    ),
    Case(
        "noise", "雑音を薄く（高さに ±15セントの揺れ）", noisy(),
        Expected(hits=700, median_range=(5.0, 10.0)),
        "|揺れ| ≤ 15 < 50 なので全部当たり → 700/700。ずれの中央値は約 7.5（乱数なので幅で確かめる）",
    ),
]

CASES_BY_ID = {c.id: c for c in CASES}
