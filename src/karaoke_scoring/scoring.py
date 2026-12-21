"""基準の採点関数（reference/scoring.js の Python 版）と、補助の指標。

pitch_accuracy は JS 原本と同じ答えを返すことを目的にした書き写し。
JS と Python で振る舞いが違う所は、JS に合わせている。

- JS の ``%`` は割られる数の符号を残す（Python の ``math.fmod`` と同じ）。
  Python の ``%`` は割る数の符号になるので使わない。
- JS の ``Math.log2(0)`` は -Infinity、負の数は NaN を返す。Python の
  ``math.log2`` は例外を出すので、JS と同じ値を返す ``_log2_js`` を使う。
- JS の ``Infinity % 1200`` は NaN。Python の ``math.fmod(inf, 1200)`` は
  例外を出すので、有限でない値は NaN にする。
- JS の ``f.hz == null`` は null（Python の None）だけを声なしとみなす。
  NaN は声ありとして進み、比較で外れになる。Python も同じにしている。

一致は tests/test_js_parity.py で、Node で原本を動かして確かめる。
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Frame:
    """10ミリ秒ごとの1点。t は秒、hz は高さ（声なしは None）。"""

    t: float
    hz: float | None


@dataclass(frozen=True)
class Note:
    """お手本の音符。start・end は秒（start を含み end を含まない）、note は MIDI 番号。"""

    start: float
    end: float
    note: float


def _log2_js(x: float) -> float:
    if x > 0:
        return math.log2(x)
    if x == 0:
        return -math.inf
    return math.nan  # 負の数・NaN


def _fmod_js(a: float, b: float) -> float:
    if not math.isfinite(a):
        return math.nan
    return math.fmod(a, b)


def to_note(hz: float) -> float:
    """高さ（Hz）を MIDI 番号（小数つき）にする。JS: toNote"""
    return 69 + 12 * _log2_js(hz / 440)


def pitch_accuracy(
    frames: Sequence[Frame],
    notes: Sequence[Note],
    *,
    key_shift: float = 0,
    latency: float = 0.08,
    tolerance: float = 50,
    octave_free: bool = True,
) -> float:
    """音程正確率（0〜1）。JS: pitchAccuracy（引数名だけ Python 流）"""
    total = 0
    hit = 0
    for n in notes:
        target = n.note + key_shift  # キー変更したら正解もずらす
        for f in frames:
            t = f.t - latency  # 遅れを引いて伴奏の時刻に直す
            if t < n.start or t >= n.end:
                continue
            total += 1
            if f.hz is None:
                continue  # 声が出ていない＝外れ
            diff = (to_note(f.hz) - target) * 100  # 正解とのずれ（セント）
            if octave_free:  # オクターブ違いを同じ音に
                diff = _fmod_js(_fmod_js(diff, 1200) + 1800, 1200) - 600
            if abs(diff) <= tolerance:
                hit += 1
    return hit / total if total else 0


# ---------------------------------------------------------------------------
# 補助の指標（基準の点数とは別に表示する）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeviationStats:
    """音符の区間に入るフレームの、正解とのずれ（セント）のまとめ。

    基準の点数は「±tolerance 以内か」しか見ないので、+20セントのような小さな
    ずれは点数に出ない。それを見えるようにするための値。
    """

    total: int  # 音符の区間に入ったフレーム数（基準の点数の分母と同じ）
    voiced: int  # そのうち声があったフレーム数
    hits: int  # そのうち ±tolerance 以内だったフレーム数（基準の点数の分子と同じ）
    median_abs_cents: float | None  # 声があったフレームの |ずれ| の中央値
    mean_abs_cents: float | None  # 同じく平均

    @property
    def unvoiced(self) -> int:
        return self.total - self.voiced


def frame_deviations(
    frames: Iterable[Frame],
    notes: Sequence[Note],
    *,
    key_shift: float = 0,
    latency: float = 0.08,
    octave_free: bool = True,
) -> list[tuple[Frame, Note, float | None]]:
    """フレームごとのずれ（セント）。pitch_accuracy と同じ規則で区間・ずれを決める。

    戻り値は (フレーム, 音符, ずれ) の並び。声なしのずれは None。
    """
    frames = list(frames)
    out: list[tuple[Frame, Note, float | None]] = []
    for n in notes:
        target = n.note + key_shift
        for f in frames:
            t = f.t - latency
            if t < n.start or t >= n.end:
                continue
            if f.hz is None:
                out.append((f, n, None))
                continue
            diff = (to_note(f.hz) - target) * 100
            if octave_free:
                diff = _fmod_js(_fmod_js(diff, 1200) + 1800, 1200) - 600
            out.append((f, n, diff))
    return out


def deviation_stats(
    frames: Iterable[Frame],
    notes: Sequence[Note],
    *,
    key_shift: float = 0,
    latency: float = 0.08,
    tolerance: float = 50,
    octave_free: bool = True,
) -> DeviationStats:
    devs = frame_deviations(
        frames, notes, key_shift=key_shift, latency=latency, octave_free=octave_free
    )
    voiced = [abs(d) for _, _, d in devs if d is not None]
    hits = sum(1 for d in voiced if d <= tolerance)  # NaN は外れ（JS と同じ）
    finite = [d for d in voiced if math.isfinite(d)]
    return DeviationStats(
        total=len(devs),
        voiced=len(voiced),
        hits=hits,
        median_abs_cents=statistics.median(finite) if finite else None,
        mean_abs_cents=statistics.fmean(finite) if finite else None,
    )
