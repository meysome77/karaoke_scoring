"""お手本と検出した線を重ねた図（PNG）。段階2以降で使う。

- 灰色の帯：お手本の音符と、当たりになる幅（±50セント）
- 細い灰色の線：本当に出した高さ（ケースの高さの関数）
- 青い線：ピッチ検出で得た高さ
- 赤い ×：外れたフレーム（音符の中で、帯の外か声なし）。声なしの外れは図の下端に並べる
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .scoring import Frame, Note, frame_deviations  # noqa: E402

DETECTED = "#257de0"
MISS = "#ec4647"
TRUTH = "#666666"
BAND = "#e4e4e4"
TEXT = "#191919"
TEXT_2 = "#666666"

_JP_FONTS = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "IPAexGothic", "IPAGothic"]


def _setup_fonts() -> None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in _JP_FONTS if f in have] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


_setup_fonts()

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _note_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def _hz_to_midi(hz: float) -> float:
    return 69 + 12 * math.log2(hz / 440)


def draw_overlay(
    ax,
    frames: Sequence[Frame],
    notes: Sequence[Note],
    *,
    truth: Callable[[float], float | None] | None = None,
    title: str = "",
    options: dict | None = None,
    tolerance: float = 50,
) -> None:
    options = options or {}
    latency = options.get("latency", 0.08)
    key_shift = options.get("key_shift", 0)

    for n in notes:
        target = n.note + key_shift
        ax.add_patch(
            plt.Rectangle(
                (n.start, target - tolerance / 100), n.end - n.start, 2 * tolerance / 100,
                facecolor=BAND, edgecolor="none", zorder=0,
            )
        )
        ax.plot([n.start, n.end], [target, target], color="#bdbdbd", lw=1, zorder=1)

    t_end = max(n.end for n in notes) + 0.3
    if truth is not None:
        ts, ms = [], []
        for i in range(int((t_end + latency) * 1000)):
            m = truth(i)
            ts.append(i / 1000 - latency)  # 検出した線と同じく、伴奏の時刻に直して描く
            ms.append(float("nan") if m is None else m)
        ax.plot(ts, ms, color=TRUTH, lw=0.9, zorder=3.5, label="出した高さ")  # 検出した線の上に細く重ねる

    # 検出した高さ（フレームの時刻は採点と同じく latency を引いた伴奏の時刻で描く）
    ts = [f.t - latency for f in frames]
    ms = [float("nan") if (f.hz is None or f.hz <= 0) else _hz_to_midi(f.hz) for f in frames]
    ax.plot(ts, ms, color=DETECTED, lw=2, zorder=3, label="検出した高さ")

    devs = frame_deviations(frames, notes, key_shift=key_shift, latency=latency,
                            octave_free=options.get("octave_free", True))
    finite = [m for m in ms if not math.isnan(m)] + [n.note + key_shift for n in notes]
    lo, hi = math.floor(min(finite)) - 1, math.ceil(max(finite)) + 1
    miss_v_t, miss_v_m, miss_u_t = [], [], []
    for f, n, d in devs:
        if d is None:
            miss_u_t.append(f.t - latency)
        elif not abs(d) <= tolerance:
            miss_v_t.append(f.t - latency)
            miss_v_m.append(_hz_to_midi(f.hz) if f.hz and f.hz > 0 else lo + 0.3)
    ax.scatter(miss_v_t, miss_v_m, marker="x", s=18, color=MISS, lw=1.2, zorder=4, label="外れ")
    ax.scatter(miss_u_t, [lo + 0.3] * len(miss_u_t), marker="x", s=18, color=MISS, lw=1.2, zorder=4)

    ax.set_xlim(0, t_end)
    ax.set_ylim(lo, hi)
    step = 1 if hi - lo <= 16 else 2
    ticks = list(range(lo, hi + 1, step))
    ax.set_yticks(ticks)
    ax.set_yticklabels([_note_name(m) for m in ticks], fontsize=7, color=TEXT_2)
    ax.tick_params(axis="x", labelsize=7, colors=TEXT_2)
    ax.set_xlabel("曲の時刻（秒）", fontsize=8, color=TEXT_2)
    ax.grid(axis="y", color="#f0f0f0", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")


def save_overlay(path, frames, notes, *, truth=None, title="", options=None) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
    draw_overlay(ax, frames, notes, truth=truth, title=title, options=options)
    ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_overlay_grid(path, items, *, suptitle: str = "", ncols: int = 3) -> None:
    """items：(frames, notes, truth, title, options) の並び。"""
    nrows = math.ceil(len(items) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 2.6 * nrows), dpi=120, squeeze=False)
    for ax, (frames, notes, truth, title, options) in zip(axes.flat, items):
        draw_overlay(ax, frames, notes, truth=truth, title=title, options=options)
    for ax in list(axes.flat)[len(items):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=9, frameon=False, ncol=3)
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)
