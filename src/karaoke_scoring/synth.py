"""段階2：高さが分かっている合成音を作る。

1つの WAV ファイルの中身（時刻は秒）：

    0.000〜0.200  無音
    0.200〜0.300  チャープ（300→3000Hz に上がる音。位置合わせの目印）
    0.300〜1.005  無音
    1.005〜       歌（cases.py の高さの関数をそのまま音にする。曲の 0秒 = ファイルの 1.005秒）

- 曲の始まりを 1.005秒にしているのは、pYIN のフレーム（10ミリ秒ごと）が
  曲の時刻で 5, 15, 25 … ミリ秒に来るようにするため（段階1と同じ理由）。
- 段階2では、チャープからこの位置を割り出せることも確かめる。段階3では
  録音の中のチャープを探して、遅れを測る（同じファイルをスピーカーで鳴らす）。
"""

from __future__ import annotations

import math
from typing import Callable, Literal

import numpy as np

from .cases import FRAMES_END_MS, midi_to_hz

SR = 48000

CHIRP_START_S = 0.200
CHIRP_DUR_S = 0.100
CHIRP_F0 = 300.0
CHIRP_F1 = 3000.0
SONG_START_S = 1.005
TAIL_S = 0.300
LEVEL = 0.5  # 歌とチャープの一番大きい所（0dBFS = 1.0）
FADE_MS = 5  # 声の出だし・終わりのプチッという音を避けるための丸め
SAW_HARMONICS = 40  # ノコギリ波の倍音の数（A4 付近でも 18kHz 程度で止まる＝折り返し雑音なし）
NOISE_SEED = 20261221

Wave = Literal["sine", "saw"]
PitchFn = Callable[[float], float | None]


def chirp(sr: int = SR) -> np.ndarray:
    """位置合わせ用のチャープ（周波数がまっすぐ上がる音）。両端は丸める。"""
    n = int(round(CHIRP_DUR_S * sr))
    t = np.arange(n) / sr
    k = (CHIRP_F1 - CHIRP_F0) / CHIRP_DUR_S
    y = np.sin(2 * np.pi * (CHIRP_F0 * t + 0.5 * k * t**2))
    return (LEVEL * y * np.hanning(n)).astype(np.float64)


def _song_pitch_per_sample(pitch: PitchFn, n: int, sr: int) -> np.ndarray:
    """歌の部分の各サンプルの高さ（MIDI）。声なしは NaN。"""
    out = np.empty(n)
    for i in range(n):
        m = pitch(i * 1000 / sr)  # 曲の時刻（ミリ秒、小数）
        out[i] = math.nan if m is None else m
    return out


def render_song(
    pitch: PitchFn,
    wave: Wave,
    *,
    sr: int = SR,
    noise_snr_db: float | None = None,
) -> np.ndarray:
    """1つのケースを、チャープ＋歌の WAV 用の波形（-1〜1）にする。"""
    song_n = int(round(FRAMES_END_MS / 1000 * sr))
    midi = _song_pitch_per_sample(pitch, song_n, sr)
    voiced = ~np.isnan(midi)
    hz = np.where(voiced, midi_to_hz(np.where(voiced, midi, 69.0)), 0.0)
    phase = 2 * np.pi * np.cumsum(hz) / sr  # 高さが変わっても波がつながるよう、位相を積み上げる

    if wave == "sine":
        tone = np.sin(phase)
    elif wave == "saw":
        tone = sum(np.sin(k * phase) / k for k in range(1, SAW_HARMONICS + 1))
    else:
        raise ValueError(wave)
    tone = tone / np.max(np.abs(tone))

    fade = np.hanning(int(sr * FADE_MS / 1000) + 2)[1:-1]
    env = np.convolve(voiced.astype(float), fade / fade.sum(), mode="same")
    song = LEVEL * tone * env

    total_n = int(round((SONG_START_S + FRAMES_END_MS / 1000 + TAIL_S) * sr))
    y = np.zeros(total_n)
    c = chirp(sr)
    c0 = int(round(CHIRP_START_S * sr))
    y[c0 : c0 + len(c)] = c
    s0 = int(round(SONG_START_S * sr))
    y[s0 : s0 + song_n] = song

    if noise_snr_db is not None:
        # 雑音の大きさは「声が出ている所の音の大きさ」から決める。ファイル全体に混ぜる
        signal_rms = float(np.sqrt(np.mean(song[voiced] ** 2)))
        noise_rms = signal_rms / (10 ** (noise_snr_db / 20))
        rng = np.random.default_rng(NOISE_SEED)
        y = y + rng.normal(0.0, noise_rms, size=y.shape)

    peak = np.max(np.abs(y))
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y


def find_chirp(y: np.ndarray, sr: int) -> float:
    """波形の中からチャープを探し、その始まりの時刻（秒）を返す。

    チャープの形との相互相関が一番大きい位置を、サンプル単位で返す。
    """
    from scipy.signal import correlate

    c = chirp(sr)
    corr = correlate(y, c, mode="valid", method="fft")
    return int(np.argmax(corr)) / sr


def song_start_from_chirp(y: np.ndarray, sr: int) -> float:
    """チャープの位置から、曲の 0秒がファイルの何秒目かを割り出す。"""
    return find_chirp(y, sr) + (SONG_START_S - CHIRP_START_S)
