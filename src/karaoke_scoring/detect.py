"""ピッチ検出（pYIN）で、音の波形から frames（10ミリ秒ごとの {t, hz}）を作る。

段階2〜4はすべてここを通す。設定を変えると全段階の結果が変わるので、ここに集める。

- 16kHz に変換してから調べる（10ミリ秒 = 160 サンプルでちょうど割り切れる）
- 1回に見る長さ 1024 サンプル = 64ミリ秒
- 調べる範囲 C2〜C6（65〜1047Hz）
- 高さの刻み（resolution）は librosa の初期値 0.1半音 = 10セント。
  pYIN はこの刻みに丸めた高さを返す（例：+23セントの音 → +30セント）。
  1セント刻みにもできるが、20倍以上遅く、数セントの偏りも残ったので初期値のままにした。
- フレームの時刻は「分析する範囲の真ん中」（librosa の center=True）
"""

from __future__ import annotations

import numpy as np

from .scoring import Frame

ANALYSIS_SR = 16000
HOP = 160
FRAME_LENGTH = 1024
FMIN_NOTE = "C2"
FMAX_NOTE = "C6"
RESOLUTION = 0.1


def detect_frames(y: np.ndarray, sr: int, song_start_s: float) -> list[Frame]:
    """波形 y（サンプリング周波数 sr）を pYIN にかけ、曲の時刻の frames にする。

    song_start_s：曲の 0秒が、波形の何秒目か。frames の t はそこからの秒数。
    """
    import librosa

    if sr != ANALYSIS_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=ANALYSIS_SR)
    f0, voiced, _ = librosa.pyin(
        y,
        sr=ANALYSIS_SR,
        fmin=librosa.note_to_hz(FMIN_NOTE),
        fmax=librosa.note_to_hz(FMAX_NOTE),
        frame_length=FRAME_LENGTH,
        hop_length=HOP,
        resolution=RESOLUTION,
    )
    frames = []
    for k, (hz, v) in enumerate(zip(f0, voiced)):
        t = k * HOP / ANALYSIS_SR - song_start_s
        frames.append(Frame(t=t, hz=float(hz) if v and np.isfinite(hz) else None))
    return frames
