"""段階2：合成音とピッチ検出の確かめ。

段階2の点数は手計算できない（pYIN の中の計算による）。ここでは
「位置合わせが正しいこと」と「検出の振る舞いが分かっている範囲にあること」を確かめる。
librosa の版が変わって振る舞いが変われば、ここが落ちて気づける。
"""

import numpy as np
import pytest

from karaoke_scoring.cases import CASES_BY_ID, exact, shifted
from karaoke_scoring.detect import detect_frames
from karaoke_scoring.melody import melody_notes
from karaoke_scoring.scoring import deviation_stats, frame_deviations, pitch_accuracy
from karaoke_scoring.synth import SONG_START_S, SR, find_chirp, render_song, song_start_from_chirp


@pytest.fixture(scope="module")
def exact_sine():
    return render_song(exact, "sine")


@pytest.fixture(scope="module")
def exact_saw():
    return render_song(exact, "saw")


def test_chirp_found_exactly(exact_sine):
    assert song_start_from_chirp(exact_sine, SR) == pytest.approx(SONG_START_S, abs=0.5 / SR)


def test_chirp_found_after_unknown_delay(exact_sine):
    pad = 1234  # 25.7ミリ秒の遅れを足す
    y = np.concatenate([np.zeros(pad), exact_sine])
    assert find_chirp(y, SR) * SR == pytest.approx(0.2 * SR + pad, abs=0.5)


def test_chirp_found_with_noise():
    y = render_song(exact, "sine", noise_snr_db=20)
    assert song_start_from_chirp(y, SR) == pytest.approx(SONG_START_S, abs=0.5 / SR)


def test_frames_fall_between_note_boundaries(exact_sine):
    frames = detect_frames(exact_sine, SR, SONG_START_S)
    offsets = {round(f.t * 1000) % 10 for f in frames}
    assert offsets == {5}


def _misses_near_edges_only(frames, max_ms=20):
    for f, n, d in frame_deviations(frames, melody_notes(), latency=0):
        if d is None or abs(d) > 50:
            t = f.t * 1000
            assert min(t - n.start * 1000, n.end * 1000 - t) < max_ms, (f, n, d)


def test_exact_sine(exact_sine):
    frames = detect_frames(exact_sine, SR, SONG_START_S)
    acc = pitch_accuracy(frames, melody_notes(), latency=0)
    assert 0.95 <= acc < 1.0
    _misses_near_edges_only(frames)  # 外れは音符の境目（窓が2つの音にまたがる所）だけ


def test_exact_saw(exact_saw):
    frames = detect_frames(exact_saw, SR, SONG_START_S)
    assert pitch_accuracy(frames, melody_notes(), latency=0) >= 0.99
    _misses_near_edges_only(frames)


def test_pyin_returns_10_cent_steps():
    # +23セントの音は 10セント刻みに丸められる（resolution=0.1 半音）
    y = render_song(shifted(23), "saw")
    stats = deviation_stats(detect_frames(y, SR, SONG_START_S), melody_notes(), latency=0)
    assert stats.median_abs_cents == pytest.approx(20.0, abs=1e-6) or \
        stats.median_abs_cents == pytest.approx(30.0, abs=1e-6)


def test_plus70_stays_out(exact_sine):
    y = render_song(shifted(70), "saw")
    assert pitch_accuracy(detect_frames(y, SR, SONG_START_S), melody_notes(), latency=0) < 0.05


def test_pyin_flattens_vibrato_peaks():
    """±60セントのビブラートが、検出後は ±50 以内に収まる（段階2で点数が上がる理由）。"""
    case = CASES_BY_ID["vibrato"]
    y = render_song(case.pitch, "saw")
    frames = detect_frames(y, SR, SONG_START_S)
    s, e = 6.55, 7.95
    devs = [d for f, _, d in frame_deviations(frames, melody_notes(), latency=0)
            if s <= f.t < e and d is not None]
    assert max(abs(d) for d in devs) <= 50
    assert max(abs(d) for d in devs) >= 40  # 揺れ自体は残っている
