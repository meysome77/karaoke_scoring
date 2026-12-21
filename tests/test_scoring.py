"""基準関数の Python 版の細かい振る舞い（JS に合わせた所）と、補助の指標。"""

import math

import pytest

from karaoke_scoring.cases import midi_to_hz
from karaoke_scoring.scoring import Frame, Note, deviation_stats, pitch_accuracy, to_note

NOTES = [Note(0.0, 0.1, 69)]  # A4 を 0〜0.1秒


def frames_at(hz):
    return [Frame(t=(k * 10 + 5) / 1000, hz=hz) for k in range(10)]


def test_to_note():
    assert to_note(440) == 69
    assert to_note(880) == pytest.approx(81)


def test_default_latency_is_008():
    # 既定の latency=0.08 は原本のまま。0〜0.1秒のフレームは 0.08 引くと
    # 区間に入るのが t=0.085, 0.095 の 2 つだけ
    assert pitch_accuracy(frames_at(440), NOTES) == 1.0
    stats = deviation_stats(frames_at(440), NOTES)
    assert stats.total == 2


@pytest.mark.parametrize("hz", [0.0, -100.0, math.nan])
def test_non_positive_and_nan_hz_count_as_miss_like_js(hz):
    # JS: log2(0) = -Infinity, log2(負) = NaN → どちらも外れとして数える
    for octave_free in (True, False):
        acc = pitch_accuracy(frames_at(hz), NOTES, latency=0, octave_free=octave_free)
        assert acc == 0.0


def test_none_is_unvoiced_miss():
    assert pitch_accuracy(frames_at(None), NOTES, latency=0) == 0.0


def test_negative_diff_octave_fold_uses_js_remainder():
    # −1300セント（1オクターブ＋半音下）は −100 に折りたたまれる（外れ）
    # −1230 は −30（当たり）
    assert pitch_accuracy(frames_at(midi_to_hz(69 - 13)), NOTES, latency=0) == 0.0
    assert pitch_accuracy(frames_at(midi_to_hz(69 - 12.3)), NOTES, latency=0) == 1.0


def test_key_shift():
    assert pitch_accuracy(frames_at(midi_to_hz(71)), NOTES, latency=0, key_shift=2) == 1.0


def test_stats_agree_with_accuracy():
    frames = frames_at(midi_to_hz(69.4))
    stats = deviation_stats(frames, NOTES, latency=0)
    assert stats.hits / stats.total == pitch_accuracy(frames, NOTES, latency=0)
    assert stats.median_abs_cents == pytest.approx(40)
