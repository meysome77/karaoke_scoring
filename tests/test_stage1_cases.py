"""段階1：手計算の期待値どおりに点数が出るか。

期待値と根拠は src/karaoke_scoring/cases.py の各ケース（expected と why）にある。
"""

import pytest

from karaoke_scoring.cases import CASES, FRAMES_IN_NOTES
from karaoke_scoring.melody import melody_notes
from karaoke_scoring.scoring import deviation_stats, pitch_accuracy


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_accuracy_matches_hand_calculation(case):
    acc = pitch_accuracy(case.frames(), melody_notes(), **case.options)
    assert acc == pytest.approx(case.expected.accuracy, abs=1e-12)


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_frame_counts(case):
    stats = deviation_stats(case.frames(), melody_notes(), **case.options)
    assert stats.total == case.expected.total == FRAMES_IN_NOTES
    assert stats.hits == case.expected.hits


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_deviation(case):
    stats = deviation_stats(case.frames(), melody_notes(), **case.options)
    exp = case.expected
    if exp.median_abs_cents is not None:
        assert stats.median_abs_cents == pytest.approx(exp.median_abs_cents, abs=1e-6)
    if exp.median_range is not None:
        lo, hi = exp.median_range
        assert lo <= stats.median_abs_cents <= hi
    if exp.mean_abs_cents is not None:
        assert stats.mean_abs_cents == pytest.approx(exp.mean_abs_cents, abs=1e-6)


def test_hand_numbers_spelled_out():
    """why に書いた数字そのものも確かめておく（式の書き間違い防止）。"""
    by = {c.id: c.expected for c in CASES}
    assert by["delay80"].hits == 700 - 10 * 8
    assert by["dropout"].hits == 700 - 50 - 50
    assert by["vibrato"].hits == 700 - (7 * 8 + 4)
    assert by["scoop"].hits == 700 - 4 * 11


def test_delay_unvoiced_frames():
    """遅れのケースで声なしになるのは、最初の E4 と休み明けの F4 の頭 8 フレームずつ。"""
    case = next(c for c in CASES if c.id == "delay80")
    stats = deviation_stats(case.frames(), melody_notes(), **case.options)
    assert stats.unvoiced == 16
