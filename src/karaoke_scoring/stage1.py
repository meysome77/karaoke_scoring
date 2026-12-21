"""段階1：手で作った frames を基準の採点関数に渡し、表にする。

実行： uv run python -m karaoke_scoring.stage1

出力：
- ターミナルに Markdown の表
- results/stage1/summary.csv（後の段階と並べる・図を描くための元データ）
- results/stage1/frames/<ケース>.json（フレームごとの高さとずれ）
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .cases import CASES, Case
from .melody import melody_notes
from .scoring import deviation_stats, frame_deviations, pitch_accuracy

STAGE = 1
RESULTS_DIR = Path("results") / f"stage{STAGE}"


def _fmt(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def evaluate(case: Case) -> dict:
    frames = case.frames()
    notes = melody_notes()
    opts = case.options
    acc = pitch_accuracy(frames, notes, **opts)
    dev_opts = {k: v for k, v in opts.items() if k != "tolerance"}
    stats = deviation_stats(frames, notes, **opts)
    devs = frame_deviations(frames, notes, **dev_opts)
    exp = case.expected
    return {
        "case": case,
        "frames": frames,
        "devs": devs,
        "row": {
            "stage": STAGE,
            "case_id": case.id,
            "label": case.label,
            "options": case.options_label(),
            "accuracy": acc,
            "hits": stats.hits,
            "total": stats.total,
            "voiced": stats.voiced,
            "unvoiced": stats.unvoiced,
            "median_abs_cents": stats.median_abs_cents,
            "mean_abs_cents": stats.mean_abs_cents,
            "expected_accuracy": exp.accuracy,
            "matches_expected": math.isclose(acc, exp.accuracy, abs_tol=1e-12),
        },
    }


def write_outputs(results: list[dict], out_dir: Path = RESULTS_DIR) -> None:
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    rows = [r["row"] for r in results]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in results:
        dev_by_t = {f.t: d for f, _, d in r["devs"]}
        data = {
            "case_id": r["case"].id,
            "label": r["case"].label,
            "options": r["case"].options,
            "frames": [
                {"t": f.t, "hz": f.hz, "dev_cents": dev_by_t.get(f.t)} for f in r["frames"]
            ],
        }
        with open(out_dir / "frames" / f"{r['case'].id}.json", "w", encoding="utf-8") as fp:
            json.dump(data, fp, ensure_ascii=False)


def render_table(results: list[dict]) -> str:
    head = "| ケース | 設定 | 音程正確率 | 当たり/全体 | 声なし | ずれ中央値(セント) | ずれ平均(セント) | 期待値 | 一致 |"
    sep = "|---|---|---:|---:|---:|---:|---:|---:|:---:|"
    lines = [head, sep]
    for r in results:
        x = r["row"]
        lines.append(
            f"| {x['label']} | {x['options']} | {x['accuracy'] * 100:.2f}% "
            f"| {x['hits']}/{x['total']} | {x['unvoiced']} "
            f"| {_fmt(x['median_abs_cents'])} | {_fmt(x['mean_abs_cents'])} "
            f"| {x['expected_accuracy'] * 100:.2f}% | {'○' if x['matches_expected'] else '×'} |"
        )
    return "\n".join(lines)


def main() -> int:
    results = [evaluate(c) for c in CASES]
    write_outputs(results)
    print(f"## 段階{STAGE}：手で作った frames → 採点関数\n")
    print(render_table(results))
    print(f"\n出力：{RESULTS_DIR}/summary.csv, {RESULTS_DIR}/frames/*.json")
    ok = all(r["row"]["matches_expected"] for r in results)
    print("期待値と全部一致" if ok else "期待値と合わないケースがある")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
