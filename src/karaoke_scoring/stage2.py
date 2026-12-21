"""段階2：高さが分かっている合成音 → pYIN → 採点。段階1との差を出す。

実行： uv run python -m karaoke_scoring.stage2

- 段階1と同じ 12 ケースを、正弦波（2a）とノコギリ波（2b）で音にする
- 「雑音を薄く」だけは段階1と中身が違う：段階1は高さの細かい揺れ、段階2は
  お手本どおりの音に、ホワイトノイズを信号より 20dB 小さく混ぜる
- 音はいったん WAV（48kHz・16bit）に書き出し、それを読み直して調べる
  （段階3でスピーカーから鳴らすのと同じファイル）
- WAV の頭のチャープから曲の始まりを割り出し、それを曲の 0秒として採点する

出力（results/stage2/）：
- summary.csv：ケース × 波形ごとの点数・ずれ・段階1との差
- audio/<波形>/<ケース>.wav：作った音
- frames/<波形>/<ケース>.json：フレームごとの検出した高さとずれ
- plots/<波形>/<ケース>.png と overlay_<波形>.png：お手本と検出した線を重ねた図
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from . import stage1
from .cases import CASES, Case, exact
from .detect import detect_frames
from .melody import melody_notes
from .plot import save_overlay, save_overlay_grid
from .scoring import deviation_stats, frame_deviations, pitch_accuracy
from .synth import SONG_START_S, SR, Wave, render_song, song_start_from_chirp

STAGE = 2
RESULTS_DIR = Path("results") / f"stage{STAGE}"
NOISE_SNR_DB = 20.0
WAVES: dict[Wave, str] = {"sine": "正弦波", "saw": "ノコギリ波"}


@dataclass(frozen=True)
class AudioCase:
    case: Case
    pitch: object  # 音にする高さの関数
    noise_snr_db: float | None
    label: str


def audio_cases() -> list[AudioCase]:
    out = []
    for c in CASES:
        if c.id == "noise":
            out.append(AudioCase(c, exact, NOISE_SNR_DB, f"雑音を薄く（ホワイトノイズ SN比 {NOISE_SNR_DB:.0f}dB）"))
        else:
            out.append(AudioCase(c, c.pitch, None, c.label))
    return out


def evaluate(ac: AudioCase, wave: Wave, out_dir: Path = RESULTS_DIR) -> dict:
    y = render_song(ac.pitch, wave, noise_snr_db=ac.noise_snr_db)
    wav_path = out_dir / "audio" / wave / f"{ac.case.id}.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav_path, y, SR, subtype="PCM_16")

    y2, sr2 = sf.read(wav_path, dtype="float64")
    song_start = song_start_from_chirp(y2, sr2)
    frames = detect_frames(y2, sr2, song_start)

    notes = melody_notes()
    opts = ac.case.options
    acc = pitch_accuracy(frames, notes, **opts)
    stats = deviation_stats(frames, notes, **opts)
    devs = frame_deviations(frames, notes, **opts)
    return {
        "ac": ac,
        "wave": wave,
        "frames": frames,
        "devs": devs,
        "acc": acc,
        "stats": stats,
        "song_start_error_ms": (song_start - SONG_START_S) * 1000,
    }


def _fmt(x, digits=1):
    return "-" if x is None else f"{x:.{digits}f}"


def _pct(x):
    return f"{x * 100:.2f}%"


def _diff_pct(x):
    return f"{x * 100:+.2f}"


def main() -> int:
    s1 = {r["row"]["case_id"]: r["row"] for r in (stage1.evaluate(c) for c in CASES)}
    acs = audio_cases()
    results: dict[tuple[str, str], dict] = {}
    for wave in WAVES:
        for ac in acs:
            print(f"  {WAVES[wave]} / {ac.label} …", flush=True)
            results[(wave, ac.case.id)] = evaluate(ac, wave)

    # ---- 出力：CSV
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for (wave, cid), r in results.items():
        st = r["stats"]
        rows.append({
            "stage": f"2-{wave}",
            "case_id": cid,
            "label": r["ac"].label,
            "options": r["ac"].case.options_label(),
            "accuracy": r["acc"],
            "hits": st.hits,
            "total": st.total,
            "voiced": st.voiced,
            "unvoiced": st.unvoiced,
            "median_abs_cents": st.median_abs_cents,
            "mean_abs_cents": st.mean_abs_cents,
            "stage1_accuracy": s1[cid]["accuracy"],
            "diff_from_stage1": r["acc"] - s1[cid]["accuracy"],
            "song_start_error_ms": r["song_start_error_ms"],
        })
    with open(RESULTS_DIR / "summary.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 出力：frames と図
    notes = melody_notes()
    for wave in WAVES:
        (RESULTS_DIR / "frames" / wave).mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "plots" / wave).mkdir(parents=True, exist_ok=True)
        grid = []
        for ac in acs:
            r = results[(wave, ac.case.id)]
            dev_by_t = {f.t: d for f, _, d in r["devs"]}
            with open(RESULTS_DIR / "frames" / wave / f"{ac.case.id}.json", "w", encoding="utf-8") as fp:
                json.dump({
                    "case_id": ac.case.id, "label": ac.label, "wave": wave,
                    "options": ac.case.options,
                    "frames": [{"t": f.t, "hz": f.hz, "dev_cents": dev_by_t.get(f.t)} for f in r["frames"]],
                }, fp, ensure_ascii=False)
            title = f"{ac.label}　{_pct(r['acc'])}（段階1 {_pct(s1[ac.case.id]['accuracy'])}）"
            save_overlay(RESULTS_DIR / "plots" / wave / f"{ac.case.id}.png", r["frames"], notes,
                         truth=ac.pitch, title=f"[{WAVES[wave]}] {title}", options=ac.case.options)
            grid.append((r["frames"], notes, ac.pitch, title, ac.case.options))
        save_overlay_grid(RESULTS_DIR / f"overlay_{wave}.png", grid,
                          suptitle=f"段階2：{WAVES[wave]} → pYIN → 採点")

    # ---- ターミナルの表
    print(f"\n## 段階{STAGE}：合成音 → pYIN → 採点（差 = 段階2 − 段階1、ポイント）\n")
    print("| ケース | 段階1 | 正弦波 | 差 | ノコギリ波 | 差 |")
    print("|---|---:|---:|---:|---:|---:|")
    for ac in acs:
        cid = ac.case.id
        a1 = s1[cid]["accuracy"]
        rs, rw = results[("sine", cid)], results[("saw", cid)]
        print(f"| {ac.label} | {_pct(a1)} | {_pct(rs['acc'])} | {_diff_pct(rs['acc'] - a1)} "
              f"| {_pct(rw['acc'])} | {_diff_pct(rw['acc'] - a1)} |")

    print("\n### ずれ（声が出ていたフレームの |ずれ|、セント）と声なしのフレーム数\n")
    print("| ケース | 段階1 中央値/平均/声なし | 正弦波 | ノコギリ波 |")
    print("|---|---:|---:|---:|")
    for ac in acs:
        cid = ac.case.id
        r1 = s1[cid]
        cells = [f"{_fmt(r1['median_abs_cents'])} / {_fmt(r1['mean_abs_cents'])} / {r1['unvoiced']}"]
        for wave in WAVES:
            st = results[(wave, cid)]["stats"]
            cells.append(f"{_fmt(st.median_abs_cents)} / {_fmt(st.mean_abs_cents)} / {st.unvoiced}")
        print(f"| {ac.label} | " + " | ".join(cells) + " |")

    errs = [abs(r["song_start_error_ms"]) for r in results.values()]
    print(f"\nチャープから割り出した曲の始まりのずれ：最大 {max(errs):.3f} ミリ秒")
    print(f"出力：{RESULTS_DIR}/summary.csv, overlay_sine.png, overlay_saw.png ほか")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
