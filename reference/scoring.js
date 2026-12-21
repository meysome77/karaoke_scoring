// 基準の採点関数（JS 原本）
// 出典：マイラーニングノーツ「カラオケ⑨ 採点アルゴリズムを組み立てる」の
//       toNote と pitchAccuracy を、1文字も変えずに写したもの。
// Python 版（src/karaoke_scoring/scoring.py）がこれと同じ答えを返すことを
// tests/test_js_parity.py で確かめる。ここは書き換えない。

const toNote = (hz) => 69 + 12 * Math.log2(hz / 440);

// frames: 10ミリ秒ごとの { t: 秒, hz: 高さ or null }
// notes:  お手本 { start, end, note }
function pitchAccuracy(frames, notes, { keyShift = 0, latency = 0.08, tolerance = 50, octaveFree = true } = {}) {
  let total = 0, hit = 0;
  for (const n of notes) {
    const target = n.note + keyShift;               // キー変更したら正解もずらす
    for (const f of frames) {
      const t = f.t - latency;                       // 遅れを引いて伴奏の時刻に直す
      if (t < n.start || t >= n.end) continue;
      total++;
      if (f.hz == null) continue;                    // 声が出ていない＝外れ
      let diff = (toNote(f.hz) - target) * 100;      // 正解とのずれ（セント）
      if (octaveFree) diff = ((diff % 1200) + 1800) % 1200 - 600; // オクターブ違いを同じ音に
      if (Math.abs(diff) <= tolerance) hit++;
    }
  }
  return total ? hit / total : 0;                    // 音程正確率（0〜1）
}

// ---- ここから下は Node から呼ぶための追加（原本にはない） ----
module.exports = { toNote, pitchAccuracy };
