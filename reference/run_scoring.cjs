// 標準入力の JSON（ケースの配列）を JS 原本の pitchAccuracy に通し、
// 結果の配列を JSON で標準出力に書く。Python との一致テスト専用。
// JSON では NaN / Infinity を書けないので、文字列 "NaN" などで受けて数に戻す。
const fs = require('fs');
const { pitchAccuracy } = require('./scoring.js');

const num = (v) =>
  v === 'NaN' ? NaN : v === 'Infinity' ? Infinity : v === '-Infinity' ? -Infinity : v;

const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = cases.map((c) =>
  pitchAccuracy(
    c.frames.map((f) => ({ t: f.t, hz: num(f.hz) })),
    c.notes,
    c.options,
  ),
);
process.stdout.write(JSON.stringify(out));
