"""定跡ファイルから、指し切った時点の予想勝率（`bin/line_value` の結果）が低いラインを弾く。

    python3 -I scripts/openings/filter_by_value.py <rl_openings_v3.json> <line_value の結果.jsonl> \\
        --threshold 0.46 [--keep-first 37] [--only 37..591] --out <出力.json> [--report <表.md>]

- 値は `win`（価値ヘッドの値を勝率に直したものの、先手で指した場合と後手で指した場合の平均）
- `win` が `--threshold` 未満のラインを弾く。先頭の `--keep-first` 本（既定 37 = 第1版と同じ部分）は弾かない
- `--only LO..HI` を付けると、添字が LO 以上 HI 未満のラインだけを弾く対象にする（ネットが学習で見ていない
  新しいラインを弾く対象から外すとき）
- 残すラインの文字は元のファイルのまま写す。弾いたラインより後ろの添字は詰まる
"""
import argparse
import json
import sys

sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
from filter_by_winrate import split_entries  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("book")
    ap.add_argument("values")
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--keep-first", type=int, default=37)
    ap.add_argument("--only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    a = ap.parse_args()

    src = open(a.book, encoding="utf-8").read()
    lines = json.loads(src)["lines"]
    head, parts, tail = split_entries(src)
    assert len(parts) == len(lines), (len(parts), len(lines))
    lo, hi = (int(x) for x in a.only.split("..")) if a.only else (0, len(lines))

    vals = [json.loads(r) for r in open(a.values, encoding="utf-8") if r.strip()]
    if len(vals) != len(lines):
        sys.exit(f"結果の行数 {len(vals)} が定跡のライン数 {len(lines)} と違う（別の版の結果？）")
    for i, (v, l) in enumerate(zip(vals, lines)):
        if v["line"] != i or v["name"] != l.get("name"):
            sys.exit(f"ライン {i} の結果が定跡ファイルと合わない: {v['name']} / {l.get('name')}")

    drop = [i for i, v in enumerate(vals) if v["win"] < a.threshold and i >= a.keep_first and lo <= i < hi]
    dropped = set(drop)
    out = head + ",".join(p for i, p in enumerate(parts) if i not in dropped) + tail
    new = json.loads(out)
    assert new["lines"] == [l for i, l in enumerate(lines) if i not in dropped]
    open(a.out, "w", encoding="utf-8").write(out)
    print(f"{len(lines)} 本 → {len(new['lines'])} 本（弾いた {len(drop)} 本: {drop}）", file=sys.stderr)

    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(f"ネット {vals[0].get('net')}・閾値 {a.threshold}・先頭 {a.keep_first} 本は弾かない"
                    + (f"・弾く対象は添字 {lo}〜{hi - 1}" if a.only else "") + "。win は先後の平均\n\n")
            f.write("| # | ライン | 手数 | win | 先手 | 後手 | 判定 |\n|---|---|---|---|---|---|---|\n")
            for v in sorted(vals, key=lambda v: v["win"]):
                i = v["line"]
                verdict = "弾く" if i in dropped else ("残す（対象外）" if v["win"] < a.threshold else "残す")
                f.write(f"| {i} | {v['name']} | {v['len']} | {v['win']:.3f} | {(v['v_sente'] + 1) / 2:.3f} "
                        f"| {(v['v_gote'] + 1) / 2:.3f} | {verdict} |\n")


if __name__ == "__main__":
    main()
