"""定跡ファイルの各ラインの手順を組み替える（相手の陣に触れる手の手前で切る → 前へ出る手を後回し → 重なりをまとめる）。

    python3 -I scripts/openings/reorder_lines.py <元の定跡.json> --out <出力.json> [--report <表.md>]

1. **切る**: 相手の初期配置の駒に触れる手（3段目の歩を取る手など）の手前で切る。`rl::forced::quiet_prefix` と同じ規則で、
   実行時にも切られていたものをファイルからも落とす
2. **組み替える**: 行き先が 5段目より前（先手視点の 1〜5段）の手を後回しにし、行き先が 6〜9段目の手を先に指す。
   指し終えた形（自駒の配置）と、同じ駒の手の順は変えない。前へ出る手が先でないと指せない後ろの手
   （例: 飛車が 2六へ出るには 2五歩が先）は、要る前進だけを先に指す。並べ方が複数あれば元の順に近いもの
3. **まとめる**: 指し終えた形と手数が同じラインは1本にする（手順前後だけの違い。`select_lines.py` の「同じ形」と同じ数え方）。
   残すのは先に出てくるライン。`weight` は足し合わせる（無いラインは 1 と数え、足す必要が無ければ書かない）

ほかのラインの途中までと同じになるラインは、止める場所が違う別の定跡なのでまとめない（表に数だけ出す）。
まとめると後ろの添字が詰まるので、元のファイルの添字とは合わない。
"""
import argparse
import collections
import functools
import json
import sys

sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
from extract_openings import formations  # noqa: E402
from filter_by_winrate import split_entries  # noqa: E402

FORWARD_RANKS = "abcde"  # 1〜5段
START = {f"{f}{r}" for f in range(1, 10) for r in "gi"} | {"8h", "2h"}  # 自駒の初期配置


def between(mv):
    """通り道のマス（両端を除く。桂の跳びは空）"""
    f0, r0, f1, r1 = int(mv[0]), ord(mv[1]), int(mv[2]), ord(mv[3])
    df, dr = f1 - f0, r1 - r0
    if df and dr and abs(df) != abs(dr):
        return set()
    sf, sr = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
    return {f"{f0 + sf * k}{chr(r0 + sr * k)}" for k in range(1, max(abs(df), abs(dr)))}


def opponent_home(sq):
    return sq[1] in "ac" or sq in ("2b", "8b")


def cut(line):
    out = []
    for mv in line:
        if any(opponent_home(sq) for sq in between(mv) | {mv[2:4]}):
            break
        out.append(mv)
    return out


def is_forward(mv):
    return mv[3] in FORWARD_RANKS


def reorder(line):
    """同じ駒の手の順を守って指せる並べ方のうち、前へ出る手がいちばん後ろに来るもの（同じなら元の順に近いもの）"""
    n = len(line)
    full = (1 << n) - 1
    path = [between(m) for m in line]
    # prev[j] = 同じ駒の1つ前の手（無ければ None）
    prev, last_at = [], {}
    for j, m in enumerate(line):
        prev.append(last_at.pop(m[:2], None))
        last_at[m[2:4]] = j
    start = set(START)

    @functools.lru_cache(maxsize=None)
    def best(done):
        """残りの手の（前へ出る手かどうかの列, 添字の列）の最小。指し切れなければ None"""
        if done == full:
            return (), ()
        occ = set(start)
        for i in range(n):
            if done >> i & 1:
                occ.discard(line[i][:2])
                occ.add(line[i][2:4])
        ready = [j for j in range(n) if not done >> j & 1 and (prev[j] is None or done >> prev[j] & 1)
                 and not occ & (path[j] | {line[j][2:4]})]
        for forward in (False, True):
            found = []
            for j in ready:
                if is_forward(line[j]) == forward and (r := best(done | 1 << j)) is not None:
                    found.append(((forward, *r[0]), (j, *r[1])))
            if found:
                return min(found)
        return None

    # 盤は「指した手の集合」だけで決まる（同じ駒の手の順を守るため）。occ は添字の順に動かして作る
    out = [line[i] for i in best(0)[1]]
    a, b = formations(line), formations(out)
    assert len(a) == len(b) == n and a[-1] == b[-1], (line, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("book")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    a = ap.parse_args()

    src = open(a.book, encoding="utf-8").read()
    doc = json.loads(src)
    head, _, tail = split_entries(src)

    groups = collections.OrderedDict()  # (手数, 最後の形) → [(添字, 元のライン, 切った手順, 組み替えた手順)]
    for i, l in enumerate(doc["lines"]):
        quiet = cut(l["moves"])
        assert quiet, f"ライン {i}: 切ると 0 手になる"
        new = reorder(quiet)
        groups.setdefault((len(new), formations(new)[-1]), []).append((i, l, quiet, new))

    lines = []
    for members in groups.values():
        _, l, _, moves = members[0]
        l = {**l, "moves": moves}
        if len(members) > 1:
            l["weight"] = round(sum(m[1].get("weight", 1.0) for m in members), 2)
        lines.append(l)
    entries = ["\n    {\n" + ",\n".join(f"      {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in l.items())
               + "\n    }" for l in lines]
    out = head + ",".join(entries) + tail
    new_doc = json.loads(out)
    assert new_doc["lines"] == lines and {**new_doc, "lines": 0} == {**doc, "lines": 0}
    open(a.out, "w", encoding="utf-8").write(out)

    all_m = [m for g in groups.values() for m in g]
    n_cut = sum(len(m[2]) < len(m[1]["moves"]) for m in all_m)
    changed = [m for m in all_m if m[2] != m[3]]
    merged = [g for g in groups.values() if len(g) > 1]
    exact = sum(len(g) - len({tuple(m[3]) for m in g}) for g in merged)
    already = len(all_m) - len({(len(m[2]), formations(m[2])[-1]) for m in all_m})
    prefixes = {tuple(l["moves"][:k]) for l in lines for k in range(1, len(l["moves"]))}
    n_prefix = sum(tuple(l["moves"]) in prefixes for l in lines)
    summary = (f"{len(all_m)} 本 → {len(lines)} 本。末尾を切った {n_cut} 本・手順が変わった {len(changed)} 本・"
               f"まとめて減った {len(all_m) - len(lines)} 本（{len(merged)} 組。うち手順まで同じ {exact} 本、"
               f"組み替え前から最後の形が同じ {already} 本）・ほかのラインの途中までと同じ {n_prefix} 本")
    print(summary, file=sys.stderr)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(f"{summary}\n\n## まとめたライン\n\n| 残したライン | まとめたライン | 手順 |\n|---|---|---|\n")
            for g in merged:
                f.write(f"| {g[0][0]} {g[0][1]['name']} | " + "<br>".join(f"{m[0]} {m[1]['name']}" for m in g[1:])
                        + f" | {' '.join(g[0][3])} |\n")
            f.write("\n## 手順が変わったライン\n\n| # | ライン | 前（切った後） | 後 |\n|---|---|---|---|\n")
            for i, l, q, new in sorted(changed, key=lambda m: m[0]):
                f.write(f"| {i} | {l['name']} | {' '.join(q)} | {' '.join(new)} |\n")


if __name__ == "__main__":
    main()
