"""2つの定跡ファイルの「全体の勝率」の差を、`bin/line_eval` のラインごとの成績から出す。

    python3 -I scripts/openings/compare_books.py <前.json> <後.json> <line_eval の結果.jsonl...> \\
        [--draw uniform|weight] [--root .]
    python3 -I scripts/openings/compare_books.py <前.json> <後.json> --plan 8000

- 定跡の勝率 = 毎局1本引いて指したときの成績の期待値 = ラインごとの成績の、引く確率での加重平均。
  差は Σ(後で引く確率 − 前で引く確率)×成績 なので、**両方に同じ確率で入っているラインは打ち消し合い、測らなくてよい**。
  定跡どうしを丸ごと対局させるより、同じ精度に要る局数がずっと少ない（差のある部分だけに局を使える）
- 結果の行は `book` と `line`（添字）から手順を引いて照合する（`--root` からの相対パス）。どちらの定跡で測った結果でも、
  手順が同じなら足し合わせる。測った条件（`net` / `opp`）が混ざっていたら止まる
- `--draw uniform`（既定）は全ライン同じ確率（学習の `--open-weight uniform`）、`weight` は `"weight"` に比例
- `--plan N` は対局の代わりに、合計およそ N 局の割り当てを `line_eval` の引数（定跡・ライン・局数）で出す
- 結果のファイルは CI のログのままでもよい（行の中の `{"avg_plies"` から後ろを読み、同じ行の重複は1回だけ数える）
"""
import argparse
import json
import math
import os
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["lines"]


# 初期配置の後手の駒のマス（筋, 段）
GOTE = {(f, 1) for f in range(1, 10)} | {(8, 2), (2, 2)} | {(f, 3) for f in range(1, 10)}


def key(moves):
    """実際に強制される手の並び（`rl::forced::quiet_prefix` と同じ切り方 = 初期配置の後手の駒に触れる手の手前まで）。
    切った後が同じラインは対局では区別が無いので、同じラインとして扱う"""
    out = []
    for u in moves:
        x, y = (int(u[0]), ord(u[1]) - 96), (int(u[2]), ord(u[3]) - 96)
        df, dr = y[0] - x[0], y[1] - x[1]
        path = [y]
        if df == 0 or dr == 0 or abs(df) == abs(dr):
            n = max(abs(df), abs(dr))
            path = [(x[0] + df // n * i, x[1] + dr // n * i) for i in range(1, n + 1)]
        if any(sq in GOTE for sq in path):
            break
        out.append(u)
    return tuple(out)


def draw_probs(lines, mode):
    w = [1.0 if mode == "uniform" else float(l.get("weight", 1.0)) for l in lines]
    total = sum(w)
    p = {}
    for l, x in zip(lines, w):
        k = key(l["moves"])
        p[k] = p.get(k, 0.0) + x / total
    return p


def read_results(paths, root):
    books, seen, cond, res = {}, set(), set(), {}
    for path in paths:
        for row in open(path, encoding="utf-8"):
            at = row.find('{"avg_plies"')
            if at < 0:
                continue
            r = json.loads(row[at:])
            tag = (r["book"], r["line"], r["seed"], r["games"], r["net"], r["opp"])
            if tag in seen:
                continue
            seen.add(tag)
            cond.add((r["net"], r["opp"]))
            if r["book"] not in books:
                books[r["book"]] = load(os.path.join(root, r["book"]))
            line = books[r["book"]][r["line"]]
            if line.get("name") != r["name"]:
                sys.exit(f"{r['book']} のライン {r['line']} の名前が結果と合わない（別の版の結果？）")
            k = key(line["moves"])
            if len(k) != r["forced_len"]:
                sys.exit(f"{r['book']} のライン {r['line']} の強制の手数が結果と合わない（{len(k)} / {r['forced_len']}）")
            w, l, d = res.get(k, (0, 0, 0))
            res[k] = (w + r["wins"], l + r["losses"], d + r["draws"])
    if len(cond) > 1:
        sys.exit(f"条件の違う結果が混ざっている: {sorted(cond)}")
    return res, cond


def plan(delta, a, b, a_path, b_path, total):
    """局数を |引く確率の差| に比例させる（分散が最小になる割り当て）。1ラインは2局以上の偶数"""
    s = sum(abs(d) for d in delta.values())
    for path, lines, pick in ((a_path, a, set(delta)), (b_path, b, set(delta) - {key(l["moves"]) for l in a})):
        groups, done = {}, set()
        for i, l in enumerate(lines):
            k = key(l["moves"])
            if k in pick and k not in done:
                done.add(k)
                groups.setdefault(max(2, 2 * round(total * abs(delta[k]) / s / 2)), []).append(i)
        for g, ids in sorted(groups.items()):
            print(f"--book {path} --games {g} --lines {','.join(map(str, ids))}")
            print(f"{path}: {len(ids)} 本 × {g} 局 = {len(ids) * g} 局", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("results", nargs="*")
    ap.add_argument("--draw", choices=["uniform", "weight"], default="uniform")
    ap.add_argument("--root", default=".")
    ap.add_argument("--plan", type=int)
    a = ap.parse_args()

    la, lb = load(a.before), load(a.after)
    pa, pb = draw_probs(la, a.draw), draw_probs(lb, a.draw)
    delta = {k: pb.get(k, 0.0) - pa.get(k, 0.0) for k in pa.keys() | pb.keys()}
    delta = {k: d for k, d in delta.items() if abs(d) > 1e-12}
    if not delta:
        sys.exit("2つの定跡に差が無い")
    if a.plan:
        return plan(delta, la, lb, a.before, a.after, a.plan)

    res, cond = read_results(a.results, a.root)
    missing = sum(k not in res for k in delta)
    if missing:
        sys.exit(f"差のあるライン {len(delta)} 本のうち {missing} 本の結果が無い")

    def score(k):
        w, l, d = res[k]
        return (w + d / 2) / (w + l + d)

    # 1局の分散は全体でまとめて見積もる（1ラインの局数が少ないと、ラインごとの分散は 0 になりうる）
    n = sum(sum(res[k]) for k in delta)
    wins, draws = sum(res[k][0] for k in delta), sum(res[k][2] for k in delta)
    m = (wins + draws / 2) / n
    var1 = (wins + draws / 4) / n - m * m

    def group(keys, weight):
        t = sum(weight[k] for k in keys)
        g = sum(sum(res[k]) for k in keys)
        s = sum(weight[k] * score(k) for k in keys) / t
        se = math.sqrt(sum((weight[k] / t) ** 2 * var1 / sum(res[k]) for k in keys))
        return s, se, g

    print(f"条件: {next(iter(cond))}、引き方 {a.draw}、差のあるラインの対局 {n} 局")
    for label, keys, weight in (
        ("前だけにあるライン", [k for k in delta if k not in pb], pa),
        ("後だけにあるライン", [k for k in delta if k not in pa], pb),
        ("両方にあるライン（引く確率だけ違う）", [k for k in delta if k in pa and k in pb], pb),
    ):
        if keys:
            s, se, g = group(keys, weight)
            print(f"{label}: {len(keys)} 本 {g} 局、成績 {100 * s:.1f}% ±{196 * se:.1f}")
    for label, p in (("前", pa), ("後", pb)):
        if all(k in res for k in p):
            s, se, _ = group(list(p), p)
            print(f"定跡全体（{label}）: {100 * s:.2f}% ±{196 * se:.2f}")
    diff = sum(d * score(k) for k, d in delta.items())
    se = math.sqrt(sum(d * d * var1 / sum(res[k]) for k, d in delta.items()))
    print(f"差（後 − 前）: {100 * diff:+.2f}pt ±{196 * se:.2f}（95%）")


if __name__ == "__main__":
    main()
