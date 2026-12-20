"""ビューワーの対局の記録から、相手側（自分の bot でない側）の序盤を取り出す。

入力は2種類（混ぜてよい。拡張子で見分ける）:
- `*.json`  = Bot 一覧の棋譜ダウンロード（`gameRecords.json`）
- `*.jsonl` = webhook 版 bot のログの終局通知の行（`{"game_end": {...}, "ts": ...}`。本番サーバーの
  `webhook-logs/` と `webhook-ninja-logs/` から `grep -h '"game_end"'` で集めたもの。2026-12-01 21:14 以降の対局にある）

自分の bot どうしの対局と、ついたてランダム（`random_opening=true`。序盤をサーバーが指すので相手の予定ではない）は使わない。
同じ対局（`gameId`）が2つの bot のログにあれば1回だけ数える。

序盤 = その側の受理された手を、最初の駒取り（どちらの側でも）・その側の最初の反則・
相手の初期配置のマスへ入る手の手前まで（最大 MAX_LEN 手）。ここまでは相手の情報が
何も入っていないので、指し手はその人の予定そのもの = 定跡のラインと同じもの。
後手の手は点対称に写して先手視点の USI にする（rl_openings.json と同じ向き）。

使い方: python3 -I extract_openings.py <記録.json|記録.jsonl>... <定跡.json> <出力.json>
（定跡 = いまの定跡ファイル。各対局がどのラインに重なるかを出すためだけに読む）
"""
import collections
import datetime
import json
import re
import sys
import urllib.parse

MAX_LEN = 24
ME = {":Kakurenbot", ":Ninja"}
PROMOTED = {"TO": "FU", "NY": "KY", "NK": "KE", "NG": "GI", "UM": "KA", "RY": "HI"}


def initial_board():
    b = {}
    back = ["KY", "KE", "GI", "KI", "OU", "KI", "GI", "KE", "KY"]
    for f in range(1, 10):
        b[(f, 9)] = ("+", back[f - 1])
        b[(f, 7)] = ("+", "FU")
        b[(f, 1)] = ("-", back[9 - f])
        b[(f, 3)] = ("-", "FU")
    b[(8, 8)] = ("+", "KA")
    b[(2, 8)] = ("+", "HI")
    b[(2, 2)] = ("-", "KA")
    b[(8, 2)] = ("-", "HI")
    return b


def usi_sq(f, r, flip):
    if flip:
        f, r = 10 - f, 10 - r
    return f"{f}{'abcdefghi'[r - 1]}"


def parse_tokens(moves):
    # parse_qs が先手の "+" を空白にしている
    out = []
    for sign, body in re.findall(r"([ +-])(\d{4}[A-Z]{2})", moves):
        out.append(("+" if sign in " +" else "-", body))
    return out


def opening_of(tokens, side):
    """side の序盤（先手視点の USI の列）と、切れた理由を返す。"""
    board = initial_board()
    flip = side == "-"
    line = []
    n = len(tokens)
    for i, (sign, body) in enumerate(tokens):
        piece = body[4:]
        if piece.startswith("Z"):
            return line, "end"
        # 同じ側の手が続いたら、最後の1つ以外は反則
        is_foul = i + 1 < n and tokens[i + 1][0] == sign and not tokens[i + 1][1][4:].startswith("Z")
        if is_foul:
            if sign == side:
                return line, "own_foul"
            continue
        ff, fr, tf, tr = (int(c) for c in body[:4])
        capture = (tf, tr) in board and board[(tf, tr)][0] != sign
        if capture:
            return line, "capture"
        if ff == 0:
            return line, "drop"
        if (ff, fr) not in board:
            return line, "desync"
        was = board.pop((ff, fr))[1]
        board[(tf, tr)] = (sign, piece)
        if sign == side:
            promo = piece != was
            # 相手の初期配置のマス（先手視点で 1〜3段のうち駒のいたマス）へ入る手の手前で切る
            r_view = 10 - tr if flip else tr
            f_view = 10 - tf if flip else tf
            fr_view = 10 - fr if flip else fr
            ff_view = 10 - ff if flip else ff

            def init_opp_at(f, r):
                return r in (1, 3) or (r == 2 and f in (2, 8))

            # forced.rs の quiet_prefix と同じ: 行き先か、直線・斜めの通り道に相手の初期配置の駒
            touch = init_opp_at(f_view, r_view)
            df, dr = f_view - ff_view, r_view - fr_view
            if not touch and (df == 0 or dr == 0 or abs(df) == abs(dr)):
                sf, sr = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
                cf, cr = ff_view + sf, fr_view + sr
                while (cf, cr) != (f_view, r_view):
                    if init_opp_at(cf, cr):
                        touch = True
                        break
                    cf, cr = cf + sf, cr + sr
            if touch:
                return line, "touch"
            line.append(usi_sq(ff, fr, flip) + usi_sq(tf, tr, flip) + ("+" if promo else ""))
            if len(line) >= MAX_LEN:
                return line, "max"
    return line, "end"


def formations(line):
    """先手視点のラインを自駒だけの盤で進め、各手の後の配置（frozenset）の列を返す。"""
    own = {}
    back = ["l", "n", "s", "g", "k", "g", "s", "n", "l"]
    for f in range(1, 10):
        own[f"{f}i"] = back[f - 1]
        own[f"{f}g"] = "p"
    own["8h"] = "b"
    own["2h"] = "r"
    out = []
    for mv in line:
        fr, to = mv[:2], mv[2:4]
        if fr not in own:
            break
        p = own.pop(fr)
        if mv.endswith("+"):
            p = "+" + p
        own[to] = p
        out.append(frozenset(own.items()))
    return out


def cut_book(line):
    out = []
    for mv in line:
        f, r = int(mv[2]), mv[3]
        if r in "ac" or (r == "b" and f in (2, 8)):
            break
        out.append(mv)
    return out


def kind_of(name):
    if name == "NoName":
        return "anon"
    return "bot" if name.startswith(":") else "named"


def load_games(path, skipped, seen_ids):
    """記録のファイルを gameRecords.json の1件と同じ形（createdAt, param, result, winner, playerNames）の並びにする"""
    if not path.endswith(".jsonl"):
        return [g for g in json.load(open(path, encoding="utf-8")) if g.get("type") == "ついたて" or skipped.update(["type"])]
    out = []
    for row in open(path, encoding="utf-8"):
        row = row.strip()
        if not row:
            continue
        rec = json.loads(row)
        g = rec["game_end"]
        if g["gameId"] in seen_ids:
            skipped["duplicate"] += 1
            continue
        seen_ids.add(g["gameId"])
        q = urllib.parse.parse_qs(g["param"].lstrip("&"), keep_blank_values=True)
        if q.get("visibility_rule") != ["tsuitate"]:
            skipped["type"] += 1
            continue
        day = datetime.datetime.fromtimestamp(rec["ts"], datetime.timezone(datetime.timedelta(hours=9))).strftime("%Y-%m-%d")
        out.append({"createdAt": day, "param": g["param"], "result": g.get("result"), "winner": g.get("winner"),
                    "playerNames": {"b": [q["black_player"][0]], "w": [q["white_player"][0]]}})
    return out


def main():
    *record_paths, book_path, out_path = sys.argv[1:]
    skipped = collections.Counter()
    seen_ids = set()
    games = [g for p in record_paths for g in load_games(p, skipped, seen_ids)]
    book = json.load(open(book_path, encoding="utf-8"))["lines"]
    book_forms = []
    for i, bl in enumerate(book):
        cut = cut_book(bl["moves"])
        book_forms.append((i, bl, cut, formations(cut)))

    rows = []
    for g in games:
        names = g["playerNames"]
        b_me, w_me = names["b"][0] in ME, names["w"][0] in ME
        if b_me and not w_me:
            side, opp = "-", names["w"][0]
        elif w_me and not b_me:
            side, opp = "+", names["b"][0]
        else:
            skipped["sides"] += 1
            continue
        q = urllib.parse.parse_qs(g["param"].lstrip("&"), keep_blank_values=True)
        if q.get("random_opening") == ["true"]:
            skipped["random_opening"] += 1
            continue
        tokens = parse_tokens(q["moves"][0])
        line, why = opening_of(tokens, side)
        forms = formations(line)
        # 定跡との一致: 同じ手数で同じ配置になる最大の深さ（手順前後は同じとみなす）
        best = (0, None)
        for i, bl, cut, bf in book_forms:
            depth = max([j + 1 for j, (a, b) in enumerate(zip(forms, bf)) if a == b], default=0)
            if depth > best[0]:
                best = (depth, i)
        depth, bi = best
        covered = False
        if bi is not None:
            bf = book_forms[bi][3]
            covered = depth >= 3 and depth >= min(len(forms), len(bf))
        won = g.get("winner") == ("b" if side == "+" else "w")
        rows.append({
            "date": g["createdAt"][:10], "opp": opp, "kind": kind_of(opp),
            "side": "b" if side == "+" else "w", "line": line, "why": why,
            "book_line": bi, "book_depth": depth, "covered": covered,
            "opp_won": won, "result": g.get("result"),
        })

    json.dump(rows, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print("games used:", len(rows), "skipped:", dict(skipped))
    print("cut reasons:", dict(collections.Counter(r["why"] for r in rows)))
    lens = sorted(len(r["line"]) for r in rows)
    print("line length min/median/max:", lens[0], lens[len(lens) // 2], lens[-1])
    for kind in ("anon", "named", "bot"):
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        cov = sum(r["covered"] for r in sub)
        wins = sum(r["opp_won"] for r in sub)
        print(f"{kind}: games {len(sub)}, covered by book {cov} ({100 * cov / len(sub):.0f}%), opp wins {wins} ({100 * wins / len(sub):.1f}%)")


if __name__ == "__main__":
    main()
