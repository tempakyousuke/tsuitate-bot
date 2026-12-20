"""元の定跡ファイル（そのまま）＋ ライン案（系統「実戦」）で次の版の定跡ファイルを作る。

既存の部分は元のファイルの文字をそのまま写す（添字と中身が変わらない）。新しいラインは lines の末尾に足し、
先頭の categories に「実戦」が無ければ足す。名前が元のファイルのラインと重なるときは連番を続ける。
使い方: python3 -I build_book.py <元の定跡.json> <候補.json> <出力.json>
  第2版: build_book.py rl_openings.json cands.json rl_openings_v2.json
  第3版: build_book.py rl_openings_v2.json cands.json rl_openings_v3.json
"""
import collections
import json
import sys

CATEGORY = "実戦"

src = open(sys.argv[1], encoding="utf-8").read()
old_doc = json.loads(src)
old = old_doc["lines"]
cands = json.load(open(sys.argv[2], encoding="utf-8"))["lines"]

LINES_END = '\n  ],\n  "categories": [\n'
assert src.count(LINES_END) == 1, "lines の終わりが見つからない"
head, tail = src.split(LINES_END)
new_cats = list(old_doc["categories"])
if CATEGORY not in new_cats:
    last_cat = f'    "{old_doc["categories"][-1]}"\n  ],'
    assert tail.count(last_cat) == 1, "categories の終わりが見つからない"
    tail = tail.replace(last_cat, f'    "{old_doc["categories"][-1]}",\n    "{CATEGORY}"\n  ],')
    new_cats.append(CATEGORY)

# 連番は元のファイルの同じ名前の続きから（「向い飛車: 8八飛 (2)」まであれば次は (3)）
seen = collections.Counter()
for l in old:
    seen[l["name"].split(" (")[0]] += 1
entries = []
for c in cands:
    base = c["name"].removeprefix("実戦 ").split(" (")[0]
    base = f"{c['category']}: {base}" if base else c["category"]
    seen[base] += 1
    name = base if seen[base] == 1 else f"{base} ({seen[base]})"
    moves = ", ".join(json.dumps(m) for m in c["moves"])
    entries.append(
        "    {\n"
        f"      \"name\": {json.dumps(name, ensure_ascii=False)},\n"
        f"      \"moves\": [{moves}],\n"
        f"      \"category\": \"{CATEGORY}\",\n"
        "      \"features\": [],\n"
        f"      \"weight\": {c['weight']}\n"
        "    }"
    )
out = head + ",\n" + ",\n".join(entries) + LINES_END + tail
new_doc = json.loads(out)
new = new_doc["lines"]
assert new[: len(old)] == old, "既存の部分が変わった"
assert len(new) == len(old) + len(cands), (len(new), len(old), len(cands))
assert new_doc["categories"] == new_cats
assert new_doc["features"] == old_doc["features"]
# 第1版の手で付けた名前には同じものがある。足したラインどうし・足したラインと元のラインが重ならないことだけ見る
names = [l["name"] for l in new[len(old):]]
assert len(set(names)) == len(names) and not set(names) & {l["name"] for l in old}, "名前が重複"
open(sys.argv[3], "w", encoding="utf-8").write(out)
print("lines:", len(old), "+", len(cands), "=", len(new))
