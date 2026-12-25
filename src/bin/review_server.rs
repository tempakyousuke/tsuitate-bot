//! **対局の振り返りの常駐プロセス**（2026-12-10）。サイト（tsuitate の `src/lib/server/review/`）が
//! 起動して、標準入力・標準出力の行区切り JSON で1局面ずつ解析を頼む。中身は `tsuitate_bot::review`。
//!
//! 要求（1行）:
//!
//! ```json
//! {"id": 1, "gameKey": "<対局ID>", "game": {"moves": [...], "foulAttempts": [...]},
//!  "step": 12, "view": "player" | "truth", "k": 8, "n": 32, "extra": ["7g7f"]}
//! ```
//!
//! `game` はサイトの `games.moves` / `games.foul_attempts` をそのまま渡す。`step` は棋譜再生画面の
//! `stepIndex`（正規手と反則試行を合わせた再生ステップ数）。`k` / `n` / `extra` / `view` は省略できる。
//!
//! 応答（1行）: `{"id": 1, "ok": true, "ended": false, "analysis": {...}}`（`review::Analysis`）。
//! 終局した局面は `ended: true` で `analysis` なし。失敗は `{"id": 1, "ok": false, "error": "..."}`。
//!
//! **手番側の推定器はキャッシュする**: 推定器の構築は手数に比例して重い（粒子を観測1つずつ更新する）ので、
//! 対局×手番側ごとに「何イベントまで食わせたか」と推定器の複製を取っておき、要求のたびに
//! 最も近い手前の複製から続きだけを食わせる（棋譜を前後しても作り直しは手前の複製から）。
//! 複製は1つ 約2.4MB あるので、1キーあたり `REVIEW_SNAPSHOTS` 個までに間引く。
//! 乱数の種は対局と手番から決めるが、推定器の粒子の作り直しは壁時計の予算で打ち切るので、
//! どの複製から続けたかやマシンの混み具合で粒子が変わりうる（同じ要求でも答えが少し揺れうる。
//! サイト側は結果をキャッシュして同じ画面では同じ答えを見せる）。神視点は推定器を使わないので決定的。
//!
//! 環境変数: `REVIEW_NET`（既定 `rl_distill10_v1`）/ `REVIEW_THREADS`（候補を並列に読むスレッド数、既定 2）/
//! `REVIEW_CACHE_GAMES`（推定器を覚えておく対局×手番側の数、既定 8）/ `REVIEW_SNAPSHOTS`（その1つあたりの複製の数、既定 6）/ `REVIEW_MAX_N`（サンプル数の上限、既定 128）。
//! `n = 0` は速報（価値ヘッドと方策の順位だけ。推定器も指し継ぎも使わないので一瞬で返る）

use std::collections::HashMap;
use std::io::{BufRead, Write};

use serde::Deserialize;
use sha2::{Digest, Sha256};
use tsuitate_bot::estimator::Estimator;
use tsuitate_bot::review::{self, DecisionPoint, GameRecord, Options, Viewpoint};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Request {
    id: serde_json::Value,
    game_key: String,
    game: GameRecord,
    step: usize,
    #[serde(default = "default_view")]
    view: Viewpoint,
    k: Option<usize>,
    n: Option<usize>,
    #[serde(default)]
    extra: Vec<String>,
}

fn default_view() -> Viewpoint {
    Viewpoint::Player
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn seed_of(parts: &[&str]) -> u64 {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p.as_bytes());
        h.update([0]);
    }
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
}

/// 対局×手番側ごとの推定器の複製（食わせ済みイベント数の昇順）
struct EstimatorCache {
    entries: HashMap<String, Vec<(usize, Estimator)>>,
    /// 使った順（古い順）
    order: Vec<String>,
    max_games: usize,
    /// 1キー（対局×手番側）あたりに残す複製の数
    max_snapshots: usize,
}

/// 複製を `max` 個まで間引く。いま作った複製（`keep`）は残し、それ以外では「1つ手前の複製との
/// 間隔」が最も狭いものから捨てる（棋譜の全体にまばらに残るので、戻ったときの作り直しも短い）。
/// 実測: 96手の1局を2ステップずつ全部送ると、間引かない場合は複製 52個・RSS 128MB（複製1つ 約2.4MB）
fn thin_snapshots(list: &mut Vec<(usize, Estimator)>, max: usize, keep: usize) {
    while list.len() > max.max(1) {
        let victim = (1..list.len())
            .filter(|&i| list[i].0 != keep)
            .min_by_key(|&i| list[i].0 - list[i - 1].0)
            .or_else(|| (list[0].0 != keep).then_some(0));
        match victim {
            Some(i) => {
                list.remove(i);
            }
            None => break,
        }
    }
}

impl EstimatorCache {
    fn get(&mut self, key: &str, seed: u64, dp: &DecisionPoint) -> Estimator {
        let target = dp.log().events().len();
        let list = self.entries.entry(key.to_string()).or_default();
        let (mut consumed, mut est) = match list.iter().rev().find(|(c, _)| *c <= target) {
            Some((c, e)) => (*c, e.clone()),
            None => (0, Estimator::with_seed_and_scale(dp.side, seed, review::ESTIMATOR_SCALE)),
        };
        if consumed != target || list.is_empty() {
            review::feed_estimator(&mut est, &mut consumed, dp.log());
            let pos = list.partition_point(|(c, _)| *c < consumed);
            if list.get(pos).is_none_or(|(c, _)| *c != consumed) {
                list.insert(pos, (consumed, est.clone()));
            }
            thin_snapshots(list, self.max_snapshots, consumed);
        }
        self.order.retain(|k| k != key);
        self.order.push(key.to_string());
        while self.order.len() > self.max_games {
            let old = self.order.remove(0);
            self.entries.remove(&old);
        }
        est
    }
}

fn main() {
    let net_name = std::env::var("REVIEW_NET").unwrap_or_else(|_| review::DEFAULT_NET.to_string());
    let net = review::load_net(&net_name).unwrap_or_else(|e| panic!("ネットを読めない: {e}"));
    let threads = env_usize("REVIEW_THREADS", 2);
    let max_n = env_usize("REVIEW_MAX_N", 128);
    let mut cache = EstimatorCache { entries: HashMap::new(), order: vec![], max_games: env_usize("REVIEW_CACHE_GAMES", 8), max_snapshots: env_usize("REVIEW_SNAPSHOTS", 6) };
    eprintln!("review_server: net={net_name} threads={threads}");

    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Request>(&line) {
            Err(e) => serde_json::json!({ "id": null, "ok": false, "error": format!("要求を読めない: {e}") }),
            Ok(req) => {
                let id = req.id.clone();
                match handle(&req, net.as_ref(), threads, max_n, &mut cache) {
                    Ok(v) => {
                        let mut v = v;
                        v["id"] = id;
                        v
                    }
                    Err(e) => serde_json::json!({ "id": id, "ok": false, "error": e }),
                }
            }
        };
        let _ = writeln!(out, "{resp}");
        let _ = out.flush();
    }
}

fn handle(
    req: &Request,
    net: &dyn review::ReviewNet,
    threads: usize,
    max_n: usize,
    cache: &mut EstimatorCache,
) -> Result<serde_json::Value, String> {
    let Some(dp) = review::decision_at(&req.game, req.step)? else {
        return Ok(serde_json::json!({ "ok": true, "ended": true }));
    };
    // 棋譜の中身もキーに入れる（同じ ID で違う棋譜が来ても古い推定器を使わない）
    let game_hash = seed_of(&[&serde_json::to_string(&req.game.moves.iter().map(|m| &m.usi).collect::<Vec<_>>()).unwrap()]);
    let side = format!("{:?}", dp.side);
    let est_key = format!("{}:{side}:{game_hash:x}", req.game_key);
    let est_seed = seed_of(&[&req.game_key, &side]);
    // 速報（n = 0）は推定器を使わない
    let est = match req.view {
        Viewpoint::Player if req.n != Some(0) => Some(cache.get(&est_key, est_seed, &dp)),
        _ => None,
    };
    let opt = Options {
        view: req.view,
        k: req.k.unwrap_or(8).clamp(1, 32),
        n: req.n.unwrap_or(32).min(max_n),
        extra: req.extra.clone(),
        seed: seed_of(&[&req.game_key, &req.step.to_string()]),
        threads,
    };
    let a = review::analyze(net, &dp, est.as_ref(), &opt)?;
    Ok(serde_json::json!({ "ok": true, "ended": false, "analysis": a }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tsuitate_bot::protocol::Color;

    #[test]
    fn 複製は間隔の狭いものから間引き_いま作ったものは残す() {
        let est = Estimator::with_seed_and_scale(Color::Sente, 1, 0.1);
        let mut list: Vec<(usize, Estimator)> = [0, 10, 12, 30, 31, 50].iter().map(|&c| (c, est.clone())).collect();
        thin_snapshots(&mut list, 4, 31);
        assert_eq!(list.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 30, 31, 50]);
        thin_snapshots(&mut list, 1, 31);
        assert_eq!(list.iter().map(|x| x.0).collect::<Vec<_>>(), vec![31]);
    }
}
