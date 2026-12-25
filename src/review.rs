//! **対局の振り返り**（形勢判断と検討、2026-12-10）。終わった対局の棋譜（サイトの `games.moves` /
//! `games.foul_attempts` そのまま）を受け取り、任意の再生ステップの局面で
//!
//! - 手番側の予想勝率（価値ヘッド `value` と、評価した候補の方策加重平均 `expected`）
//! - 方策ネットの上位 k 手（推奨手）と、それぞれを指したときの勝率 Q
//! - 実際に指された手（反則の試行を含む）と、利用者が指定した手の Q
//!
//! を返す。サイトの棋譜再生画面から `bin/review_server` 経由で呼ばれる。
//!
//! ## 2つの視点
//!
//! - **手番側の視点**（[`Viewpoint::Player`]）: その時点で手番側が知り得た観測だけで読む。粒子フィルタ
//!   （`Estimator`）が相手の局面を推定し、粒子 × 相手の応手1手（推定器の相手モデル）の後の自分の決定点を
//!   価値ヘッドで評価する。`rl_search`（本番の探索）と同じ読み方で、「その場で指せたはずの手」の評価になる
//! - **神視点**（[`Viewpoint::Truth`]）: 終局後は真の局面が分かるので、真の局面で候補を指し、相手は
//!   **相手自身の観測履歴から方策ネットで**応手を引く（反則したら審判どおり手番維持で引き直す）。
//!   その後の自分の決定点を価値ヘッドで評価する。粒子のずれが無いぶん「実際どうだったか」に近い
//!
//! どちらも末端は価値ヘッドで、候補ごとに `n` 本のサンプルの平均を Q とする。サンプルは候補をまたいで
//! 同じ粒子・同じ乱数の種を使う（共通乱数法。候補どうしの差の分散を下げる）。
//!
//! ## 精度の注意
//!
//! 価値ヘッドは近い手どうしの差をあまり区別しない（`branch-adv-probe` の計測で、同じ局面の手どうしの
//! 差を見分けるには1手 10〜20 本の指し継ぎが要る）。候補ごとに標準誤差 `se` を返すので、表示側は
//! 誤差より小さい差で順位を断定しないこと。
//!
//! 反則になる (候補, サンプル) の値は `rl_search` と同じく「そのサンプルで合法な推奨手の値の方策加重平均」
//! （＝反則した後に方策で指し直す）へ付け替え、反則の割合を `foul` に返す。付け替えた値には反則1回を
//! 使う損が入らない（価値ヘッドは反則1回をほぼ減点しない）ので、反則の割合が高い手の Q は最善手と
//! ほぼ同じに見える。表示側は `foul` を Q より先に見せること。

use std::collections::HashSet;

use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

use crate::estimator::{Estimator, predict_opp_reply};
use crate::observation::{Observation, ObservationLog};
use crate::protocol::{Color, PlayerView};
use crate::rl::search::{Leaf, my_squares, push_move_squares, search_pool, step_leaf};
use crate::scenario_core::{clone_log, make_view};
use crate::selfplay::{MAX_FOULS, MAX_PLIES, mix};
use crate::shogi::{Outcome, Position, ShogiMove, parse_usi};
use crate::truth_replay::{add_foul_obs, add_move_obs, side_idx};

// ---------------------------------------------------------------------------
// ネット
// ---------------------------------------------------------------------------

/// 振り返りに使う方策・価値ネット。凍結版はその版のエンコーダ・行動マスクの固定コピーで評価する
/// （現行の `rl::encode` と凍結時点のエンコーダが食い違っても、凍結版の学習時と同じ入力になる）
pub trait ReviewNet: Send + Sync {
    fn name(&self) -> &str;
    /// (行動ごとの logit, 手番側から見た価値 ∈ [−1, 1])
    fn eval(&self, view: &PlayerView, log: &ObservationLog, tried: &HashSet<String>) -> (Vec<f32>, f32);
    /// 指しうる手のマスク（真の合法手 ⊆ マスク）
    fn mask(&self, view: &PlayerView, log: &ObservationLog, tried: &HashSet<String>) -> Vec<bool>;
    fn decode(&self, action: usize, color: Color) -> Option<ShogiMove>;
    fn decode_usi(&self, action: usize, color: Color) -> Option<String>;
    fn encode_usi(&self, usi: &str, color: Color) -> Option<usize>;
}

macro_rules! frozen_review_net {
    ($ty:ident, $m:ident, $file:literal) => {
        struct $ty(crate::frozen::$m::policy_net::PolicyNet);

        impl $ty {
            fn load() -> Result<Self, String> {
                let bytes = crate::frozen::frozen_weights!($file, crate::frozen::$m::WEIGHTS_SHA256);
                crate::frozen::$m::policy_net::PolicyNet::from_bytes(&bytes).map($ty)
            }
        }

        impl ReviewNet for $ty {
            fn name(&self) -> &str {
                stringify!($m)
            }
            fn eval(&self, view: &PlayerView, log: &ObservationLog, tried: &HashSet<String>) -> (Vec<f32>, f32) {
                use crate::frozen::$m::encode;
                self.0.forward(&encode::encode_planes(self.0.planes(), view, log, tried))
            }
            fn mask(&self, view: &PlayerView, log: &ObservationLog, tried: &HashSet<String>) -> Vec<bool> {
                crate::frozen::$m::action::legal_mask(view, log, tried)
            }
            fn decode(&self, action: usize, color: Color) -> Option<ShogiMove> {
                crate::frozen::$m::action::decode_action(action, color)
            }
            fn decode_usi(&self, action: usize, color: Color) -> Option<String> {
                crate::frozen::$m::action::decode_usi(action, color)
            }
            fn encode_usi(&self, usi: &str, color: Color) -> Option<usize> {
                crate::frozen::$m::action::encode_usi(usi, color)
            }
        }
    };
}

frozen_review_net!(Distill10V1, rl_distill10_v1, "rl_distill10_v1.bin");
frozen_review_net!(Distill9V1, rl_distill9_v1, "rl_distill9_v1.bin");
frozen_review_net!(Distill8V2, rl_distill8_v2, "rl_distill8_v2.bin");
frozen_review_net!(Distill8V1, rl_distill8_v1, "rl_distill8_v1.bin");
frozen_review_net!(Scratch7wV4, rl_scratch7w_v4, "rl_scratch7w_v4.bin");

/// 現行コードのエンコーダ・マスクで任意の重みを読む（`rl_policy:<パス>` と同じ規約。実験用）
struct CurrentNet {
    name: String,
    net: crate::rl::policy_net::PolicyNet,
}

impl ReviewNet for CurrentNet {
    fn name(&self) -> &str {
        &self.name
    }
    fn eval(&self, view: &PlayerView, log: &ObservationLog, tried: &HashSet<String>) -> (Vec<f32>, f32) {
        self.net.forward(&crate::rl::encode::encode_planes(self.net.planes(), view, log, tried))
    }
    fn mask(&self, view: &PlayerView, log: &ObservationLog, tried: &HashSet<String>) -> Vec<bool> {
        crate::rl::action::legal_mask(view, log, tried)
    }
    fn decode(&self, action: usize, color: Color) -> Option<ShogiMove> {
        crate::rl::action::decode_action(action, color)
    }
    fn decode_usi(&self, action: usize, color: Color) -> Option<String> {
        crate::rl::action::decode_usi(action, color)
    }
    fn encode_usi(&self, usi: &str, color: Color) -> Option<usize> {
        crate::rl::action::encode_usi(usi, color)
    }
}

/// 既定のネット（最新の凍結版）。本番の形勢判断はこれを使う（env は入れていない）ので、
/// 差し替える版を凍結する PR でここと上の登録・`load_net` を一緒に書き換える
pub const DEFAULT_NET: &str = "rl_distill10_v1";

/// ネットを名前で読む: 凍結版の名前（`rl_distill10_v1` / `rl_distill9_v1` / `rl_distill8_v2` / `rl_distill8_v1` / `rl_scratch7w_v4`）か `rl_policy:<パス>`
pub fn load_net(name: &str) -> Result<Box<dyn ReviewNet>, String> {
    match name {
        "rl_distill10_v1" => Ok(Box::new(Distill10V1::load()?)),
        "rl_distill9_v1" => Ok(Box::new(Distill9V1::load()?)),
        "rl_distill8_v2" => Ok(Box::new(Distill8V2::load()?)),
        "rl_distill8_v1" => Ok(Box::new(Distill8V1::load()?)),
        "rl_scratch7w_v4" => Ok(Box::new(Scratch7wV4::load()?)),
        _ => {
            let path = name
                .strip_prefix("rl_policy:")
                .ok_or_else(|| format!("振り返りに使えないネット: {name}"))?;
            let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
            let net = crate::rl::policy_net::PolicyNet::from_bytes(&bytes)?;
            Ok(Box::new(CurrentNet { name: name.to_string(), net }))
        }
    }
}

// ---------------------------------------------------------------------------
// 棋譜 → 決定点
// ---------------------------------------------------------------------------

/// サイトの `MoveRecord`（使う欄だけ）
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameMove {
    pub usi: String,
    pub by_color: Color,
}

/// サイトの `FoulRecord`
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameFoul {
    pub move_number: u32,
    pub by_color: Color,
    pub usi: String,
}

/// 対局の真実（サイトの `games` 行の `moves` と `foul_attempts`）
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameRecord {
    pub moves: Vec<GameMove>,
    #[serde(default)]
    pub foul_attempts: Vec<GameFoul>,
}

/// 再生ステップの直後の決定点（手番側がこれから指す時点）
pub struct DecisionPoint {
    /// 真の局面
    pub pos: Position,
    pub side: Color,
    /// 両者の観測列 [0]=先手, [1]=後手
    pub logs: [ObservationLog; 2],
    /// 累積反則数 [0]=先手, [1]=後手
    pub fouls: [u32; 2],
    /// この手番で手番側が既に試した反則
    pub tried: HashSet<String>,
    /// 次のステップで実際に指された手（反則なら `foul = true`）。最終局面なら None
    pub next: Option<(String, bool)>,
}

impl DecisionPoint {
    pub fn view(&self) -> PlayerView {
        make_view(&self.pos, self.side, &self.fouls)
    }
    pub fn log(&self) -> &ObservationLog {
        &self.logs[side_idx(self.side)]
    }
}

/// 棋譜の再生ステップ数（サイトの棋譜再生画面の `steps` と同じ数え方 = 正規手と反則試行の合計）
pub fn step_count(game: &GameRecord) -> usize {
    game.moves.len() + game.foul_attempts.len()
}

/// `step` 個のステップ（サイトの棋譜再生画面の `stepIndex`）を再生した直後の決定点。
///
/// ステップの順はサイトと同じ: 手数 i（0 始まり）の局面では、`moveNumber == i + 1` の反則試行を
/// 記録順に並べ、その後に i 手目の正規手。終局した局面（詰み・ステイルメイト）なら `Ok(None)`。
/// 観測の作り方は `truth_replay::for_each_decision_full` と同じ（`add_foul_obs` / `add_move_obs`）
pub fn decision_at(game: &GameRecord, step: usize) -> Result<Option<DecisionPoint>, String> {
    let mut pos = Position::initial();
    let mut logs = [ObservationLog::default(), ObservationLog::default()];
    let mut fouls = [0u32; 2];
    let mut tried: HashSet<String> = HashSet::new();
    let mut done = 0usize;
    if step > step_count(game) {
        return Err(format!("ステップ {step} は棋譜の長さ {} を超えている", step_count(game)));
    }
    let decision = |pos: &Position, logs: &[ObservationLog; 2], fouls: &[u32; 2], tried: &HashSet<String>, next| {
        DecisionPoint {
            pos: pos.clone(),
            side: pos.turn(),
            logs: [clone_log(&logs[0]), clone_log(&logs[1])],
            fouls: *fouls,
            tried: tried.clone(),
            next,
        }
    };
    for i in 0..=game.moves.len() {
        let side = pos.turn();
        for f in game.foul_attempts.iter().filter(|f| f.move_number as usize == i + 1) {
            if f.by_color != side {
                return Err(format!("{}手目の反則 {} の手番が合わない", i + 1, f.usi));
            }
            if done == step {
                return Ok(Some(decision(&pos, &logs, &fouls, &tried, Some((f.usi.clone(), true)))));
            }
            add_foul_obs(side, f.usi.clone(), &pos, &mut logs, &mut fouls);
            tried.insert(f.usi.clone());
            done += 1;
        }
        if i == game.moves.len() {
            break;
        }
        let m = &game.moves[i];
        if done == step {
            return Ok(Some(decision(&pos, &logs, &fouls, &tried, Some((m.usi.clone(), false)))));
        }
        let mv = parse_usi(&m.usi).ok_or_else(|| format!("{}手目 {} を読めない", i + 1, m.usi))?;
        if m.by_color != side || !pos.is_legal(&mv) {
            return Err(format!("{}手目 {} が真の局面で指せない", i + 1, m.usi));
        }
        let captured = pos.play_unchecked(&mv);
        add_move_obs(side, &mv, captured, &pos, &mut logs);
        tried.clear();
        done += 1;
    }
    if pos.outcome().is_some() {
        return Ok(None);
    }
    Ok(Some(decision(&pos, &logs, &fouls, &tried, None)))
}

// ---------------------------------------------------------------------------
// 推定器（手番側の視点）
// ---------------------------------------------------------------------------

/// 推定器に観測の続きを食わせる（`scenario_core::IncrementalEstimator::feed` と同じ順序 =
/// 自分の手番の直前で update、最後にもう一度）。`consumed` は食わせ済みのイベント数で、
/// `log` はそれまでに食わせたログのプレフィックス拡張であること
pub fn feed_estimator(est: &mut Estimator, consumed: &mut usize, log: &ObservationLog) {
    let events = log.events();
    let mut running = ObservationLog::default();
    for e in &events[..*consumed] {
        running.record(e.clone());
    }
    while *consumed < events.len() {
        let e = &events[*consumed];
        if matches!(e, Observation::MyMove { .. } | Observation::MyFoul { .. }) {
            est.update(&running);
        }
        running.record(e.clone());
        *consumed += 1;
    }
    est.update(&running);
}

/// 推定器の思考予算スケール（`rl_search` の既定と同じ = 2000ms ÷ 900ms）
pub const ESTIMATOR_SCALE: f64 = 2000.0 / 900.0;

/// 決定点の手番側の推定器をゼロから作る（キャッシュを持たない呼び出し用）
pub fn build_estimator(dp: &DecisionPoint, seed: u64) -> Estimator {
    let mut est = Estimator::with_seed_and_scale(dp.side, seed, ESTIMATOR_SCALE);
    let mut consumed = 0;
    feed_estimator(&mut est, &mut consumed, dp.log());
    est
}

// ---------------------------------------------------------------------------
// 評価
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Viewpoint {
    /// 手番側が知り得た観測だけで読む
    Player,
    /// 真の局面で読む（相手は自分の観測履歴から方策ネットで応手する）
    Truth,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub view: Viewpoint,
    /// 推奨手として評価する方策の上位手の数
    pub k: usize,
    /// 候補ごとのサンプル数
    pub n: usize,
    /// 利用者が指定した手（USI）
    pub extra: Vec<String>,
    pub seed: u64,
    /// 候補を並列に評価するスレッド数（結果はスレッド数によらない）
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { view: Viewpoint::Player, k: 8, n: 32, extra: vec![], seed: 0, threads: 1 }
    }
}

/// 候補1手の評価
#[derive(Debug, Clone, Serialize)]
pub struct MoveEval {
    pub usi: String,
    /// 方策ネットの確率（マスク内で正規化）
    pub p: f64,
    /// 指したときの手番側の価値の平均 ∈ [−1, 1]（`n = 0` の速報では None）
    pub q: Option<f64>,
    /// q の標準誤差
    pub se: Option<f64>,
    /// 反則になったサンプルの割合（神視点では 0 か 1）
    pub foul: f64,
    /// 方策の上位 k 手に入っているか
    pub recommended: bool,
}

/// 指定された手を評価できなかったとき
#[derive(Debug, Clone, Serialize)]
pub struct Rejected {
    pub usi: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Analysis {
    /// 手番側
    pub side: Color,
    pub view: Viewpoint,
    pub net: String,
    /// 決定点の価値ヘッド（手番側の観測だけからの値）∈ [−1, 1]
    pub value: f64,
    /// 推奨手の Q の方策加重平均（候補を読んだ後の形勢）∈ [−1, 1]（`n = 0` の速報では None）
    pub expected: Option<f64>,
    /// 推奨手（方策の上位 k 手。Q の降順、速報では方策の降順）
    pub cands: Vec<MoveEval>,
    /// 実際に指された手（反則の試行なら `played_foul`）
    pub played: Option<MoveEval>,
    pub played_foul: bool,
    /// 利用者が指定した手
    pub extra: Vec<MoveEval>,
    pub rejected: Vec<Rejected>,
    /// 手番側の視点で使った粒子の種類数（神視点では 1）
    pub pool: usize,
    /// 物理的に整合する粒子が全滅して、不整合の粒子で読んだか
    pub tainted: bool,
    pub samples: usize,
    pub ms: u64,
}

/// 決定点を評価する。手番側の視点では `est`（手番側の推定器。`dp` まで食わせ済み）が要る
pub fn analyze(net: &dyn ReviewNet, dp: &DecisionPoint, est: Option<&Estimator>, opt: &Options) -> Result<Analysis, String> {
    let t0 = std::time::Instant::now();
    let me = dp.side;
    let view = dp.view();
    let log = dp.log();
    let mask = net.mask(&view, log, &dp.tried);
    let (logits, value) = net.eval(&view, log, &dp.tried);
    let legal: Vec<usize> = (0..mask.len()).filter(|&a| mask[a]).collect();
    if legal.is_empty() {
        return Err("指せる手が無い".into());
    }
    let max = legal.iter().map(|&a| logits[a]).fold(f32::MIN, f32::max);
    let total: f64 = legal.iter().map(|&a| f64::from(logits[a] - max).exp()).sum();
    let prob = |a: usize| -> f64 {
        if mask[a] { f64::from(logits[a] - max).exp() / total } else { 0.0 }
    };
    let mut ranked: Vec<usize> = legal.clone();
    ranked.sort_by(|&a, &b| prob(b).total_cmp(&prob(a)));
    let top: Vec<usize> = ranked.iter().take(opt.k.max(1)).copied().collect();

    // 評価する手: 推奨手 → 実際の手 → 指定の手（重複は1回だけ読む）
    let mut actions: Vec<usize> = top.clone();
    let mut rejected = vec![];
    let want = |usi: &str, actions: &mut Vec<usize>, rejected: &mut Vec<Rejected>| -> Option<usize> {
        let Some(a) = net.encode_usi(usi, me) else {
            rejected.push(Rejected { usi: usi.into(), reason: "手を読めない".into() });
            return None;
        };
        if dp.tried.contains(usi) {
            rejected.push(Rejected { usi: usi.into(), reason: "この手番で既に反則になった手".into() });
            return None;
        }
        if !mask[a] {
            rejected.push(Rejected { usi: usi.into(), reason: "自分の駒の配置から指せない手（または反則と分かっている手）".into() });
            return None;
        }
        if !actions.contains(&a) {
            actions.push(a);
        }
        Some(a)
    };
    let played_action = match &dp.next {
        // 実際の手はこの手番の反則を除いたマスクに入るはず。入らなければ表示しないだけ
        Some((usi, _)) => net.encode_usi(usi, me).filter(|&a| mask[a]).inspect(|&a| {
            if !actions.contains(&a) {
                actions.push(a);
            }
        }),
        None => None,
    };
    let extra_actions: Vec<(String, usize)> = opt
        .extra
        .iter()
        .filter_map(|u| want(u, &mut actions, &mut rejected).map(|a| (u.clone(), a)))
        .collect();

    // 速報（n = 0）: 価値ヘッドと方策だけ。粒子も指し継ぎも使わないので一瞬で返る
    if opt.n == 0 {
        let quick = |a: usize| MoveEval {
            usi: net.decode_usi(a, me).unwrap_or_default(),
            p: prob(a),
            q: None,
            se: None,
            foul: 0.0,
            recommended: top.contains(&a),
        };
        return Ok(Analysis {
            side: me,
            view: opt.view,
            net: net.name().to_string(),
            value: f64::from(value),
            expected: None,
            cands: top.iter().map(|&a| quick(a)).collect(),
            played: played_action.map(quick),
            played_foul: dp.next.as_ref().is_some_and(|n| n.1),
            extra: extra_actions.iter().map(|(_, a)| quick(*a)).collect(),
            rejected,
            pool: 0,
            tainted: false,
            samples: 0,
            ms: t0.elapsed().as_millis() as u64,
        });
    }

    // サンプル（世界）: 手番側の視点は粒子、神視点は真の局面
    let (worlds, pool_len, tainted): (Vec<Position>, usize, bool) = match opt.view {
        Viewpoint::Truth => (vec![dp.pos.clone(); opt.n], 1, false),
        Viewpoint::Player => {
            let est = est.ok_or("手番側の視点には推定器が要る")?;
            let mut pool = search_pool(est, me, |_, t| t == 0);
            let mut tainted = false;
            if pool.is_empty() {
                pool = search_pool(est, me, |_, _| true);
                tainted = true;
            }
            let wsum: f64 = pool.iter().map(|x| x.1).sum();
            if pool.is_empty() || wsum <= 0.0 {
                return Err("相手の局面の推定が尽きた".into());
            }
            let mut rng = StdRng::seed_from_u64(mix(opt.seed ^ 0x9071));
            let worlds = (0..opt.n)
                .map(|_| {
                    let mut r = rng.random::<f64>() * wsum;
                    for (p, w) in &pool {
                        if r < *w {
                            return p.clone();
                        }
                        r -= w;
                    }
                    pool.last().unwrap().0.clone()
                })
                .collect();
            (worlds, pool.len(), tainted)
        }
    };

    // vals[候補][サンプル]。反則は None（後で付け替える）
    let eval_one = |a: usize| -> Vec<Option<f64>> {
        let mv = net.decode(a, me).expect("マスク内の行動は復号できる");
        worlds
            .iter()
            .enumerate()
            .map(|(si, w)| {
                if !w.is_legal(&mv) {
                    return None;
                }
                let seed = mix(opt.seed ^ mix(si as u64 + 1));
                Some(match opt.view {
                    Viewpoint::Player => player_leaf(net, dp, w, &mv, seed),
                    Viewpoint::Truth => truth_leaf(net, dp, &mv, seed),
                })
            })
            .collect()
    };
    let threads = opt.threads.max(1).min(actions.len());
    let mut vals: Vec<Vec<Option<f64>>> = vec![vec![]; actions.len()];
    if threads <= 1 {
        for (ci, &a) in actions.iter().enumerate() {
            vals[ci] = eval_one(a);
        }
    } else {
        let chunks: Vec<Vec<(usize, usize)>> = (0..threads)
            .map(|t| actions.iter().copied().enumerate().skip(t).step_by(threads).collect())
            .collect();
        std::thread::scope(|s| {
            let handles: Vec<_> = chunks
                .iter()
                .map(|chunk| s.spawn(|| chunk.iter().map(|&(ci, a)| (ci, eval_one(a))).collect::<Vec<_>>()))
                .collect();
            for h in handles {
                for (ci, v) in h.join().expect("評価のスレッドが落ちた") {
                    vals[ci] = v;
                }
            }
        });
    }

    // 反則の付け替え: そのサンプルで合法な推奨手の値の方策加重平均（推奨手が全部反則なら反則の末端）
    let n = worlds.len();
    let top_idx: Vec<usize> = (0..top.len()).collect();
    let mut filled = vec![vec![0.0f64; n]; actions.len()];
    let mut foul_rate = vec![0.0f64; actions.len()];
    for si in 0..n {
        let legal_top: Vec<usize> = top_idx.iter().copied().filter(|&ci| vals[ci][si].is_some()).collect();
        let den: f64 = legal_top.iter().map(|&ci| prob(actions[ci])).sum();
        let redirect = if legal_top.is_empty() || dp.fouls[side_idx(me)] + 1 >= MAX_FOULS {
            None
        } else if den > 0.0 {
            Some(legal_top.iter().map(|&ci| prob(actions[ci]) * vals[ci][si].unwrap()).sum::<f64>() / den)
        } else {
            Some(legal_top.iter().map(|&ci| vals[ci][si].unwrap()).sum::<f64>() / legal_top.len() as f64)
        };
        for ci in 0..actions.len() {
            filled[ci][si] = match vals[ci][si] {
                Some(v) => v,
                None => {
                    foul_rate[ci] += 1.0 / n as f64;
                    match redirect {
                        Some(v) => v,
                        None => foul_leaf_value(net, dp, actions[ci]),
                    }
                }
            };
        }
    }

    let summarize = |ci: usize| -> MoveEval {
        let row = &filled[ci];
        let q = row.iter().sum::<f64>() / n as f64;
        let var = row.iter().map(|v| (v - q).powi(2)).sum::<f64>() / n as f64;
        let a = actions[ci];
        MoveEval {
            usi: net.decode_usi(a, me).unwrap_or_default(),
            p: prob(a),
            q: Some(q),
            se: Some((var / n as f64).sqrt()),
            foul: foul_rate[ci],
            recommended: ci < top.len(),
        }
    };
    let mut cands: Vec<MoveEval> = (0..top.len()).map(summarize).collect();
    let qv = |c: &MoveEval| c.q.unwrap_or(0.0);
    let pm: f64 = cands.iter().map(|c| c.p).sum();
    let expected = if pm > 0.0 {
        cands.iter().map(|c| c.p * qv(c)).sum::<f64>() / pm
    } else {
        cands.iter().map(qv).sum::<f64>() / cands.len() as f64
    };
    cands.sort_by(|a, b| qv(b).total_cmp(&qv(a)));
    let index_of = |a: usize| actions.iter().position(|&x| x == a).unwrap();
    let played = played_action.map(|a| summarize(index_of(a)));
    let extra = extra_actions.iter().map(|(_, a)| summarize(index_of(*a))).collect();

    Ok(Analysis {
        side: me,
        view: opt.view,
        net: net.name().to_string(),
        value: f64::from(value),
        expected: Some(expected),
        cands,
        played,
        played_foul: dp.next.as_ref().is_some_and(|n| n.1),
        extra,
        rejected,
        pool: pool_len,
        tainted,
        samples: n,
        ms: t0.elapsed().as_millis() as u64,
    })
}

fn leaf_value(net: &dyn ReviewNet, leaf: Leaf) -> f64 {
    match leaf {
        Leaf::Terminal(v) => f64::from(v),
        Leaf::Decision { view, log, foul_tried } => f64::from(net.eval(&view, &log, &foul_tried).1),
    }
}

/// 手番側の視点の1サンプル: 粒子 `world` で `mv` を指し、推定器の相手モデルで応手1手（`rl_search` と同じ）
fn player_leaf(net: &dyn ReviewNet, dp: &DecisionPoint, world: &Position, mv: &ShogiMove, seed: u64) -> f64 {
    let view = dp.view();
    let log = dp.log();
    let me = dp.side;
    let (mut captures, mut touched) = my_squares(log);
    let captured = match mv {
        ShogiMove::Board { to, .. } => world.piece_at(*to).is_some(),
        ShogiMove::Drop { .. } => false,
    };
    push_move_squares(mv, captured, &mut captures, &mut touched);
    let my_fouls = dp.tried.len() as u32;
    let mut rng = StdRng::seed_from_u64(seed);
    let leaf = step_leaf(&view, log, &dp.tried, world, mv, |next| {
        predict_opp_reply(next, me, &captures, &touched, my_fouls, &mut rng)
    });
    leaf_value(net, leaf)
}

/// 反則の末端（同じ手番の決定点の価値。反則上限なら負け）
fn foul_leaf_value(net: &dyn ReviewNet, dp: &DecisionPoint, action: usize) -> f64 {
    let me = dp.side;
    if dp.fouls[side_idx(me)] + 1 >= MAX_FOULS {
        return -1.0;
    }
    let usi = net.decode_usi(action, me).unwrap_or_default();
    let mut log = clone_log(dp.log());
    log.record(Observation::MyFoul { move_number: dp.pos.move_number(), usi: usi.clone() });
    let mut tried = dp.tried.clone();
    tried.insert(usi);
    let mut fouls = dp.fouls;
    fouls[side_idx(me)] += 1;
    f64::from(net.eval(&make_view(&dp.pos, me, &fouls), &log, &tried).1)
}

/// 自分から見た終局の価値（審判と同じ順: 詰み・ステイルメイト > 手数上限）
fn terminal(pos: &Position, me: Color) -> Option<f64> {
    match pos.outcome() {
        Some(Outcome::Checkmate { winner }) | Some(Outcome::Stalemate { winner }) => {
            Some(if winner == me { 1.0 } else { -1.0 })
        }
        None if pos.move_number().saturating_sub(1) >= MAX_PLIES => Some(0.0),
        None => None,
    }
}

/// 神視点の1サンプル: 真の局面で `mv`（合法）を指し、相手は自分の観測履歴から方策ネットで応手を引く
/// （反則なら審判どおり手番維持で引き直す。反則上限なら相手の負け）。その後の自分の決定点の価値
fn truth_leaf(net: &dyn ReviewNet, dp: &DecisionPoint, mv: &ShogiMove, seed: u64) -> f64 {
    let me = dp.side;
    let opp = me.other();
    let mut pos = dp.pos.clone();
    let mut logs = [clone_log(&dp.logs[0]), clone_log(&dp.logs[1])];
    let mut fouls = dp.fouls;
    let captured = pos.play_unchecked(mv);
    add_move_obs(me, mv, captured, &pos, &mut logs);
    if let Some(v) = terminal(&pos, me) {
        return v;
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tried: HashSet<String> = HashSet::new();
    loop {
        let view = make_view(&pos, opp, &fouls);
        let olog = &logs[side_idx(opp)];
        let mask = net.mask(&view, olog, &tried);
        let (logits, _) = net.eval(&view, olog, &tried);
        let legal: Vec<usize> = (0..mask.len()).filter(|&a| mask[a]).collect();
        if legal.is_empty() {
            return 0.0;
        }
        let max = legal.iter().map(|&a| logits[a]).fold(f32::MIN, f32::max);
        let ws: Vec<f64> = legal.iter().map(|&a| f64::from(logits[a] - max).exp()).collect();
        let mut r = rng.random::<f64>() * ws.iter().sum::<f64>();
        let mut pick = *legal.last().unwrap();
        for (&a, w) in legal.iter().zip(&ws) {
            if r < *w {
                pick = a;
                break;
            }
            r -= w;
        }
        let reply = net.decode(pick, opp).expect("マスク内の行動は復号できる");
        if !pos.is_legal(&reply) {
            let usi = reply.to_usi();
            add_foul_obs(opp, usi.clone(), &pos, &mut logs, &mut fouls);
            if fouls[side_idx(opp)] >= MAX_FOULS {
                return 1.0;
            }
            tried.insert(usi);
            continue;
        }
        let captured = pos.play_unchecked(&reply);
        add_move_obs(opp, &reply, captured, &pos, &mut logs);
        break;
    }
    if let Some(v) = terminal(&pos, me) {
        return v;
    }
    let view = make_view(&pos, me, &fouls);
    f64::from(net.eval(&view, &logs[side_idx(me)], &HashSet::new()).1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(json: &str) -> GameRecord {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn ステップはサイトの棋譜再生と同じ順に数える() {
        // 1手目 7g7f の前に先手の反則1回、2手目の前に後手の反則1回
        let g = game(
            r#"{"moves":[{"usi":"7g7f","byColor":"sente","ms":1,"foulsBefore":0},{"usi":"3c3d","byColor":"gote"}],
                "foulAttempts":[{"moveNumber":1,"byColor":"sente","usi":"2h2c"},{"moveNumber":2,"byColor":"gote","usi":"8b8g"}]}"#,
        );
        assert_eq!(step_count(&g), 4);
        let d0 = decision_at(&g, 0).unwrap().unwrap();
        assert_eq!(d0.side, Color::Sente);
        assert_eq!(d0.next, Some(("2h2c".into(), true)));
        let d1 = decision_at(&g, 1).unwrap().unwrap();
        assert!(d1.tried.contains("2h2c"));
        assert_eq!(d1.fouls, [1, 0]);
        assert_eq!(d1.next, Some(("7g7f".into(), false)));
        let d2 = decision_at(&g, 2).unwrap().unwrap();
        assert_eq!(d2.side, Color::Gote);
        assert!(d2.tried.is_empty());
        assert_eq!(d2.next, Some(("8b8g".into(), true)));
        let d4 = decision_at(&g, 4).unwrap().unwrap();
        assert_eq!(d4.side, Color::Sente);
        assert_eq!(d4.next, None);
        assert!(decision_at(&g, 5).is_err());
    }

    #[test]
    fn 指せない手は棋譜の誤りとして返す() {
        let g = game(r#"{"moves":[{"usi":"7g7e","byColor":"sente"}]}"#);
        assert!(decision_at(&g, 1).is_err());
    }

    #[test]
    // 本番の 192ch のネットで推論するので debug では 1本 10分を超える（release では数秒）。
    // CI は test.yml の release のステップで回す
    #[cfg_attr(debug_assertions, ignore = "release 専用（debug では推論が重い）")]
    fn 神視点と手番側の視点で評価できる() {
        let net = load_net(DEFAULT_NET).unwrap();
        let g = game(r#"{"moves":[{"usi":"7g7f","byColor":"sente"},{"usi":"3c3d","byColor":"gote"}]}"#);
        let dp = decision_at(&g, 2).unwrap().unwrap();
        let opt = Options { k: 3, n: 4, extra: vec!["2g2f".into(), "5a5b".into()], ..Options::default() };
        let truth = analyze(net.as_ref(), &dp, None, &Options { view: Viewpoint::Truth, ..opt.clone() }).unwrap();
        assert_eq!(truth.cands.len(), 3);
        assert_eq!(truth.extra.len(), 1);
        // 5a5b は後手の駒なので先手は指せない
        assert_eq!(truth.rejected.len(), 1);
        for c in truth.cands.iter().chain(&truth.extra) {
            assert!((-1.0..=1.0).contains(&c.q.unwrap()), "{c:?}");
        }
        // 同じ種なら同じ結果
        let again = analyze(net.as_ref(), &dp, None, &Options { view: Viewpoint::Truth, ..opt.clone() }).unwrap();
        assert_eq!(truth.cands.iter().map(|c| c.q).collect::<Vec<_>>(), again.cands.iter().map(|c| c.q).collect::<Vec<_>>());
        // スレッド数によらない
        let par = analyze(net.as_ref(), &dp, None, &Options { view: Viewpoint::Truth, threads: 3, ..opt.clone() }).unwrap();
        assert_eq!(truth.cands.iter().map(|c| c.q).collect::<Vec<_>>(), par.cands.iter().map(|c| c.q).collect::<Vec<_>>());

        // 速報は Q を読まない
        let quick = analyze(net.as_ref(), &dp, None, &Options { n: 0, ..opt.clone() }).unwrap();
        assert!(quick.cands.iter().all(|c| c.q.is_none()) && quick.expected.is_none());
        assert_eq!(quick.extra.len(), 1);

        let est = build_estimator(&dp, 1);
        let player = analyze(net.as_ref(), &dp, Some(&est), &opt).unwrap();
        assert_eq!(player.cands.len(), 3);
        assert!(player.pool >= 1);
    }

    #[test]
    // 本番の 192ch のネットで推論するので debug では 1本 10分を超える（release では数秒）。
    // CI は test.yml の release のステップで回す
    #[cfg_attr(debug_assertions, ignore = "release 専用（debug では推論が重い）")]
    fn 実際の反則は神視点で反則として数える() {
        let net = load_net(DEFAULT_NET).unwrap();
        // 先手の 2二角成 の試行（7六歩・3四歩の後なら合法なので、その前に角道を止めた形: 初手で試す）
        let g = game(r#"{"moves":[{"usi":"7g7f","byColor":"sente"}],"foulAttempts":[{"moveNumber":1,"byColor":"sente","usi":"8h2b+"}]}"#);
        let dp = decision_at(&g, 0).unwrap().unwrap();
        let a = analyze(net.as_ref(), &dp, None, &Options { view: Viewpoint::Truth, k: 2, n: 2, ..Options::default() }).unwrap();
        // 8h2b+ は自駒の配置から指せない（7g の歩が角道を塞いでいる）ので評価されない
        assert!(a.played.is_none());
        assert!(a.played_foul);
    }
}
