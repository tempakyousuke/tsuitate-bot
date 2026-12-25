//! Python から n 局を並列に回す RL 環境（`tsuitate_rl.VecEnv`）。
//!
//! 1局ぶんの進行（相手戦略の自動着手・マスク・終局）は本体の `tsuitate_bot::rl::env::EnvGame`。
//! ここは並列化（rayon、GIL を外して回す）と numpy 変換だけを持つ薄いラッパー。
//! 使い方と罠（報酬の色は step の前に控える等）は rl-env/README.md。
//!
//! 終局した局は `step` の中で自動的に新しい局へ差し替わる（次の `observe` は新しい局の初手）。
//! `auto_reset=False` なら終局した局はそのまま止まり（行動は -1 を渡す）、`reset()` で
//! まとめて新しい局にする（R-NaD のように1局を丸ごと集める学習用）。

use numpy::{PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::sync::Arc;

use tsuitate_bot::protocol::Color;
use tsuitate_bot::rl::action::NUM_ACTIONS;
use tsuitate_bot::rl::encode::{
    DROP_ROLE_PLANES, EXTRA_PLANE_GROUPS, NUM_PLANES, NUM_PLANES_DEDUCED, NUM_PLANES_V3, NUM_PLANES_V4, NUM_PLANES_V5, NUM_PLANES_V6,
    NUM_PLANES_V7, NUM_PLANES_V8, NUM_PLANES_V9, NUM_PLANES_V10, NUM_PLANES_V11, NUM_PLANES_V12, OBS_LEN, obs_len,
};
use tsuitate_bot::rl::env::{EnvGame, ForcedStats, GUARD_RADII, KING_ESCAPE_NAMES, OppNoise, Outcome, SpeedSum, StyleStats};
use tsuitate_bot::rl::forced::{ForcedBook, ForcedSides};
use tsuitate_bot::rl::move_class::MOVE_CLASS_NAMES;
use tsuitate_bot::rl::signals::{NUM_SIGNALS, SIGNAL_NAMES};
use tsuitate_bot::selfplay::{GameResult, MAX_PLIES, mix};
use tsuitate_bot::strategy::{self, Strategy};

type ObserveOut<'py> = (
    Bound<'py, PyArray4<f32>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray1<i8>>,
);
type StepOut<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<bool>>);

/// 終局した1局の記録
struct Finished {
    game_no: u32,
    learner: Option<Color>,
    /// 評価モードの相手の名前（自己対局は None。ハンデつきは `<名前>@<ε>` のまま）
    opponent: Option<String>,
    /// ハンデの雑音で指した相手の手の数
    noise_moves: u32,
    outcome: Outcome,
    style: StyleStats,
    /// 序盤の強制の記録 [先手, 後手]
    forced: [ForcedStats; 2],
    /// 最初の接触（駒取り・王手）の受理手の数
    contact_ply: Option<u32>,
    /// 最初の接触より前の反則 [先手, 後手]
    fouls_precontact: [u32; 2],
    /// 各側の受理手が `EARLY_MOVES` に届くまでの反則 [先手, 後手]
    fouls_early: [u32; 2],
}

/// 新しい局を作るのに要る設定（`VecEnv` 本体は Sync でないので、並列に作るときはこれだけ渡す）
#[derive(Clone)]
struct GameSpec {
    /// 評価モードの相手（`strategy::make` の名前）。空なら自己対局。
    /// 局番号 g の局は `opponents[g % len]` と指す（相手1人なら全局がその相手。
    /// 複数ならリーグ学習で1つの env に相手を混ぜる。`VecEnv::new` の `opponents`）
    opponents: Vec<String>,
    seed: u64,
    /// 玉の周りの固めのボーナスの係数 λ（0 = 報酬は勝敗だけ）
    guard_bonus: f32,
    /// ボーナスに使う半径の `GUARD_RADII` の添字
    guard_radius_idx: usize,
    /// 速攻ボーナスの係数 λ（0 = 付けない）
    speed_bonus: f32,
    /// 速攻ボーナスの手数の尺度（この手数で速さ 0）
    speed_horizon: u32,
    /// 速攻ボーナスの配り方（勝った側だけ / 零和）
    speed_sum: SpeedSum,
    /// 序盤の強制（None = しない。`tsuitate_bot::rl::forced`）
    opening: Option<Arc<ForcedBook>>,
    /// 自己対局モードの env で、`opening_sides` の learner / opponent を「env の中の並びの偶奇」で読む
    /// （偶数番目の局は先手が学習側。`VecEnv::new` の `opening_index_learner`）
    opening_index_learner: bool,
}

/// 序盤の強制の乱数列（`VecEnv::set_opening_seed`）と、その列の中の通し番号の起点
/// （`reset` のたびに起点を今の局番号へ移す: 学習の再開で局番号が 0 から数え直しても、
/// 同じ乱数列なら同じ局に同じ予定が付く）
#[derive(Clone, Copy)]
struct OpeningCtx {
    seed: u64,
    base: u32,
}

impl GameSpec {
    /// 終局の報酬 = 勝敗(±1) + λ_guard × 対局を通した玉の周りの占有率の平均（両者それぞれ）
    /// ＋速攻ボーナス（勝った側に λ_speed × 速さ。`Outcome::speed_bonus`）。
    /// λ_guard > 0、または λ_speed > 0 で `speed_sum="own"` のときは零和でなくなる
    fn rewards(&self, outcome: &Outcome, style: &StyleStats) -> [f32; 2] {
        let mut r = outcome.rewards();
        if self.guard_bonus != 0.0 {
            let g = style.guard_mean(self.guard_radius_idx);
            for (r, g) in r.iter_mut().zip(g) {
                *r += self.guard_bonus * g as f32;
            }
        }
        if self.speed_bonus != 0.0 {
            let b = outcome.speed_bonus(self.speed_bonus, self.speed_horizon, self.speed_sum);
            for (r, b) in r.iter_mut().zip(b) {
                *r += b;
            }
        }
        r
    }

    fn opponent(&self, game_no: u32) -> Option<&String> {
        (!self.opponents.is_empty()).then(|| &self.opponents[game_no as usize % self.opponents.len()])
    }

    fn learner(&self, game_no: u32) -> Option<Color> {
        self.opponent(game_no).map(|_| learner_of(game_no))
    }

    fn finished(&self, game: &EnvGame) -> Finished {
        Finished {
            game_no: game.game_no(),
            learner: self.learner(game.game_no()),
            opponent: self.opponent(game.game_no()).cloned(),
            noise_moves: game.noise_moves(),
            outcome: game.outcome().expect("終局した局だけを記録する"),
            style: *game.style(),
            forced: game.forced_stats(),
            contact_ply: game.contact_ply(),
            fouls_precontact: game.fouls_precontact(),
            fouls_early: game.fouls_early(),
        }
    }

    fn build(&self, game_no: u32, open: OpeningCtx) -> EnvGame {
        let game_seed = mix(self.seed ^ mix(u64::from(game_no)));
        let eps = self.opponent(game_no).map_or(0.0, |spec| split_noise(spec).1);
        let opp = self.opponent(game_no).map(|name| {
            make_opponent(name, game_seed).expect("相手の名前は new で検査済み")
        });
        let learner = opp.as_ref().map(|_| learner_of(game_no));
        match &self.opening {
            // 強制しない env はこれまでと同じ経路で作る
            None => match opp {
                None => EnvGame::selfplay(None, game_no),
                Some(opp) if eps > 0.0 => {
                    // ハンデ（相手の手の雑音）。乱数は局の seed から別の列を作る
                    let noise = OppNoise { eps, seed: mix(game_seed ^ 0x6e6f_6973_65) };
                    EnvGame::versus_noisy(learner_of(game_no), opp, game_no, noise)
                }
                Some(opp) => EnvGame::versus(None, learner_of(game_no), opp, game_no),
            },
            Some(book) => {
                // 強制の対象を決めるための学習側の色。評価モードは局番号の偶奇（`learner_of`）、
                // 自己対局モードで opening_index_learner なら env の中の並びの偶奇（相手の手を Python 側の
                // ネットが指す学習 = tsuitate-nn の `--league-device gpu` が、局を先後交互に並べる）
                let k = game_no - open.base;
                let plan_learner = learner.or_else(|| self.opening_index_learner.then(|| learner_of(k)));
                let plans = book.plans(open.seed, u64::from(k), plan_learner);
                EnvGame::with_forced(learner, opp, game_no, plans)
            }
        }
    }
}

#[pyclass(unsendable)]
struct VecEnv {
    games: Vec<EnvGame>,
    spec: GameSpec,
    next_game_no: u32,
    finished: Vec<Finished>,
    /// 終局した局を step の中で新しい局へ差し替えるか
    auto_reset: bool,    /// 観測のプレーン数（エンコーダの版。`rl::encode::obs_len`）
    planes: usize,
    /// 序盤の強制の乱数列（強制しない env では使わない）
    opening: OpeningCtx,
}

fn color_code(c: Color) -> i8 {
    match c {
        Color::Sente => 0,
        Color::Gote => 1,
    }
}

/// f32 → f16 のビット（最近接偶数丸め = torch の `.half()`・numpy の `astype(float16)` と同じ）。
/// half クレートのソフトウェア版と同じ手順（依存を増やさないため写した）。一致は tsuitate-nn の
/// rnad/tests/test_fast_collect.py が `f32_to_f16_bits` で numpy と突き合わせる
fn f32_to_f16(value: f32) -> u16 {
    let x = value.to_bits();
    let sign = x & 0x8000_0000;
    let exp = x & 0x7F80_0000;
    let man = x & 0x007F_FFFF;
    if exp == 0x7F80_0000 {
        // 無限大と NaN（NaN は仮数の上位ビットを残し、静かな NaN にする）
        let nan_bit = if man == 0 { 0 } else { 0x0200 };
        return ((sign >> 16) | 0x7C00 | nan_bit | (man >> 13)) as u16;
    }
    let half_sign = sign >> 16;
    let half_exp = ((exp >> 23) as i32) - 127 + 15;
    if half_exp >= 0x1F {
        return (half_sign | 0x7C00) as u16; // 桁あふれ → 無限大
    }
    if half_exp <= 0 {
        // f16 の非正規化数（小さすぎれば ±0）
        if 14 - half_exp > 24 {
            return half_sign as u16;
        }
        let man = man | 0x0080_0000;
        let mut half_man = man >> (14 - half_exp);
        let round_bit = 1 << (13 - half_exp);
        if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
            half_man += 1;
        }
        return (half_sign | half_man) as u16;
    }
    let half_man = man >> 13;
    let round_bit = 0x0000_1000;
    let bits = half_sign | ((half_exp as u32) << 10) | half_man;
    // 繰り上がりが指数へ伝わるのも IEEE の丸めと同じ（最大の有限値を超えれば無限大になる）
    if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
        (bits + 1) as u16
    } else {
        bits as u16
    }
}

/// 評価モードの学習側の色（偶数局で先手）
fn learner_of(game_no: u32) -> Color {
    if game_no % 2 == 0 {
        Color::Sente
    } else {
        Color::Gote
    }
}

/// 相手の指定 `<名前>` か `<名前>@<ε>`（**ハンデ**: 相手の手番ごとに確率 ε で、相手の戦略の手の代わりに
/// 真実の盤面の合法手から一様に選んだ手を指させる。`EnvGame::versus_noisy`）を (名前, ε) に分ける。
/// 末尾の `@` の後ろが 0〜1 の数でなければ、全体を名前として扱う（重みのパスに `@` があってもよい）
fn split_noise(spec: &str) -> (&str, f32) {
    if let Some((name, eps)) = spec.rsplit_once('@') {
        if let Ok(e) = eps.parse::<f32>() {
            if (0.0..=1.0).contains(&e) {
                return (name, e);
            }
        }
    }
    (spec, 0.0)
}

fn make_opponent(spec: &str, seed: u64) -> Option<Box<dyn Strategy + Send>> {
    let (name, _) = split_noise(spec);
    strategy::make_seeded(name, seed).or_else(|| strategy::make(name))
}

/// `count` 局を新しく作る（GIL の外で呼ぶ）。局番号は連番で割り当て、構築（評価モードでは
/// 相手の初手まで）は rayon で並列に行う。作った直後に終局した局（相手の即投了など）は
/// `finished` に記録して作り直す。返す局は局番号の昇順
fn build_fresh(
    spec: &GameSpec,
    next_game_no: &mut u32,
    finished: &mut Vec<Finished>,
    count: usize,
    open: OpeningCtx,
) -> Vec<EnvGame> {
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let need = count - out.len();
        let first = *next_game_no;
        *next_game_no += need as u32;
        let built: Vec<EnvGame> = (first..first + need as u32)
            .into_par_iter()
            .map(|g| spec.build(g, open))
            .collect();
        for game in built {
            if game.outcome().is_none() {
                out.push(game);
            } else {
                finished.push(spec.finished(&game));
            }
        }
    }
    out
}

#[pymethods]
impl VecEnv {
    #[new]
    #[pyo3(signature = (n, opponent=None, seed=0, auto_reset=true, guard_bonus=0.0, guard_radius=1, opponents=None, speed_bonus=0.0, speed_horizon=MAX_PLIES, speed_sum="own", planes=NUM_PLANES, openings=None, opening_weights=None, opening_prob=0.0, opening_len=None, opening_sides="both", opening_seed=None, opening_index_learner=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        n: usize,
        opponent: Option<String>,
        seed: u64,
        auto_reset: bool,
        guard_bonus: f32,
        guard_radius: i8,
        opponents: Option<Vec<String>>,
        speed_bonus: f32,
        speed_horizon: u32,
        speed_sum: &str,
        planes: usize,
        openings: Option<Vec<Vec<String>>>,
        opening_weights: Option<Vec<f64>>,
        opening_prob: f64,
        opening_len: Option<(u32, u32)>,
        opening_sides: &str,
        opening_seed: Option<u64>,
        opening_index_learner: bool,
    ) -> PyResult<Self> {
        if n == 0 {
            return Err(PyValueError::new_err("n は 1 以上"));
        }
        if obs_len(planes).is_none() {
            return Err(PyValueError::new_err(format!(
                "planes は {NUM_PLANES}（v1）・{NUM_PLANES_DEDUCED}（v2 = 確定事実のプレーンつき）・\
                 {NUM_PLANES_V3}（v3 = v2 ＋相手の持ち駒の上界と相手の反則の時系列）・\
                 {NUM_PLANES_V4}（v4 = v3 ＋玉の移動で反則したマス）・\
                 {NUM_PLANES_V5}（v5 = v4 ＋取った駒・取られた駒の一覧）・\
                 {NUM_PLANES_V6}（v6 = v5 ＋締めた相手玉の候補・王手からの手数・逃げた王手駒の候補・自駒の利き・自玉の筋・相手の手数の合計・相手に位置が伝わっている自駒）・\
                 {NUM_PLANES_V7}（v7 = v6 ＋飛び駒の線の先の確定駒）・\
                 {NUM_PLANES_V8}（v8 = v7 ＋歩以外の打ちの反則を駒種でまとめたもの・締めた相手玉の候補の規則4込み・初期配置の桂の居場所・相手の盤上の駒数の下界と上界）・\
                 {NUM_PLANES_V9}（v9 = v8 ＋マスク版8の推論の王手駒の候補と逃げた王手駒の候補・締めた相手玉の候補の規則1〜6・相手の持ち駒の合計の下界と上界）・\
                 {NUM_PLANES_V10}（v10 = v9 ＋相手玉がいないと最後に確かめてからの鮮度・相手の直近の手の種類・締めた相手玉の候補の規則1〜9）・\
                 {NUM_PLANES_V11}（v11 = v10 ＋過去の移動の反則を移動元・向きごとに・持ち越した遮り）・\
                 {NUM_PLANES_V12}（v12 = v11 ＋空と確かめたマスの鮮度・相手の駒を最後に見たマスの鮮度・王手が消える見込み）\
                 のどれか（{planes}）"
            )));
        }
        if !guard_bonus.is_finite() {
            return Err(PyValueError::new_err("guard_bonus は有限の値"));
        }
        if !speed_bonus.is_finite() {
            return Err(PyValueError::new_err("speed_bonus は有限の値"));
        }
        if speed_horizon == 0 {
            return Err(PyValueError::new_err("speed_horizon は 1 以上"));
        }
        let Some(speed_sum) = SpeedSum::parse(speed_sum) else {
            return Err(PyValueError::new_err(format!(
                "speed_sum は \"own\" か \"zero\"（{speed_sum}）"
            )));
        };
        let Some(guard_radius_idx) = GUARD_RADII.iter().position(|&r| r == guard_radius) else {
            return Err(PyValueError::new_err(format!(
                "guard_radius は {GUARD_RADII:?} のどれか"
            )));
        };
        // `opponents` は局番号 g の局の相手を `opponents[g % len]` で決める（リーグ学習で1つの env に
        // 相手を混ぜる。相手ごとに env を分けると、相手の推論が env の数だけ直列になる）。
        // 局番号の偶奇で学習側の色が決まるので、相手ごとの局は偶数個ずつ並べると先後がそろう
        let opponents = match (opponent, opponents) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err("opponent と opponents は片方だけ指定する"));
            }
            (Some(name), None) => vec![name],
            (None, Some(list)) if list.is_empty() => {
                return Err(PyValueError::new_err("opponents が空"));
            }
            (None, Some(list)) => list,
            (None, None) => vec![],
        };
        let mut checked = std::collections::HashSet::new();
        for name in &opponents {
            if checked.insert(name.as_str()) && make_opponent(name, 0).is_none() {
                return Err(PyValueError::new_err(format!("未知の戦略: {name}")));
            }
        }
        // 序盤の強制（docs/rl-opening-diversity.md）。先後それぞれ独立に確率 opening_prob で、
        // その側の最初の数手を openings（先手視点の USI の並び。後手は点対称にミラー）から指させる
        let Some(sides) = ForcedSides::parse(opening_sides) else {
            return Err(PyValueError::new_err(format!(
                "opening_sides は both / sente / gote / learner / opponent（{opening_sides}）"
            )));
        };
        let opening = match openings {
            None => {
                if opening_prob != 0.0 || opening_weights.is_some() || opening_len.is_some() {
                    return Err(PyValueError::new_err(
                        "opening_prob / opening_weights / opening_len は openings と一緒に渡す",
                    ));
                }
                None
            }
            Some(lines) => {
                if opening_prob > 0.0 && opponents.iter().any(|o| split_noise(o).1 > 0.0) {
                    return Err(PyValueError::new_err(
                        "序盤の強制はハンデつきの相手（<名前>@<ε>）と一緒に使えない",
                    ));
                }
                let book = ForcedBook::new(&lines, opening_weights.as_deref(), opening_prob, opening_len, sides)
                    .map_err(PyValueError::new_err)?;
                if sides.needs_learner() && opponents.is_empty() && !opening_index_learner {
                    return Err(PyValueError::new_err(
                        "opening_sides の learner / opponent は評価モード（opponent / opponents）か、\
                         自己対局モードの opening_index_learner=True でだけ使える",
                    ));
                }
                if opening_index_learner && (!opponents.is_empty() || auto_reset || !sides.needs_learner()) {
                    // 並びの偶奇で学習側を決めるので、局を途中で差し替える auto_reset とは使えない
                    return Err(PyValueError::new_err(
                        "opening_index_learner は自己対局モード・auto_reset=False・opening_sides が \
                         learner / opponent のときだけ使える",
                    ));
                }
                if opening_prob > 0.0 && (guard_bonus != 0.0 || speed_bonus != 0.0) {
                    // 強制した手で囲った形・延びた手数がボーナスに入ってしまう
                    return Err(PyValueError::new_err(
                        "序盤の強制は guard_bonus / speed_bonus と一緒に使えない",
                    ));
                }
                // p = 0 は強制しない env と同じ経路にする（ビット単位で同じことを保つ）
                (opening_prob > 0.0).then(|| Arc::new(book))
            }
        };
        let spec = GameSpec {
            opponents,
            seed,
            guard_bonus,
            guard_radius_idx,
            speed_bonus,
            speed_horizon,
            speed_sum,
            opening,
            opening_index_learner,
        };
        let mut next_game_no = 0;
        let mut finished = vec![];
        let open = OpeningCtx { seed: opening_seed.unwrap_or(seed), base: 0 };
        let games = py.detach(|| build_fresh(&spec, &mut next_game_no, &mut finished, n, open));
        Ok(VecEnv {
            games,
            spec,
            next_game_no,
            finished,
            auto_reset,
            planes,
            opening: open,
        })
    }

    /// 全局を新しい局にする（途中の局は記録せずに捨てる）。序盤の強制の通し番号はここから数え直す
    fn reset(&mut self, py: Python<'_>) {
        let n = self.games.len();
        self.opening.base = self.next_game_no;
        let VecEnv {
            games,
            spec,
            next_game_no,
            finished,
            opening,
            ..
        } = self;
        let open = *opening;
        *games = py.detach(|| build_fresh(spec, next_game_no, finished, n, open));
    }

    /// 序盤の強制の乱数列を替える（**次に作る局から**効く。今の局は変えない）。
    /// 学習は更新ごとに `seed*1_000_003 + step` のような値を渡してから `reset` する
    /// （同じ step から再開すれば同じ局に同じ予定が付く）
    fn set_opening_seed(&mut self, seed: u64) {
        self.opening.seed = seed;
    }

    /// 各局の序盤の強制の手数 `[n, 2]`（[先手, 後手]、今の局。診断用で方策の入力には使わない）
    fn forced_moves<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let v: Vec<i32> = self
            .games
            .iter()
            .flat_map(|g| g.forced_stats().map(|f| f.moves as i32))
            .collect();
        PyArray1::from_vec(py, v).reshape([self.games.len(), 2])
    }

    /// 各局がまだ終局していないか（`auto_reset=False` で止まった局は False）
    fn alive<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        let v: Vec<bool> = self.games.iter().map(|g| g.outcome().is_none()).collect();
        PyArray1::from_vec(py, v)
    }

    /// 各局のここまでの受理手の数 `[n]`（int32。`Referee::plies`。反則では増えない。終局した局は終局時の値）。
    /// 補助ヘッドの手数帯別の集計など、学習の記録・診断用
    fn plies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        let v: Vec<i32> = self.games.iter().map(|g| g.referee().plies() as i32).collect();
        PyArray1::from_vec(py, v)
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.games.len()
    }

    /// 各局の今の手番の (観測, マスク, 手番の色)。終局して止まっている局のマスクは空
    // &mut なのは rayon で局を分けるため（相手戦略は Send だが Sync ではない）
    fn observe<'py>(&mut self, py: Python<'py>) -> PyResult<ObserveOut<'py>> {
        let n = self.games.len();
        let planes = self.planes;
        let len = planes * 81;
        let games = &mut self.games;
        let (obs, mask) = py.detach(|| {
            let mut obs = vec![0.0f32; n * len];
            let mut mask = vec![false; n * NUM_ACTIONS];
            obs.par_chunks_mut(len)
                .zip(mask.par_chunks_mut(NUM_ACTIONS))
                .zip(games.par_iter_mut())
                .for_each(|((o, m), g): ((&mut [f32], &mut [bool]), &mut EnvGame)| {
                    g.observe_into(o);
                    // 終局して止まっている局（auto_reset=False）はマスクが空 = 全部 false のまま
                    if !g.mask().is_empty() {
                        m.copy_from_slice(g.mask());
                    }
                });
            (obs, mask)
        });
        let player: Vec<i8> = self.games.iter().map(|g| color_code(g.to_move())).collect();
        Ok((
            PyArray1::from_vec(py, obs).reshape([n, planes, 9, 9])?,
            PyArray1::from_vec(py, mask).reshape([n, NUM_ACTIONS])?,
            PyArray1::from_vec(py, player),
        ))
    }

    /// **終局していない局だけ**の (観測の fp16 のビット [m, planes·81] u16, 合法手の添字 i16, 行ごとの個数 i32,
    /// 手番の色 i8)。並びは局の添字の昇順で、`observe()` の結果を生きている局の行に絞り、観測を fp16 に丸め
    /// （torch の `.half()` と同じ最近接偶数）、マスクを行ごとに昇順の添字へ詰めたものとビット単位で同じ。
    /// tsuitate-nn の `rnad.collect(fast="rust")` が使う（docs/rl-learning-speed.md「さらに速くする」の S1）。
    /// 終局して止まっている局（auto_reset=False）の観測を作らないぶん、`observe` より軽い
    fn observe_alive_f16_csr<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray2<u16>>,
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i8>>,
    )> {
        let len = self.planes * 81;
        let mut live: Vec<&mut EnvGame> = self.games.iter_mut().filter(|g| g.outcome().is_none()).collect();
        let n = live.len();
        let player: Vec<i8> = live.iter().map(|g| color_code(g.to_move())).collect();
        let (obs16, cols, counts) = py.detach(|| {
            let mut obs16 = vec![0u16; n * len];
            let per_game: Vec<Vec<i16>> = obs16
                .par_chunks_mut(len)
                .zip(live.par_iter_mut())
                .map_init(
                    || vec![0.0f32; len],
                    |buf, (o, g)| {
                        g.observe_into(buf);
                        for (d, &s) in o.iter_mut().zip(buf.iter()) {
                            *d = f32_to_f16(s);
                        }
                        g.mask().iter().enumerate().filter(|&(_, &m)| m).map(|(i, _)| i as i16).collect()
                    },
                )
                .collect();
            let counts: Vec<i32> = per_game.iter().map(|c| c.len() as i32).collect();
            (obs16, per_game.concat(), counts)
        });
        Ok((
            PyArray1::from_vec(py, obs16).reshape([n, len])?,
            PyArray1::from_vec(py, cols),
            PyArray1::from_vec(py, counts),
            PyArray1::from_vec(py, player),
        ))
    }

    /// 各局に行動を1つずつ適用する。終局した局は [先手,後手] の報酬と done=True を返し、
    /// 新しい局へ差し替える。
    ///
    /// **行動はバッチ全体を先に検査する**: 1つでも範囲外・マスク外があれば、どの局も
    /// 進めずに `ValueError` を返す（一部の局だけ進むと、終局した局の報酬が失われる）。
    /// `auto_reset=False` で終局して止まっている局には -1 を渡す（それ以外の値は拒否）
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<StepOut<'py>> {
        let n = self.games.len();
        let raw = actions.as_slice()?;
        if raw.len() != n {
            return Err(PyValueError::new_err(format!(
                "actions の長さ {} が局数 {n} と違う",
                raw.len()
            )));
        }
        let mut actions: Vec<Option<usize>> = Vec::with_capacity(n);
        let mut errors = vec![];
        for (i, (&a, g)) in raw.iter().zip(&self.games).enumerate() {
            if g.outcome().is_some() {
                // auto_reset=False で止まっている局（auto_reset=True では起きない）
                if a == -1 {
                    actions.push(None);
                } else {
                    errors.push(format!("env {i}: 終局済みの局には -1 を渡す（{a}）"));
                }
                continue;
            }
            match usize::try_from(a) {
                Ok(a) => match g.check_action(a) {
                    Ok(()) => actions.push(Some(a)),
                    Err(e) => errors.push(format!("env {i}: {e:?}")),
                },
                Err(_) => errors.push(format!("env {i}: 負の行動 {a}")),
            }
        }
        if !errors.is_empty() {
            return Err(PyValueError::new_err(errors.join(" / ")));
        }

        let VecEnv {
            games,
            spec,
            next_game_no,
            finished,
            auto_reset,
            opening,
            ..
        } = self;
        let auto_reset = *auto_reset;
        let open = *opening;
        let (rewards, done, internal) = py.detach(|| {
            let results: Vec<_> = games
                .par_iter_mut()
                .zip(actions.par_iter())
                .map(|(g, &a)| match a {
                    Some(a) => g.step(a),
                    None => Ok(None),
                })
                .collect();
            let mut rewards = vec![0.0f32; n * 2];
            let mut done = vec![false; n];
            let mut internal = vec![];
            for (i, r) in results.into_iter().enumerate() {
                match r {
                    Ok(None) => {}
                    Ok(Some(outcome)) => {
                        let reward = spec.rewards(&outcome, games[i].style());
                        rewards[2 * i..2 * i + 2].copy_from_slice(&reward);
                        done[i] = true;
                    }
                    // 検査済みなので起きない（起きたら環境の不具合）
                    Err(e) => internal.push(format!("env {i}: {e:?}")),
                }
            }
            // 終局した局を記録し、auto_reset なら新しい局へ差し替える（新しい局の構築も並列）
            let ended: Vec<usize> = (0..n).filter(|&i| done[i]).collect();
            for &i in &ended {
                finished.push(spec.finished(&games[i]));
            }
            if auto_reset {
                let fresh = build_fresh(spec, next_game_no, finished, ended.len(), open);
                for (i, game) in ended.into_iter().zip(fresh) {
                    games[i] = game;
                }
            }
            (rewards, done, internal)
        });
        if !internal.is_empty() {
            return Err(PyRuntimeError::new_err(internal.join(" / ")));
        }
        Ok((
            PyArray1::from_vec(py, rewards).reshape([n, 2])?,
            PyArray1::from_vec(py, done),
        ))
    }

    /// 各局の今の手番から見た真実の盤面のラベル `[n, 81]`（int8。−1 = 自駒、0 = 空き、
    /// 1〜14 = 相手の駒種。マスと向きは `observe` と同じ。`EnvGame::truth_into`）。
    /// **補助損失・診断専用**で、方策の入力には使わない。終局して止まっている局は終局時の盤面
    fn truth<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i8>>> {
        let n = self.games.len();
        let mut out = vec![0i8; n * 81];
        for (o, g) in out.chunks_mut(81).zip(&self.games) {
            g.truth_into(o);
        }
        PyArray1::from_vec(py, out).reshape([n, 81])
    }

    /// 各局の今の手番の**自玉の逃げ場のラベル** `[n, 8]`（int8。並びは `KING_ESCAPE_NAMES` = 手番側から見た
    /// 前左・前・前右・左・右・後左・後・後右。−1 = 数えない〔盤外・自駒・終局した局〕、0 = 真実の盤面で玉が
    /// そこへ動けない、1 = 動ける。`EnvGame::king_escape_into`）。**補助損失のラベル専用**で、方策の入力には使わない
    fn king_escape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i8>>> {
        let n = self.games.len();
        let mut out = vec![-1i8; n * 8];
        for (o, g) in out.chunks_mut(8).zip(&self.games) {
            g.king_escape_into(o);
        }
        PyArray1::from_vec(py, out).reshape([n, 8])
    }

    /// 各局の今の手番で行動 `actions[i]` を指したときの**手の区分** `[n]`（int8。`MOVE_CLASS_NAMES` の添字。
    /// `rl::move_class`。手番側の観測だけで決まる）。負の行動・終局した局・マスク外の行動は −1。
    /// 状態は変えないので `step` の前に呼ぶ。**補助損失のラベル専用**で、方策の入力には使わない
    // &mut なのは rayon で局を分けるため（observe と同じ）
    fn move_classes<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<i8>>> {
        let raw = actions.as_slice()?;
        if raw.len() != self.games.len() {
            return Err(PyValueError::new_err(format!(
                "actions の長さ {} が局数 {} と違う",
                raw.len(),
                self.games.len()
            )));
        }
        let games = &mut self.games;
        let out: Vec<i8> = py.detach(|| {
            games
                .par_iter_mut()
                .zip(raw.par_iter())
                .map(|(g, &a): (&mut EnvGame, &i64)| {
                    usize::try_from(a).ok().and_then(|a| g.move_class(a)).map_or(-1, |c| c as i8)
                })
                .collect()
        });
        Ok(PyArray1::from_vec(py, out))
    }

    /// 各局の**局の信号** `[n, 2, NUM_SIGNALS]`（f32。[先手, 後手] × `SIGNAL_NAMES` の並び。
    /// `rl::signals`）。累積の信号（受理手・反則・駒取り・王手など）と、今の真実の盤面から計算する状態の信号
    /// （駒の価値の合計・相手玉の周りへの利き・自玉の周りの自駒など）。終局して止まっている局は終局時の値。
    ///
    /// **報酬の整形・監視専用**（真実の盤面を読む信号を含むので、方策の入力には使わない）。
    /// 学習側は連続する2時点の差に重みを掛けて報酬にする（tsuitate-nn の `rnad/shaping.py`）
    ///
    /// 手番ごとに全局ぶん呼ぶので、局を rayon で分け、GIL も放す（一手詰めや利きの信号が重い。直列・GIL を
    /// 持ったままだと、768局の `--pipeline` の収集が約3倍遅くなり、重ねている更新も GIL 待ちで遅くなった）。
    // &mut なのは rayon で局を分けるため（observe と同じ。相手戦略は Send だが Sync ではない）
    fn signals<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let n = self.games.len();
        let games = &mut self.games;
        let out = py.detach(|| {
            let mut out = vec![0.0f32; n * 2 * NUM_SIGNALS];
            out.par_chunks_mut(2 * NUM_SIGNALS)
                .zip(games.par_iter_mut())
                .for_each(|(o, g): (&mut [f32], &mut EnvGame)| g.signals_into(o));
            out
        });
        PyArray1::from_vec(py, out).reshape([n, 2, NUM_SIGNALS])
    }

    /// 各局の今の手番について、**真実の盤面の合法手**から一様に選んだ行動番号 `[n]`（i64）。`u` は局ごとの
    /// 一様乱数 [0, 1)（Python 側で引く）で、**負の値の局は選ばずに −1 を返す**（終局した局も −1）。
    /// 相手のネットに指させる形（tsuitate-nn の `collect(opponents=...)`）でハンデつきの相手 `<名前>@<ε>` の
    /// 雑音の手を作るのに使う（`EnvGame::random_legal_action`。評価モードの `<名前>@<ε>` と同じ「合法手の乱数手」）。
    /// 返す行動はマスクの中にあるので、そのまま `step` に渡せる。方策の入力には使わない
    // &mut なのは rayon で局を分けるため（observe と同じ）
    fn random_legal_actions<'py>(
        &mut self,
        py: Python<'py>,
        u: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let u = u.as_slice()?;
        if u.len() != self.games.len() {
            return Err(PyValueError::new_err(format!(
                "u の長さ {} が局数 {} と違う",
                u.len(),
                self.games.len()
            )));
        }
        let games = &mut self.games;
        let out: Vec<i64> = py.detach(|| {
            games
                .par_iter_mut()
                .zip(u.par_iter())
                .map(|(g, &x): (&mut EnvGame, &f64)| {
                    if x < 0.0 {
                        return -1;
                    }
                    g.random_legal_action(x).map_or(-1, |a| a as i64)
                })
                .collect()
        });
        Ok(PyArray1::from_vec(py, out))
    }

    /// 評価モードで各局の学習側の色（0=先手 1=後手）。自己対局では -1。
    /// **今の局の色**なので、`step` が返す報酬の列を選ぶには step の前に取っておくこと
    fn learner_colors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i8>> {
        let v: Vec<i8> = self
            .games
            .iter()
            .map(|g| self.spec.learner(g.game_no()).map_or(-1, color_code))
            .collect();
        PyArray1::from_vec(py, v)
    }

    /// 前回の呼び出し以降に終局した局の記録を取り出す
    fn pop_finished<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = vec![];
        for f in self.finished.drain(..) {
            let d = PyDict::new(py);
            d.set_item("game_no", f.game_no)?;
            let winner = match f.outcome.result {
                GameResult::Win(c) => Some(color_code(c)),
                GameResult::Draw => None,
            };
            d.set_item("winner", winner)?;
            d.set_item("reason", f.outcome.reason)?;
            d.set_item("plies", f.outcome.plies)?;
            d.set_item("fouls", f.outcome.fouls.to_vec())?;
            d.set_item("learner", f.learner.map(color_code))?;
            d.set_item("opponent", f.opponent)?;
            d.set_item("noise_moves", f.noise_moves)?;
            // 玉の周りを固める戦法の集計（[先手, 後手]）。guard_r1 / guard_r2 は半径1（8近傍）/
            // 半径2 の占有率の対局平均、near_* は自玉から距離2以内の打ち・打ちの反則・駒取りの回数
            for (r, &radius) in GUARD_RADII.iter().enumerate() {
                d.set_item(format!("guard_r{radius}"), f.style.guard_mean(r).to_vec())?;
            }
            d.set_item("near_drops", f.style.near_drops.to_vec())?;
            d.set_item("near_drop_fouls", f.style.near_drop_fouls.to_vec())?;
            d.set_item("near_captures", f.style.near_captures.to_vec())?;
            // 序盤の強制（[先手, 後手]。強制しない側は line / stop が None、moves が 0）と、
            // 最初の接触（どちらかの駒取り・王手）の受理手の数・それより前の反則
            d.set_item("forced_moves", f.forced.map(|x| x.moves).to_vec())?;
            d.set_item("forced_line", f.forced.map(|x| x.line).to_vec())?;
            d.set_item("forced_stop", f.forced.map(|x| x.stop).to_vec())?;
            d.set_item("contact_ply", f.contact_ply)?;
            d.set_item("fouls_precontact", f.fouls_precontact.to_vec())?;
            // 各側の受理手が EARLY_MOVES（12）に届くまでの反則。速攻どうしは7〜8手目でぶつかるので
            // fouls_precontact はほぼ 0 になる。相手の序盤が変わったときの反則はこちらで見る
            d.set_item("fouls_early", f.fouls_early.to_vec())?;
            out.push(d);
        }
        Ok(out)
    }
}

/// 対局記録（JSONL）を教師にする模倣学習のデータセット（M2a）。
///
/// 読み込み時に真実を `Referee` で再生し、**記録した側の観測が記録と一致し、記録の勝敗が
/// 再生の裁定と一致する局だけ**を残す（食い違う局は `skipped` に数える。勝敗は価値の教師になるので、
/// 勝者の取り違え・読めない結果・途中で切れた記録を通さない）。エンコードは局単位で `encode_games` を呼ぶ
/// （試行ごとに観測を保持すると重いので、呼ぶたびに再生し直す。局単位で並列）。
#[pyclass(unsendable)]
struct RecordDataset {
    games: Vec<LoadedGame>,
    skipped: Vec<(String, String)>,
}

struct LoadedGame {
    path: String,
    end: tsuitate_bot::protocol::GameEndPayload,
    /// 検査済みの勝敗（価値の教師の元）
    result: GameResult,
    /// 試行数
    attempts: usize,
    /// 着手列と反則試行列の署名（同じ棋譜を学習/検証の両方へ入れないための分割キー）
    signature: String,
}

fn game_signature(end: &tsuitate_bot::protocol::GameEndPayload) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for m in &end.moves {
        m.usi.hash(&mut h);
    }
    for f in &end.foul_attempts {
        (f.move_number, &f.usi).hash(&mut h);
    }
    format!("{:016x}", h.finish())
}

/// 1局の全試行をエンコードした結果
#[derive(Default)]
struct Encoded {
    obs: Vec<f32>,
    mask: Vec<bool>,
    action: Vec<i64>,
    side: Vec<i8>,
    value: Vec<f32>,
    foul: Vec<bool>,
    game: Vec<i32>,
    /// マスクの外にあった教師の手。観測から反則が確定する手（`action::legal_mask` の除外）を
    /// 教師が試みたぶんだけ出る（それ以外で出ればエンコードかマスクの不具合）
    outside_mask: usize,
}

fn encode_game(g: &LoadedGame, game_idx: usize) -> Encoded {
    use tsuitate_bot::rl::action::{encode_usi, legal_mask};
    use tsuitate_bot::rl::encode::encode_into;
    use tsuitate_bot::rl::records::replay;
    let (end, result) = (&g.end, g.result);
    let mut e = Encoded::default();
    e.obs.reserve(g.attempts * OBS_LEN);
    e.mask.reserve(g.attempts * NUM_ACTIONS);
    let _ = replay(end, |r, a| {
        let view = r.view(a.side, [0, 0], game_idx as u32);
        let mask = legal_mask(&view, r.log(a.side), r.foul_tried(a.side));
        let Some(action) = encode_usi(&a.usi, a.side).filter(|&x| mask[x]) else {
            e.outside_mask += 1;
            return;
        };
        let start = e.obs.len();
        e.obs.resize(start + OBS_LEN, 0.0);
        encode_into(&view, r.log(a.side), r.foul_tried(a.side), &mut e.obs[start..]);
        e.mask.extend_from_slice(&mask);
        e.action.push(action as i64);
        e.side.push(color_code(a.side));
        e.value.push(match result {
            GameResult::Win(c) if c == a.side => 1.0,
            GameResult::Win(_) => -1.0,
            GameResult::Draw => 0.0,
        });
        e.foul.push(a.foul);
        e.game.push(game_idx as i32);
    });
    e
}

type BatchOut<'py> = (
    Bound<'py, PyArray4<f32>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i32>>,
);

#[pymethods]
impl RecordDataset {
    #[new]
    fn new(py: Python<'_>, paths: Vec<String>) -> Self {
        use tsuitate_bot::rl::records::{
            recorded_observations, replay, same_observations, verify_outcome,
        };
        let loaded: Vec<_> = py.detach(|| {
            paths
                .par_iter()
                .map(|p| {
                    let content = std::fs::read_to_string(p).map_err(|e| e.to_string())?;
                    let (color, end) = tsuitate_bot::truth_replay::parse_bot_and_end(&content)
                        .ok_or("match/end 行が無い")?;
                    let mut n = 0usize;
                    let r = replay(&end, |_, _| n += 1).map_err(|e| format!("{e:?}"))?;
                    if !same_observations(r.log(color).events(), &recorded_observations(&content)) {
                        return Err("再生した観測が記録と食い違う".to_string());
                    }
                    let result = verify_outcome(&end, &r).map_err(|e| format!("{e:?}"))?;
                    Ok(LoadedGame {
                        path: p.clone(),
                        signature: game_signature(&end),
                        end,
                        result,
                        attempts: n,
                    })
                })
                .collect()
        });
        let mut ds = RecordDataset {
            games: vec![],
            skipped: vec![],
        };
        for (p, r) in paths.into_iter().zip(loaded) {
            match r {
                Ok(g) => ds.games.push(g),
                Err(e) => ds.skipped.push((p, e)),
            }
        }
        ds
    }

    #[getter]
    fn num_games(&self) -> usize {
        self.games.len()
    }

    /// 全局の試行数の合計（= 標本数の上限。マスク外の手があればその分少なくなる）
    #[getter]
    fn num_attempts(&self) -> usize {
        self.games.iter().map(|g| g.attempts).sum()
    }

    /// 各局の試行数（学習率スケジュールの総更新数の計算用）
    #[getter]
    fn game_attempts(&self) -> Vec<usize> {
        self.games.iter().map(|g| g.attempts).collect()
    }

    /// 各局の棋譜の署名（着手列＋反則試行列）。同じ署名の局は学習/検証の同じ側へ入れる
    #[getter]
    fn signatures(&self) -> Vec<String> {
        self.games.iter().map(|g| g.signature.clone()).collect()
    }

    /// 読み込めなかった局の (パス, 理由)
    #[getter]
    fn skipped(&self) -> Vec<(String, String)> {
        self.skipped.clone()
    }

    fn path(&self, game: usize) -> Option<String> {
        self.games.get(game).map(|g| g.path.clone())
    }

    /// 指定した局の全試行を (観測, マスク, 教師の行動, 手番の色, 価値の教師, 反則だったか, 局番号)
    /// で返す。価値の教師は手番側から見た終局の結果（勝ち +1 / 負け −1 / 引き分け 0）。
    /// 教師の手がマスクの外にあった試行は落とす（数は `outside_mask` の戻り値で分かる）
    fn encode_games<'py>(
        &self,
        py: Python<'py>,
        games: Vec<usize>,
    ) -> PyResult<(BatchOut<'py>, usize)> {
        if let Some(&g) = games.iter().find(|&&g| g >= self.games.len()) {
            return Err(PyValueError::new_err(format!("局番号 {g} は範囲外")));
        }
        let all = &self.games;
        let parts: Vec<Encoded> = py.detach(|| {
            games
                .par_iter()
                .map(|&g| encode_game(&all[g], g))
                .collect()
        });
        let total: usize = parts.iter().map(|p| p.action.len()).sum();
        let mut e = Encoded::default();
        e.obs.reserve_exact(total * OBS_LEN);
        e.mask.reserve_exact(total * NUM_ACTIONS);
        for p in parts {
            e.obs.extend(p.obs);
            e.mask.extend(p.mask);
            e.action.extend(p.action);
            e.side.extend(p.side);
            e.value.extend(p.value);
            e.foul.extend(p.foul);
            e.game.extend(p.game);
            e.outside_mask += p.outside_mask;
        }
        let n = e.action.len();
        Ok((
            (
                PyArray1::from_vec(py, e.obs).reshape([n, NUM_PLANES, 9, 9])?,
                PyArray1::from_vec(py, e.mask).reshape([n, NUM_ACTIONS])?,
                PyArray1::from_vec(py, e.action),
                PyArray1::from_vec(py, e.side),
                PyArray1::from_vec(py, e.value),
                PyArray1::from_vec(py, e.foul),
                PyArray1::from_vec(py, e.game),
            ),
            e.outside_mask,
        ))
    }
}

/// `VecEnv.observe_alive_f16_csr` の fp16 への丸めを、任意の f32 の列に当てたビット（検査用）
#[pyfunction]
fn f32_to_f16_bits<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>) -> PyResult<Bound<'py, PyArray1<u16>>> {
    let bits: Vec<u16> = x.as_slice()?.iter().map(|&v| f32_to_f16(v)).collect();
    Ok(PyArray1::from_vec(py, bits))
}

#[pymodule]
fn tsuitate_rl(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecEnv>()?;
    m.add_class::<RecordDataset>()?;
    m.add_function(wrap_pyfunction!(f32_to_f16_bits, m)?)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("NUM_PLANES_DEDUCED", NUM_PLANES_DEDUCED)?;
    m.add("NUM_PLANES_V3", NUM_PLANES_V3)?;
    m.add("NUM_PLANES_V4", NUM_PLANES_V4)?;
    m.add("NUM_PLANES_V5", NUM_PLANES_V5)?;
    m.add("NUM_PLANES_V6", NUM_PLANES_V6)?;
    m.add("NUM_PLANES_V7", NUM_PLANES_V7)?;
    m.add("NUM_PLANES_V8", NUM_PLANES_V8)?;
    m.add("NUM_PLANES_V9", NUM_PLANES_V9)?;
    m.add("NUM_PLANES_V10", NUM_PLANES_V10)?;
    m.add("NUM_PLANES_V11", NUM_PLANES_V11)?;
    m.add("NUM_PLANES_V12", NUM_PLANES_V12)?;
    // v3 以降で足したプレーンの組 {名前: (先頭, 枚数)}。tsuitate-nn の model.EXTRA_PLANES との照合用
    let groups = PyDict::new(m.py());
    for (name, start, len) in EXTRA_PLANE_GROUPS {
        groups.set_item(name, (start, len))?;
    }
    m.add("EXTRA_PLANE_GROUPS", groups)?;
    // `drop_fouls` を使うネットが読まない v1 のプレーン [今の手番, 過去の手番]（tsuitate-nn の model.DROPPABLE_PLANES との照合用）
    m.add("DROP_ROLE_PLANES", DROP_ROLE_PLANES.map(|g| g.to_vec()).to_vec())?;
    // 局の信号の名前（`VecEnv.signals()` の最後の軸の並び。tsuitate-nn の rnad/shaping.py が名前で引く）
    m.add("SIGNAL_NAMES", SIGNAL_NAMES.to_vec())?;
    m.add("MOVE_CLASS_NAMES", MOVE_CLASS_NAMES.to_vec())?;
    // 玉の逃げ場のラベル（`VecEnv.king_escape()` の最後の軸の並び）
    m.add("KING_ESCAPE_NAMES", KING_ESCAPE_NAMES.to_vec())?;
    Ok(())
}
