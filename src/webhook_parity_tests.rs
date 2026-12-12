//! webhook 版と Socket.IO 版（`client.rs`）が、同じ局面で同じ入力から同じ手を指すかの検査。
//!
//! 審判（`Referee`。arena・RL 環境・Socket.IO 版のサーバーと同じ観測を作る）で1局を進め、bot の席の手番ごとに
//! - **webhook 版**: 審判の真実から dispatcher と同じ形のリクエスト（相手の手は伏せ字の CSA、反則の成り手は
//!   成駒コードに `wasPromotion: false`、2回目からは差分）を作って `choose_move` に通す
//! - **Socket.IO 版**: 同じ戦略をもう1つ作り、審判の視界・観測ログ・反則済みの手を `client.rs` と同じ形で
//!   `Strategy::choose` に渡す
//!
//! の2つを並べ、①視界 ②観測ログ ③反則済みの手 ④方策ネットの入力（エンコーダ v8）⑤行動マスク ⑥選んだ手
//! が一致することを確かめる。
//!
//! webhook 版にだけある `choose_avoiding_deduced_illegal`（直前に取られたマスへの打ちと、そこを飛び越える手を
//! サーバーへ送る前に選び直す）が働いた手番は、**設計上手が違ってよい**。その手番は Socket.IO 版の手が
//! 演繹で反則と決まる手であることだけを確かめ、審判は webhook 版の手で進める（本番のサーバーが受け取るのは
//! そちら）。戦略は手番ごとの状態を持たない greedy の方策ネットなので、以後の手番の比較はそのまま続けられる。

use std::collections::{BTreeMap, HashMap, HashSet};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::board::{make_usi_drop, make_usi_move};
use crate::protocol::{Color, PlayerView};
use crate::referee::{Referee, StepResult};
use crate::rl::action::legal_mask;
use crate::rl::encode::{NUM_PLANES_V10, encode_planes};
use crate::shogi::{Outcome, Position, ShogiMove, parse_usi, promote_role, unpromote_role};
use crate::webhook_csa::{CsaMoveKind, parse_csa_move, role_to_csa2, to_csa_square, usi_move_to_csa};
use crate::webhook_protocol::{
    FoulsField, GameInfo, INFO_CHECK, INFO_CHECKMATE, INFO_FOUL, INFO_FOUL_UNDER_CHECK, INFO_NONE,
    PositionEntry, RequiredPlayers,
};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/rl/tiny_policy.bin");

/// 相手の席が反則を試みる上限（10回で反則負けなので、bot の席の手番が尽きないよう抑える）
const OPP_FOUL_LIMIT: u32 = 6;

/// 対局を通した集計。検査が反則・王手・駒取り・成りを実際に通ったかを見る
#[derive(Default, Debug)]
struct Coverage {
    turns: u32,
    my_fouls: u32,
    opp_fouls: u32,
    my_turns_in_check: u32,
    captures: u32,
    my_promotions: u32,
    /// webhook 版の選び直しが働いて手が違った手番
    deduced_divergences: u32,
}

/// dispatcher 役。審判の真実から bot の席に見える `positions` を積み、手番ごとにリクエストを作る
struct Dispatcher {
    me: Color,
    game_id: String,
    /// ply → エントリ（0 は初期局面）
    history: BTreeMap<u32, PositionEntry>,
    /// 前回のリクエストの ply（初回はまだ送っていない）
    sent_ply: Option<u32>,
    requests: u32,
}

impl Dispatcher {
    fn new(me: Color, game_id: String) -> Self {
        let mut history = BTreeMap::new();
        history.insert(
            0,
            PositionEntry {
                sfen: "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1".into(),
                fouls: Some(FoulsField { b: 9, w: 9 }),
                last_move: None,
                last_info: None,
                last_capture: None,
                was_promotion: None,
            },
        );
        Dispatcher { me, game_id, history, sent_ply: None, requests: 0 }
    }

    /// 審判に1手を裁定させ、その結果を bot の席から見たエントリとして積む
    fn step(&mut self, referee: &mut Referee, usi: &str) -> StepResult {
        let before: Position = referee.position().clone();
        let mover = before.turn();
        let mv = parse_usi(usi).expect("USI として読める手だけを指す");
        let result = referee.step(usi, 0);
        let accepted = match result {
            StepResult::Accepted => true,
            StepResult::Foul => false,
            StepResult::Ended { move_accepted, .. } => move_accepted,
        };
        let captured = match (accepted, mv) {
            (true, ShogiMove::Board { to, .. }) => before.piece_at(to).map(|p| p.role),
            _ => None,
        };
        let info = if accepted {
            let after = referee.position();
            if matches!(after.outcome(), Some(Outcome::Checkmate { .. })) {
                INFO_CHECKMATE
            } else if after.in_check(after.turn()) {
                INFO_CHECK
            } else {
                INFO_NONE
            }
        } else if before.in_check(mover) {
            INFO_FOUL_UNDER_CHECK
        } else {
            INFO_FOUL
        };
        let sign = if mover == Color::Sente { '+' } else { '-' };
        let last_move = if mover == self.me {
            // 自分の手は全開示。盤上の手の駒種は動かした後の駒種（反則の成り手も成駒コードで届く）
            match mv {
                ShogiMove::Board { from, to, promote } => {
                    let pre = before.piece_at(from).expect("自駒を動かす手だけを指す").role;
                    let after = if promote { promote_role(pre).unwrap_or(pre) } else { pre };
                    format!("{sign}{}{}{}", to_csa_square(from), to_csa_square(to), role_to_csa2(after))
                }
                ShogiMove::Drop { role, to } => format!("{sign}00{}{}", to_csa_square(to), role_to_csa2(role)),
            }
        } else {
            // 相手の手は伏せ字。駒を取ったときだけ移動先が開示される
            match (captured, mv) {
                (Some(_), ShogiMove::Board { to, .. }) => format!("{sign}00{}ZZ", to_csa_square(to)),
                _ => format!("{sign}0000ZZ"),
            }
        };
        // 実戦の dispatcher は反則エントリの wasPromotion を明示的に false で返す
        let was_promotion = accepted && matches!(mv, ShogiMove::Board { promote: true, .. });
        let ply = self.history.len() as u32;
        self.history.insert(
            ply,
            PositionEntry {
                sfen: "masked".into(),
                fouls: Some(FoulsField {
                    b: 9u32.saturating_sub(referee.fouls(Color::Sente)),
                    w: 9u32.saturating_sub(referee.fouls(Color::Gote)),
                }),
                last_move: Some(last_move),
                last_info: Some(info),
                last_capture: captured.map(|r| role_to_csa2(unpromote_role(r)).to_string()),
                was_promotion: Some(was_promotion),
            },
        );
        result
    }

    /// bot の席の手番のリクエスト。初回は全履歴と `game`、2回目からは前回の ply からの差分
    fn request(&mut self) -> BotTurnRequest {
        let ply = (self.history.len() - 1) as u32;
        let from = self.sent_ply.map_or(0, |p| p + 1);
        let positions: HashMap<String, PositionEntry> = self
            .history
            .range(from..=ply)
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        self.requests += 1;
        let req = BotTurnRequest {
            kind: "your_turn".into(),
            bot_id: None,
            bot_params: None,
            request_id: format!("{}-r{}", self.game_id, self.requests),
            game_id: self.game_id.clone(),
            color: if self.me == Color::Sente { "b" } else { "w" }.into(),
            number: 0,
            ply,
            base_ply: self.sent_ply,
            deadline_ms: 0,
            positions,
            game: self.sent_ply.is_none().then(|| GameInfo {
                kind: SUPPORTED_GAME_TYPE.into(),
                required_players: RequiredPlayers { b: 1, w: 1 },
                param: None,
            }),
        };
        self.sent_ply = Some(ply);
        req
    }
}

/// webhook 版の応答（CSA）を、審判へ渡す USI へ戻す
fn csa_to_usi(csa: &str, pos: &Position) -> String {
    let parsed = parse_csa_move(csa).expect("webhook 版の応答は CSA として読める");
    match parsed.kind {
        CsaMoveKind::Board { from, to, role_after } => {
            let pre = pos.piece_at(from).expect("webhook 版は自駒を動かす").role;
            make_usi_move(from, to, pre != role_after)
        }
        CsaMoveKind::Drop { role, to } => make_usi_drop(role, to).expect("打てる駒種"),
        CsaMoveKind::Masked { .. } => panic!("webhook 版の応答が伏せ字: {csa}"),
    }
}

/// 視界の比較。時計と対局IDはどちらの版も戦略が読まない（webhook 版はプレースホルダで埋める）ので除く。
/// 駒の並び順は作り方で変わるので整列して比べる
fn view_key(v: &PlayerView) -> String {
    let mut pieces: Vec<String> = v.your_pieces.iter().map(|p| format!("{}{:?}", p.square, p.role)).collect();
    pieces.sort();
    let mut hand: Vec<(String, u32)> =
        v.your_hand.iter().filter(|(_, n)| **n > 0).map(|(r, n)| (format!("{r:?}"), *n)).collect();
    hand.sort();
    format!(
        "color={:?} turn={:?} move={} fouls={}/{} check={}/{} status={:?} pieces={pieces:?} hand={hand:?}",
        v.your_color,
        v.turn,
        v.move_number,
        v.fouls.you,
        v.fouls.opponent,
        v.you_in_check,
        v.opponent_in_check,
        v.status,
    )
}

/// 相手の席の手。反則（自駒だけ見れば指せるが真の盤では非合法な手）を時々試み、駒取りを優先しがちにして、
/// 検査が反則・王手・駒取りの局面を通るようにする
fn opponent_move(referee: &Referee, rng: &mut StdRng) -> String {
    let side = referee.to_move();
    if referee.fouls(side) < OPP_FOUL_LIMIT && rng.random_bool(0.25) {
        let view = referee.view(side, [0, 0], 0);
        let illegal: Vec<String> = strategy::candidate_moves(&view, referee.foul_tried(side))
            .into_iter()
            .map(|(usi, _)| usi)
            .filter(|usi| !referee.is_legal(usi))
            .collect();
        if !illegal.is_empty() {
            return illegal[rng.random_range(0..illegal.len())].clone();
        }
    }
    let pos = referee.position();
    let legal = pos.legal_moves();
    let captures: Vec<&ShogiMove> = legal
        .iter()
        .filter(|mv| matches!(mv, ShogiMove::Board { to, .. } if pos.piece_at(*to).is_some()))
        .collect();
    if !captures.is_empty() && rng.random_bool(0.6) {
        return captures[rng.random_range(0..captures.len())].to_usi();
    }
    legal[rng.random_range(0..legal.len())].to_usi()
}

/// 1局を進めて、bot の席の手番ごとに webhook 版と Socket.IO 版を突き合わせる。
/// `auto_plies` > 0 はついたてランダム（サーバーが両者の序盤をその手数ぶん自動で指す）
fn play_parity_game(strategy_name: &str, me: Color, seed: u64, auto_plies: u32, cov: &mut Coverage) {
    let game_id = format!("parity-{seed}-{me:?}-{auto_plies}");
    let store = SessionStore::new(strategy_name.to_string());
    let mut socket = strategy::make(strategy_name).expect("戦略を作れる");
    let mut referee = Referee::new();
    let mut dispatcher = Dispatcher::new(me, game_id.clone());
    let mut rng = StdRng::seed_from_u64(seed);

    for _ in 0..auto_plies {
        let legal = referee.position().legal_moves();
        let usi = legal[rng.random_range(0..legal.len())].to_usi();
        assert_eq!(dispatcher.step(&mut referee, &usi), StepResult::Accepted);
    }

    while referee.ended().is_none() {
        let side = referee.to_move();
        if side != me {
            let usi = opponent_move(&referee, &mut rng);
            if dispatcher.step(&mut referee, &usi) == StepResult::Foul {
                cov.opp_fouls += 1;
            }
            continue;
        }
        cov.turns += 1;
        let req = dispatcher.request();
        let reply = choose_move(&store, &req);

        // webhook 版が手を選ぶときに見ていたもの（choose_move はセッションを手番の頭から動かさない）
        let (w_view, w_log, w_foul) = {
            let games = store.games.lock().unwrap();
            let session = games[&SessionStore::session_key(&game_id, me)].1.lock().unwrap();
            let view = build_player_view(&session, &req).unwrap();
            let foul = collect_foul_tried(&session.log, session.next_move_number);
            let mut log = ObservationLog::default();
            for e in session.log.events() {
                log.record(e.clone());
            }
            (view, log, foul)
        };
        let s_view = referee.view(me, [0, 0], 0);
        let s_log = referee.log(me);
        let s_foul = referee.foul_tried(me);
        let at = format!("{game_id} 手数 {} ply {}", s_view.move_number, req.ply);

        assert_eq!(view_key(&w_view), view_key(&s_view), "{at}: 視界が違う");
        assert_eq!(
            serde_json::to_string(w_log.events()).unwrap(),
            serde_json::to_string(s_log.events()).unwrap(),
            "{at}: 観測ログが違う"
        );
        assert_eq!(&w_foul, s_foul, "{at}: 反則済みの手が違う");
        assert!(
            encode_planes(NUM_PLANES_V10, &w_view, &w_log, &w_foul)
                == encode_planes(NUM_PLANES_V10, &s_view, s_log, s_foul),
            "{at}: 方策ネットの入力（v10）が違う"
        );
        assert_eq!(
            legal_mask(&w_view, &w_log, &w_foul),
            legal_mask(&s_view, s_log, s_foul),
            "{at}: 行動マスクが違う"
        );
        if s_view.you_in_check {
            cov.my_turns_in_check += 1;
        }

        let s_choice = socket.choose(&s_view, s_log, s_foul);
        let usi = match (reply, s_choice) {
            (Err(SessionError::NoLegalMove), None) => break, // どちらも指す手が無い（投了）
            (Ok(TurnReply::Move(csa)), Some(s_usi)) => {
                let pos = referee.position();
                let s_csa = usi_move_to_csa(me, &s_usi, |c| pos.piece_at(c).filter(|p| p.color == me).map(|p| p.role))
                    .expect("Socket.IO 版の手を CSA にできる");
                if csa != s_csa {
                    let mut deduced = HashSet::new();
                    exclude_moves_on_known_opponent(&w_log, &w_view, &mut deduced);
                    assert!(
                        deduced.contains(&s_usi),
                        "{at}: 選んだ手が違う（webhook {csa} / Socket.IO {s_csa}）。webhook 版の選び直しでは説明できない"
                    );
                    cov.deduced_divergences += 1;
                }
                csa_to_usi(&csa, pos)
            }
            (reply, s_choice) => panic!("{at}: 片方だけ手が無い（webhook {reply:?} / Socket.IO {s_choice:?}）"),
        };
        if matches!(parse_usi(&usi), Some(ShogiMove::Board { promote: true, .. })) && referee.is_legal(&usi) {
            cov.my_promotions += 1;
        }
        if dispatcher.step(&mut referee, &usi) == StepResult::Foul {
            cov.my_fouls += 1;
        }
    }
    cov.captures += referee
        .log(me)
        .events()
        .iter()
        .filter(|e| {
            matches!(
                e,
                Observation::MyMove { captured: Some(_), .. }
                    | Observation::OpponentMoved { captured_my_piece_at: Some(_), .. }
            )
        })
        .count() as u32;
}

fn run_parity(strategy_name: &str, seeds: std::ops::Range<u64>, auto_plies: u32) -> Coverage {
    let mut cov = Coverage::default();
    for seed in seeds {
        for me in [Color::Sente, Color::Gote] {
            play_parity_game(strategy_name, me, seed, auto_plies, &mut cov);
        }
    }
    eprintln!("{strategy_name} (auto_plies={auto_plies}): {cov:?}");
    cov
}

fn assert_covered(cov: &Coverage) {
    assert!(cov.turns > 0 && cov.my_fouls > 0 && cov.opp_fouls > 0, "{cov:?}");
    assert!(cov.my_turns_in_check > 0 && cov.captures > 0, "{cov:?}");
}

/// 小さい方策ネット（フィクスチャ）の greedy で、ふつうの対局。反則・王手・駒取りを含む局を先後とも
#[test]
fn webhook版とsocket版は同じ局面で同じ手を指す() {
    let cov = run_parity(&format!("{}{FIXTURE}", crate::rl::policy::PREFIX_GREEDY), 0..2, 0);
    assert_covered(&cov);
}

/// ついたてランダム（サーバーが序盤を自動で指し、初回リクエストが途中の手数から始まる）でも同じ
#[test]
fn ついたてランダムでもwebhook版とsocket版は同じ手を指す() {
    let name = format!("{}{FIXTURE}", crate::rl::policy::PREFIX_GREEDY);
    let mut cov = Coverage::default();
    for (seed, auto) in [(10, 3), (12, 8)] {
        for me in [Color::Sente, Color::Gote] {
            play_parity_game(&name, me, seed, auto, &mut cov);
        }
    }
    eprintln!("ついたてランダム: {cov:?}");
    assert!(cov.turns > 0, "{cov:?}");
}

/// 本番の方策ネット（rl_distill8_v1 の重み、エンコーダ v8・192ch）の greedy で同じ検査（手動実行用。重い）:
/// `cargo test --release --lib webhook_parity -- --ignored --nocapture`
#[test]
#[ignore]
fn webhook版とsocket版は本番の重みでも同じ手を指す() {
    let name = format!(
        "{}{}/models/rl_distill8_v1.bin",
        crate::rl::policy::PREFIX_GREEDY,
        env!("CARGO_MANIFEST_DIR")
    );
    let cov = run_parity(&name, 0..4, 0);
    assert_covered(&cov);
    run_parity(&name, 20..22, 6);
}
