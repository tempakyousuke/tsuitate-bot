//! **定跡のラインを指し切った時点の予想勝率**（2026-12-20）。定跡ファイルの各ラインについて、駒のぶつかり合いが
//! 起きないままラインの最後まで指した直後の、ライン側の最初の自由な手番を、方策ネットの価値ヘッドで読む。
//! 対局はさせない（`bin/line_eval` は対局させて成績を数える。こちらは一瞬で終わる）。
//!
//!     cargo run --release --bin line_value -- --book rl_openings_v3.json [--net rl_distill9_v1] > values.jsonl
//!
//! - ラインは学習の強制と同じく `rl::forced::quiet_prefix` で切る（相手の初期配置に触れる手の手前まで）
//! - 相手は金を 4一↔4二（先手なら 6九↔6八）と往復させるだけ。ラインの駒は相手の2段目に届かないので接触は起きず、
//!   接触が無いかぎりライン側の観測は相手の手の中身によらない（手数だけが入る）。つまり値はラインと先後だけで決まる
//! - 先手で指した場合と後手で指した場合（点対称）の両方を出す。`win` は (価値 + 1) / 2 の先後の平均
//! - **値はネットの見立て**で、ライン自体の良し悪しと、ネットがその形で学習したか（学習に使った定跡か）が混ざる
//!
//! 出力は 1行=1ライン の JSONL（`line` は定跡ファイルの添字）。`scripts/openings/filter_by_value.py` が読む。

use tsuitate_bot::protocol::Color;
use tsuitate_bot::review::{GameMove, GameRecord, decision_at, load_net};
use tsuitate_bot::rl::forced::quiet_prefix;

/// 先手視点の USI を点対称に写す（後手が指す手）
fn mirror(usi: &str) -> String {
    let b = usi.as_bytes();
    let sq = |f: u8, r: u8| [b'1' + (b'9' - f), b'a' + (b'i' - r)];
    let mut out = Vec::with_capacity(5);
    out.extend_from_slice(&sq(b[0], b[1]));
    out.extend_from_slice(&sq(b[2], b[3]));
    out.extend_from_slice(&b[4..]);
    String::from_utf8(out).expect("USI は ASCII")
}

/// ライン側が `side` のとき、ラインを指し切った直後のライン側の手番の価値（ライン側から見た −1〜1）
fn value_after(net: &dyn tsuitate_bot::review::ReviewNet, line: &[String], side: Color) -> Result<f32, String> {
    let shuffle_gote = ["4a4b", "4b4a"];
    let mut moves = vec![];
    let mut opp_n = 0usize;
    let mut opp = |moves: &mut Vec<GameMove>| {
        let s = shuffle_gote[opp_n % 2];
        opp_n += 1;
        match side {
            Color::Sente => moves.push(GameMove { usi: s.to_string(), by_color: Color::Gote }),
            Color::Gote => moves.push(GameMove { usi: mirror(s), by_color: Color::Sente }),
        }
    };
    if side == Color::Gote {
        opp(&mut moves);
    }
    for usi in line {
        let usi = if side == Color::Sente { usi.clone() } else { mirror(usi) };
        moves.push(GameMove { usi, by_color: side });
        opp(&mut moves);
    }
    let game = GameRecord { moves, foul_attempts: vec![] };
    let dp = decision_at(&game, game.moves.len())?.ok_or("終局している")?;
    if dp.side != side {
        return Err("手番が合わない".into());
    }
    Ok(net.eval(&dp.view(), dp.log(), &dp.tried).1)
}

fn main() {
    let mut book = "rl_openings_v2.json".to_string();
    let mut net_name = "rl_distill9_v1".to_string();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().unwrap_or_else(|| panic!("{k} に値が無い"));
        match k.as_str() {
            "--book" => book = v,
            "--net" => net_name = v,
            _ => panic!("知らない引数: {k}"),
        }
    }
    let net = load_net(&net_name).unwrap_or_else(|e| panic!("{e}"));
    let json = std::fs::read_to_string(&book).unwrap_or_else(|e| panic!("{book}: {e}"));
    let doc: serde_json::Value = serde_json::from_str(&json).unwrap_or_else(|e| panic!("{book}: {e}"));
    for (i, l) in doc["lines"].as_array().expect("lines").iter().enumerate() {
        let moves: Vec<String> = l["moves"].as_array().expect("moves").iter().map(|m| m.as_str().expect("USI").to_string()).collect();
        let quiet = quiet_prefix(&moves).unwrap_or_else(|e| panic!("ライン {i}: {e}"));
        let vs = value_after(net.as_ref(), &quiet, Color::Sente).unwrap_or_else(|e| panic!("ライン {i} 先手: {e}"));
        let vg = value_after(net.as_ref(), &quiet, Color::Gote).unwrap_or_else(|e| panic!("ライン {i} 後手: {e}"));
        let win = (f64::from(vs) + f64::from(vg)) / 4.0 + 0.5;
        println!(
            "{}",
            serde_json::json!({
                "line": i, "name": l["name"], "category": l["category"], "len": quiet.len(), "net": net.name(),
                "v_sente": vs, "v_gote": vg, "win": win,
            })
        );
    }
}
