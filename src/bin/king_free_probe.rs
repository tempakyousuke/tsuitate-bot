//! bot が「確実な利き（隣接・桂）で過去に調べたマス」をどれだけ調べ直しているか（2026-12-12。エンコーダ v10 の `king_free` の根拠の計測。設計 doc の v10 の表はこれで出した）。
//! 受理された各手について、その手で新しく確実な利きが生じたマス（自駒のいないマス）を、
//! 玉候補の外 / 候補の中で最後に調べてからの相手の手数 / 一度も調べていない、に分け、
//! そこに真の相手玉がいた（＝その利きで王手になった）割合を出す。
//! 第4引数 free を付けると「調べた」を「手番の頭で玉候補の外だった（玉がいないと確かめた）」に替える。
//! 引数: <局数> <スレッド数> <seed> [free]
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use tsuitate_bot::board::{Coord, parse_usi_square};
use tsuitate_bot::deduce::immobile_opponent_pawns;
use tsuitate_bot::deduce_king::KingCandidatesTight;
use tsuitate_bot::frozen::rl_distill8_v2::RlDistill8V2;
use tsuitate_bot::model::GameModel;
use tsuitate_bot::observation::{Observation, ObservationLog};
use tsuitate_bot::protocol::Color;
use tsuitate_bot::referee::Referee;
use tsuitate_bot::shogi::{Piece, Position};
use tsuitate_bot::strategy::Strategy;

const NB: usize = 8;
const NAMES: [&str; NB] = ["候補の外", "1〜2手前に調べた", "3〜5", "6〜9", "10〜19", "20〜", "一度も調べていない(候補)", "(未使用)"];
fn bucket(age: Option<u32>) -> usize {
    match age {
        None => 6,
        Some(0..=2) => 1,
        Some(3..=5) => 2,
        Some(6..=9) => 3,
        Some(10..=19) => 4,
        Some(_) => 5,
    }
}

fn sure_squares(model: &GameModel) -> HashSet<Coord> {
    let me = model.my_color();
    let mut b = Position::empty(me);
    for p in model.my_pieces() {
        if let Some(sq) = parse_usi_square(&p.square) {
            b.set(sq, Some(Piece { color: me, role: p.role }));
        }
    }
    let mut out = HashSet::new();
    for (from, pc) in b.pieces() {
        if pc.color != me {
            continue;
        }
        for df in -1..=1i8 {
            for dr in -2..=2i8 {
                let to = Coord { file: from.file + df, rank: from.rank + dr };
                if (df, dr) == (0, 0) || !(1..=9).contains(&to.file) || !(1..=9).contains(&to.rank) {
                    continue;
                }
                let ok = (dr.abs() <= 1) || df.abs() == 1;
                if ok && b.piece_at(to).is_none() && b.attacks(from, to) {
                    out.insert(to);
                }
            }
        }
    }
    out
}

#[derive(Default, Clone, Copy)]
struct Cell {
    squares: u64,
    hits: u64,
}
#[derive(Default)]
struct Stats {
    // [王手をかけたことがない, ある]
    cells: [[Cell; NB]; 2],
    moves: [u64; 2],
    probe_moves: [u64; 2],      // 候補の中に新しい確実な利きを作った手
    reprobe_only: [u64; 2],     // 候補の中の新しい利きが全部「過去20手以内に調べた」マス
    reprobe_any: [u64; 2],      // 1つでも過去20手以内に調べたマスを含む
    k_searched_share: [f64; 2], // 決定点ごとの、候補のうち20手以内に調べたマスの割合の和
}

struct Before {
    model: GameModel,
    sure: HashSet<Coord>,
    last: HashMap<Coord, u32>,
    opp_moves: u32,
    gave_check: bool,
    cands: BTreeSet<Coord>,
}

fn before(me: Color, log: &ObservationLog) -> Before {
    let mut model = GameModel::new(me);
    let mut last = HashMap::new();
    let mut opp_moves = 0;
    let mut gave_check = false;
    let ev = log.events();
    for (i, e) in ev.iter().enumerate() {
        model.apply(e);
        match e {
            Observation::MyMove { .. } => {
                let checked = matches!(ev.get(i + 1), Some(Observation::Check { in_check }) if *in_check != me);
                if checked {
                    gave_check = true;
                } else if i + 1 < ev.len() {
                    for s in sure_squares(&model) {
                        last.insert(s, opp_moves);
                    }
                }
            }
            Observation::OpponentMoved { .. } => {
                opp_moves += 1;
                for s in sure_squares(&model) {
                    last.insert(s, opp_moves);
                }
            }
            _ => {}
        }
    }
    let mut kc = KingCandidatesTight::latest(me);
    kc.advance(log);
    let cands = kc.candidates(log, &immobile_opponent_pawns(me, log));
    let sure = sure_squares(&model);
    Before { model, sure, last, opp_moves, gave_check, cands }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let games: u64 = a[1].parse().unwrap();
    let threads: u64 = a[2].parse().unwrap();
    let seed: u64 = a[3].parse().unwrap();
    let free_mode = a.get(4).is_some_and(|x| x == "free");
    let total = Arc::new(Mutex::new(Stats::default()));
    let mut hs = vec![];
    for t in 0..threads {
        let total = total.clone();
        hs.push(std::thread::spawn(move || {
            let mut st = Stats::default();
            let mut g = t;
            while g < games {
                let mut r = Referee::new();
                let mut s: [Box<dyn Strategy + Send>; 2] = [
                    Box::new(RlDistill8V2::with_seed(seed ^ (g * 2 + 1).wrapping_mul(0x9e3779b97f4a7c15))),
                    Box::new(RlDistill8V2::with_seed(seed ^ (g * 2 + 2).wrapping_mul(0x9e3779b97f4a7c15))),
                ];
                let mut cache: Option<(Color, u32, Before)> = None;
                let mut free: [HashMap<Coord, u32>; 2] = Default::default();
                while r.ended().is_none() {
                    let side = r.to_move();
                    let i = (side != Color::Sente) as usize;
                    let v = r.view(side, [0, 0], 0);
                    let mn = v.move_number;
                    if cache.as_ref().is_none_or(|c| c.0 != side || c.1 != mn) {
                        let mut b = before(side, r.log(side));
                        if free_mode {
                            let f = &mut free[i];
                            for file in 1..=9 {
                                for rank in 1..=9 {
                                    let c = Coord { file, rank };
                                    if !b.cands.contains(&c) {
                                        f.insert(c, b.opp_moves);
                                    }
                                }
                            }
                            b.last = f.clone();
                        }
                        cache = Some((side, mn, b));
                    }
                    let Some(mv) = s[i].choose(&v, r.log(side), r.foul_tried(side)) else { break };
                    let n_before = r.log(side).events().len();
                    let king = r.position().king_square(side.other());
                    r.step(&mv, 0);
                    let ev = r.log(side).events();
                    let accepted = ev[n_before..].iter().find(|e| matches!(e, Observation::MyMove { .. }));
                    let (Some(e), Some(king)) = (accepted, king) else { continue };
                    let b = &cache.as_ref().unwrap().2;
                    let gi = b.gave_check as usize;
                    let mut model = b.model.clone();
                    model.apply(e);
                    let new: Vec<Coord> = sure_squares(&model).difference(&b.sure).copied().collect();
                    st.moves[gi] += 1;
                    let k = b.cands.len().max(1) as f64;
                    let searched = b.cands.iter().filter(|c| b.last.get(c).is_some_and(|&t| b.opp_moves - t <= 20)).count();
                    st.k_searched_share[gi] += searched as f64 / k;
                    let mut in_k = 0;
                    let mut re = 0;
                    for c in new {
                        let bk = if !b.cands.contains(&c) {
                            0
                        } else {
                            in_k += 1;
                            let age = b.last.get(&c).map(|&t| b.opp_moves - t);
                            if age.is_some_and(|a| a <= 20) {
                                re += 1;
                            }
                            bucket(age)
                        };
                        st.cells[gi][bk].squares += 1;
                        st.cells[gi][bk].hits += (c == king) as u64;
                    }
                    if in_k > 0 {
                        st.probe_moves[gi] += 1;
                        st.reprobe_any[gi] += (re > 0) as u64;
                        st.reprobe_only[gi] += (re == in_k) as u64;
                    }
                }
                g += threads;
            }
            let mut tt = total.lock().unwrap();
            for gi in 0..2 {
                for b in 0..NB {
                    tt.cells[gi][b].squares += st.cells[gi][b].squares;
                    tt.cells[gi][b].hits += st.cells[gi][b].hits;
                }
                tt.moves[gi] += st.moves[gi];
                tt.probe_moves[gi] += st.probe_moves[gi];
                tt.reprobe_any[gi] += st.reprobe_any[gi];
                tt.reprobe_only[gi] += st.reprobe_only[gi];
                tt.k_searched_share[gi] += st.k_searched_share[gi];
            }
            eprintln!("thread {t} done");
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    let st = total.lock().unwrap();
    for (gi, label) in ["王手をかけたことがない", "王手をかけたことがある"].iter().enumerate() {
        let m = st.moves[gi] as f64;
        let p = st.probe_moves[gi] as f64;
        println!("\n## {label}: 受理された手 {}", st.moves[gi]);
        println!("- 候補の中に新しい確実な利きを作った手: {} ({:.1}%)", st.probe_moves[gi], 100.0 * p / m);
        println!("  - うち20手以内に調べたマスを1つでも含む: {:.1}%  / 全部が調べ直し: {:.1}%",
            100.0 * st.reprobe_any[gi] as f64 / p, 100.0 * st.reprobe_only[gi] as f64 / p);
        println!("- 候補のうち20手以内に調べたマスの割合（決定点の平均）: {:.1}%", 100.0 * st.k_searched_share[gi] / m);
        let insum: u64 = (1..=6).map(|b| st.cells[gi][b].squares).sum();
        println!("| 新しく確実な利きを作ったマス | マス数 | 候補の中での割合 | 真の玉がいた（王手になった）割合 |");
        println!("|---|---:|---:|---:|");
        for b in [0, 1, 2, 3, 4, 5, 6] {
            let c = st.cells[gi][b];
            let share = if b == 0 { "-".to_string() } else { format!("{:.1}%", 100.0 * c.squares as f64 / insum as f64) };
            println!("| {} | {} | {} | {:.2}% |", NAMES[b], c.squares, share, 100.0 * c.hits as f64 / c.squares.max(1) as f64);
        }
    }
}
