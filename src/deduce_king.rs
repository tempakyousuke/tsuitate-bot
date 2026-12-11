//! 相手玉の位置候補を、相手の1手ごとの「玉が動けたか」の手掛かりで締めた版（2026-11-21）。
//!
//! 元の版は `deduce::opp_king_candidates`。あちらは凍結版（estimator_v8 以降と、確定事実のプレーンを使う方策ネット）が
//! 共有していて、`frozen::SHARED_MODEL_PINS` がファイルごと sha256 で pin している。挙動を変えられないので、締めた版は
//! このファイルに分けてある。下請けの関数（自駒だけの盤・確実な利き・新たに利きが生じ得たマス）は deduce.rs からの写し

use std::collections::HashMap;

use crate::board::{Coord, on_board};
use crate::deduce::immobile_opponent_pawns;
use crate::observation::{Observation, ObservationLog};
use crate::protocol::{Color, Role};
use crate::shogi::{Position, ShogiMove};

/// `opp_king_candidates` を、相手の1手ごとの「玉が動けたか」の手掛かりで締めた版（2026-11-21 ユーザーとの議論）。
/// 元の版は相手が1手指すたびに候補を1マスずつ広げる。こちらは観測から分かる次の3つを使う。どれも健全
/// （真の玉を落とさない）で、落とすのは「その手で玉が動けなかった」場合だけ:
///
/// 1. **相手が駒を取った手**: 動いた駒は取ったマス X にいる。玉が動いたなら玉は X にいるので、候補は
///    「動かなかった」か「X（隣の候補があるとき）」だけ
/// 2. **相手がこちらへ王手をかけた手**: 玉は自分では王手をかけられない。玉が動いて王手になるのは開き王手
///    だけなので、玉が自玉と同じ筋・段・斜めにいて、間に自駒が無く、玉の後ろに飛び駒が入る余地があり、
///    その線から外れる移動先に限って広げる
/// 3. **居ると分かっていた相手の駒が動いていた**: 駒を取った相手の駒（取ったマスにいる）と、王手を受けて
///    いない手番の歩以外の打ちの反則（打ち先に相手の駒がいる）で相手の駒の居場所が分かる。あとで自分の
///    手がそのマスに駒を取らずに着地した・通り抜けた・打てたなら、その駒は間のどれか1手で動いている。
///    その駒が玉でなければ、その1手で玉は動いていない。玉だった場合（そのマスが玉の候補だったとき）は
///    玉がそのマスにいたことになる。両方の場合の候補の和で絞る
///
/// 元の版（`crate::deduce::KingCandidates`）は凍結版のエンコーダ（確定事実の `D_KING`）が共有しているので変えない
///
/// **前提: `log` は着手とその王手宣言の組の途中で切れていないこと。** 末尾の自分の手の後に `Check` が無ければ
/// 「王手をかけなかった」と読み、確実な利きのあるマスを落とす。審判（`referee` / GUI の `play.rs` /
/// `scenario_core::replay`）は着手と王手宣言を続けて記録するので、記録の後に呼ぶ限り満たされる。本番の
/// `client.rs` は受理と王手宣言が別メッセージで届くので、その間に呼ぶと王手をかけた手で真の玉を落としうる
/// （元の版も同じ）。手番の頭（相手の手が届いた後）に呼ぶこと
pub fn opp_king_candidates_tight(my_color: Color, log: &ObservationLog) -> std::collections::BTreeSet<Coord> {
    let mut king = KingCandidatesTight::new(my_color);
    king.advance(log);
    king.candidates(log, &immobile_opponent_pawns(my_color, log))
}

/// 居場所が分かった相手の駒（`KingCandidatesTight` の規則 3）
#[derive(Clone)]
struct KnownPiece {
    sq: Coord,
    /// この駒が玉でなく、分かった後の相手の手のどれか1手でもう動いた、としたときの玉の候補
    moved: std::collections::BTreeSet<Coord>,
    /// この駒が玉だった、としたときの玉の候補
    king: std::collections::BTreeSet<Coord>,
    /// 分かってから相手がまだ1手も指していない（いまも確かにそのマスにいる。規則 5）
    sure: bool,
}

/// `opp_king_candidates_tight` の途中状態（使い方は `crate::deduce::KingCandidates` と同じ）
#[derive(Clone)]
pub struct KingCandidatesTight {
    my_color: Color,
    model: crate::model::GameModel,
    cands: std::collections::BTreeSet<Coord>,
    checking_board: Option<Position>,
    known: Vec<KnownPiece>,
    /// 自分が王手を受けている（打ちの反則の原因を決めるのに使う）
    in_check: bool,
    done: usize,
    gave_up: bool,
    rules: u16,
    /// 直前の自分の受理手の直後に空と分かっていたマス（通り抜けたマスと元のマス）。規則 7 が使う。
    /// 相手の次の1手を処理するまで持つ
    empty: Vec<Coord>,
    /// 直前の自分の受理手（着地点, 元のマス, 駒を取ったか）。規則 4・5 が使う
    last_my_move: Option<(Coord, Option<Coord>, bool)>,
    /// 直前の相手の1手を計算し直すための材料（規則 4。自分の手番の間だけ持つ）
    last_opp: Option<LastOpp>,
    /// テスト専用（健全な規則の上限の計測）: 相手の各手で玉が動いたかの真実。あれば、相手の手ごとに
    /// 「動かなかった」「動いた」の片方だけで候補を進める
    #[cfg(test)]
    oracle: Option<std::rc::Rc<Vec<bool>>>,
    /// 処理した相手の手の数（`oracle` の添字）
    #[cfg(test)]
    opp_seen: usize,
}

/// 直前の相手の1手の、候補の進め方の材料（`KingCandidatesTight` の規則 4）
#[derive(Clone)]
struct LastOpp {
    /// 相手の手の前の候補
    prev: std::collections::BTreeSet<Coord>,
    /// 相手の手の後の、自駒だけの盤
    board: Position,
    /// 直前の自分の手が王手だったときの、その手の後の自駒だけの盤
    checking_board: Option<Position>,
    captured_sq: Option<Coord>,
    /// 直前の自分の受理手（`KingCandidatesTight::last_my_move`）
    my_move: Option<(Coord, Option<Coord>, bool)>,
    /// 直前の自分の受理手の直後に空と分かっていたマス（`KingCandidatesTight::empty`）
    empty: Vec<Coord>,
}

/// 規則 3 で同時に追う相手の駒の数（古いものから捨てる）
const MAX_KNOWN: usize = 8;

impl KingCandidatesTight {
    pub const RULE_CAPTURE: u8 = 1;
    pub const RULE_CHECK: u8 = 2;
    pub const RULE_MOVED: u8 = 4;
    /// 規則 4（2026-11-30）: 今の手番の反則で相手の駒がいると確定したマスから、直前の相手の1手を計算し直す
    pub const RULE_FOUL_OCC: u8 = 8;
    /// 規則 5（2026-12-10）: 居ると分かっている相手の駒（規則 3）を、自分がかけた王手の読みに使う。
    /// ①その駒はいまも確かにそこにいるなら、王手の利きを遮る ②その駒が王手への応手で動いたなら、その手は
    /// その駒のマスから王手を解消する手（王手駒を取るか合駒）だったはず
    pub const RULE_KNOWN_CHECK: u8 = 16;
    /// 規則 6（2026-12-11）: 自分の飛び駒の手が受理されたら、通り抜けたマスは空いている（玉もいない）。
    /// 元の版は着地点と自駒のマスしか落とさないので、飛車・角・香が素通りした筋に玉の候補が残っていた
    pub const RULE_PASSED: u8 = 32;
    /// 規則 7（2026-12-11）: 相手の1手は1枚しか動かさないので、玉が動いたのなら玉のほかは動いていない。
    /// 自分の手の直後に空と分かっていたマス（通り抜けたマスと元のマス）と、玉が離れたマスと、玉が王手を受けていた
    /// 線（王手駒が1枚に決まるとき）は、その場合も空のまま。そこを通る自分の飛び駒の利きは確かに届くので、
    /// 玉はそのマスへ動けない。自分の手に王手宣言が無かったときも、空と分かったマスを通る利きの先に玉はいない。
    /// **ここから先の bit は u8 に入らない**（規則 1〜6 の定数は凍結版の固定コピーが u8 の定数へ束ねているので型を変えない）
    pub const RULE_EMPTY_RAY: u16 = 64;
    /// 規則 8（2026-12-11）: 歩打ちの反則も、打ち歩詰めがありえない（打ち先の1つ前が玉の候補でない）なら
    /// 打ち先に相手の駒がいる証拠にする（規則 3・4・5 の材料が増える。`rl::action` の `MASK_VERSION` 6 と同じ条件）
    pub const RULE_PAWN_FOUL: u16 = 128;
    /// 規則 9（2026-12-11）: 規則 4 の鏡像。自分の手が受理されて空と分かったマス（通り抜けたマスと、駒を取らずに
    /// 着地したマス）には、直前の相手の1手で合駒が入っていない。王手をかけた玉が動かずに済むのは、王手駒を取るか
    /// 間へ合駒をしたときだけなので、どの王手駒についてもそれが無かったと分かれば、玉は動いていた
    pub const RULE_NO_BLOCK: u16 = 256;
    /// 今の版の規則の全部。`king_tight` のプレーン（エンコーダ v6・v7）は学習済みのネットが規則 1〜3 で読んでいるので
    /// `new` のまま。規則 4 は v8 の 152番が規則 1〜4 を名指しで使っている。規則 5〜9 を入力に使うのは次のエンコーダの版から
    pub const RULES_ALL: u16 = Self::RULE_CAPTURE as u16
        | Self::RULE_CHECK as u16
        | Self::RULE_MOVED as u16
        | Self::RULE_FOUL_OCC as u16
        | Self::RULE_KNOWN_CHECK as u16
        | Self::RULE_PASSED as u16
        | Self::RULE_EMPTY_RAY
        | Self::RULE_PAWN_FOUL
        | Self::RULE_NO_BLOCK;

    /// 規則 1〜3。**凍結版の方策ネットのエンコーダ（固定コピー）がこれを呼ぶので、規則を足しても変えない**
    /// （規則を足したら `RULES_ALL` へ入れる）
    pub fn new(my_color: Color) -> Self {
        Self::with_rules(my_color, Self::RULE_CAPTURE | Self::RULE_CHECK | Self::RULE_MOVED)
    }

    /// 今の版の規則の全部（`RULES_ALL`）
    pub fn latest(my_color: Color) -> Self {
        Self::with_rules(my_color, Self::RULES_ALL)
    }

    /// 使う規則を選ぶ（規則ごとの効きを測るため。0 なら `KingCandidates` と同じ候補になる）。
    /// 規則 1〜6 の定数（u8）を束ねたものも、規則 7 以降（u16）を含むものも渡せる
    pub fn with_rules(my_color: Color, rules: impl Into<u16>) -> Self {
        let rules: u16 = rules.into();
        let king = Position::initial().king_square(my_color.other());
        Self {
            my_color,
            model: crate::model::GameModel::new(my_color),
            cands: king.into_iter().collect(),
            checking_board: None,
            known: vec![],
            in_check: false,
            done: 0,
            gave_up: king.is_none(),
            rules,
            empty: vec![],
            last_my_move: None,
            last_opp: None,
            #[cfg(test)]
            oracle: None,
            #[cfg(test)]
            opp_seen: 0,
        }
    }

    pub fn done(&self) -> usize {
        self.done
    }

    fn has(&self, rule: impl Into<u16>) -> bool {
        self.rules & rule.into() != 0
    }

    /// テスト専用: 真実（この手で玉が動いたか）が与えられていれば、その場合だけの候補にする
    #[cfg(test)]
    fn oracle_step(&self, st: &OppStep, next: std::collections::BTreeSet<Coord>) -> std::collections::BTreeSet<Coord> {
        match self.oracle.as_ref().and_then(|o| o.get(self.opp_seen)) {
            Some(true) => st.king_moves(&self.cands, |_| true),
            Some(false) => st.stay(&self.cands),
            None => next,
        }
    }

    /// `log` の未処理のイベントを処理する。自分の手も相手の手も直後の王手宣言を見て処理するので、末尾の
    /// 着手は宣言が届くまで処理を保留する（`candidates` が写しの上で処理する）
    pub fn advance(&mut self, log: &ObservationLog) {
        let events = log.events();
        while self.done < events.len() && !self.gave_up {
            let last = self.done + 1 == events.len();
            if last && matches!(events[self.done], Observation::MyMove { .. } | Observation::OpponentMoved { .. }) {
                break;
            }
            self.step(events, self.done);
            self.done += 1;
        }
    }

    pub fn candidates(
        &self,
        log: &ObservationLog,
        locked: &std::collections::BTreeSet<Coord>,
    ) -> std::collections::BTreeSet<Coord> {
        let events = log.events();
        let mut cands = if self.gave_up {
            return all_squares();
        } else if let Some(next) = self.peek_opponent_move(events) {
            next
        } else if self.done < events.len() {
            // 保留した末尾の着手を写しの上で処理する
            let mut t = self.clone();
            while t.done < events.len() && !t.gave_up {
                t.step(events, t.done);
                t.done += 1;
            }
            if t.gave_up {
                return all_squares();
            }
            t.cands
        } else {
            self.cands.clone()
        };
        if !locked.is_empty() {
            let pruned: std::collections::BTreeSet<Coord> = cands.difference(locked).copied().collect();
            if !pruned.is_empty() {
                cands = pruned;
            }
        }
        cands
    }

    /// 保留しているのが末尾の相手の手1つだけ（自分の手番の頭のふつうの形）なら、その手の後の候補を状態を
    /// 変えずに出す。末尾なので王手宣言は無い。結果は `step` で処理したときと同じ
    fn peek_opponent_move(&self, events: &[Observation]) -> Option<std::collections::BTreeSet<Coord>> {
        if self.done + 1 != events.len() {
            return None;
        }
        let Observation::OpponentMoved { captured_my_piece_at, .. } = &events[self.done] else {
            return None;
        };
        let captured_sq = captured_my_piece_at
            .as_deref()
            .and_then(crate::board::parse_usi_square);
        let mut board = my_only_board(&self.model);
        if let Some(x) = captured_sq {
            board.set(x, None);
        }
        let st = OppStep {
            my_color: self.my_color,
            board: &board,
            checking_board: self.checking_board.as_ref(),
            captured_sq,
            use_capture: self.has(Self::RULE_CAPTURE),
            discover: None,
            my_move: self.last_my_move,
            empty: &self.empty,
            ray: self.has(Self::RULE_EMPTY_RAY),
            no_block: &[],
        };
        let next = st.normal(&self.cands);
        #[cfg(test)]
        let next = self.oracle_step(&st, next);
        Some(if next.is_empty() { all_squares() } else { next })
    }

    fn step(&mut self, events: &[Observation], i: usize) {
        use std::collections::BTreeSet;
        let my_color = self.my_color;
        let opp = my_color.other();
        let rules = self.rules;
        let on = |rule: u8| rules & u16::from(rule) != 0;
        let e = &events[i];
        self.model.apply(e);
        match e {
            Observation::MyMove { usi, captured, .. } => {
                let board = my_only_board(&self.model);
                let squares = crate::shogi::parse_usi(usi).map(|mv| match mv {
                    ShogiMove::Board { from, to, .. } => (to, Some(from)),
                    ShogiMove::Drop { to, .. } => (to, None),
                });
                let between_squares: Vec<Coord> = match squares {
                    Some((to, Some(from))) => all_squares().into_iter().filter(|&x| between(from, to, x)).collect(),
                    _ => vec![],
                };
                // 規則 9: この手で空だったと分かったマスには、直前の相手の1手で合駒が入っていない
                if rules & Self::RULE_NO_BLOCK != 0
                    && let (Some(lo), Some((to, _))) = (&self.last_opp, squares)
                    && lo.checking_board.is_some()
                {
                    let mut z = between_squares.clone();
                    if captured.is_none() {
                        z.push(to);
                    }
                    let narrowed: BTreeSet<Coord> =
                        lo.recompute_no_block(my_color, rules, &z).intersection(&self.cands).copied().collect();
                    if !narrowed.is_empty() {
                        self.cands = narrowed;
                    }
                }
                // 規則 3: 居ると分かっていた駒のマスが空だった（駒を取らずに着地した・通り抜けた・打てた）
                if let Some((to, from)) = squares {
                    let cands = &mut self.cands;
                    self.known.retain(|p| {
                        let landed = to == p.sq;
                        let passed = from.is_some_and(|f| between(f, to, p.sq));
                        if landed && captured.is_some() {
                            return false; // そこの駒を取った（同じ駒かは分からない）
                        }
                        if !(landed || passed) {
                            return true;
                        }
                        let narrowed: BTreeSet<Coord> =
                            cands.iter().copied().filter(|k| p.moved.contains(k) || p.king.contains(k)).collect();
                        if !narrowed.is_empty() {
                            *cands = narrowed;
                        }
                        false
                    });
                }
                self.in_check = false;
                self.last_opp = None;
                self.empty.clear();
                self.last_my_move = squares.map(|(to, from)| (to, from, captured.is_some()));
                let declared = matches!(
                    events.get(i + 1),
                    Some(Observation::Check { in_check }) if *in_check == opp
                );
                // 規則 7: いま空と分かっているマス（通り抜けたマスと元のマス）。相手の次の1手まで持つ
                let empty: Vec<Coord> = match squares {
                    Some((_, Some(from))) if rules & Self::RULE_EMPTY_RAY != 0 => {
                        between_squares.iter().copied().chain([from]).collect()
                    }
                    _ => vec![],
                };
                let newly = match (declared, squares) {
                    (true, Some((to, from))) => {
                        // 規則 5 ①: いまも確かにいる相手の駒は利きを遮る（そのマスの駒が玉なら王手はそこに届く）
                        let mut b = board.clone();
                        if on(Self::RULE_KNOWN_CHECK) {
                            for p in self.known.iter().filter(|p| p.sure && board.piece_at(p.sq).is_none()) {
                                b.set(p.sq, Some(crate::shogi::Piece { color: opp, role: Role::Gold }));
                            }
                        }
                        Some(newly_attacked_squares(&b, my_color, to, from, captured.is_some()))
                    }
                    _ => None,
                };
                let passed: &[Coord] = if on(Self::RULE_PASSED) { &between_squares } else { &[] };
                let filter = |set: &mut BTreeSet<Coord>| {
                    set.retain(|k| !passed.contains(k));
                    if declared {
                        match &newly {
                            Some(newly) => set.retain(|k| newly.contains(k)),
                            None => set.retain(|&k| possibly_attacked(&board, k, my_color)),
                        }
                    } else {
                        set.retain(|&k| !surely_attacked(&board, k, my_color));
                        // 規則 7: 空と分かったマスだけを通る利きも確かに届いている
                        if !empty.is_empty() {
                            set.retain(|&k| !attacked_through(&board, k, my_color, |t| empty.contains(&t)));
                        }
                    }
                    set.retain(|&k| board.piece_at(k).is_none());
                };
                let before = self.cands.clone();
                filter(&mut self.cands);
                if self.cands.is_empty() {
                    // 演繹が不健全（か観測が欠けている）。制約を捨てて安全側へ
                    self.cands = before;
                    self.cands.retain(|&k| board.piece_at(k).is_none());
                    self.known.clear();
                    if self.cands.is_empty() {
                        self.gave_up = true;
                        return;
                    }
                }
                for p in &mut self.known {
                    filter(&mut p.moved);
                    filter(&mut p.king);
                }
                self.drop_useless_known();
                self.checking_board = declared.then_some(board);
                self.empty = empty;
            }
            Observation::OpponentMoved {
                captured_my_piece_at, ..
            } => {
                let captured_sq = captured_my_piece_at
                    .as_deref()
                    .and_then(crate::board::parse_usi_square);
                let gave_check = matches!(
                    events.get(i + 1),
                    Some(Observation::Check { in_check }) if *in_check == my_color
                );
                let board = my_only_board(&self.model);
                let checking_board = self.checking_board.take();
                let empty = std::mem::take(&mut self.empty);
                let by_check = on(Self::RULE_CHECK) && gave_check;
                let st = OppStep {
                    my_color,
                    board: &board,
                    checking_board: checking_board.as_ref(),
                    captured_sq,
                    use_capture: on(Self::RULE_CAPTURE),
                    discover: by_check.then(|| DiscoveredCheck::new(&self.model.my_hand(), &board, my_color)),
                    my_move: self.last_my_move,
                    empty: &empty,
                    ray: rules & Self::RULE_EMPTY_RAY != 0,
                    no_block: &[],
                };
                let next = st.normal(&self.cands);
                #[cfg(test)]
                let next = self.oracle_step(&st, next);
                #[cfg(test)]
                {
                    self.opp_seen += 1;
                }
                self.last_opp = None;
                if next.is_empty() {
                    self.cands = all_squares();
                    self.known.clear();
                } else {
                    // 相手の手が王手なら、次の自分の受理手まで反則を読まない（`in_check`）ので材料は要らない
                    if (on(Self::RULE_FOUL_OCC) || rules & Self::RULE_NO_BLOCK != 0) && !gave_check {
                        self.last_opp = Some(LastOpp {
                            prev: self.cands.clone(),
                            board: board.clone(),
                            checking_board: checking_board.clone(),
                            captured_sq,
                            my_move: self.last_my_move,
                            empty: empty.clone(),
                        });
                    }
                    let not_king = st.stay(&self.cands);
                    // 規則 5 ②: 直前の自分の手が王手なら、この手で動いたのが p（玉でない）とき、その手は p のマスから
                    // 王手を解消した手。王手のとき p はそのマスにいたので、利きも遮っていた
                    let resolve = match (&checking_board, self.last_my_move) {
                        (Some(cb), Some(my_move)) if on(Self::RULE_KNOWN_CHECK) => Some((cb, my_move)),
                        _ => None,
                    };
                    for p in &mut self.known {
                        p.sure = false;
                        let mut moved = st.normal(&p.moved);
                        match resolve {
                            Some((cb, my_move)) => {
                                let ok = resolvable_from(cb, my_color, my_move, captured_sq, p.sq);
                                moved.extend(not_king.iter().copied().filter(|&k| ok(k)));
                            }
                            None => moved.extend(not_king.iter().copied()),
                        }
                        p.moved = moved;
                        p.king = st.normal(&p.king);
                    }
                    self.cands = next;
                    if let (true, Some(x)) = (on(Self::RULE_MOVED), captured_sq) {
                        // 駒を取った駒は取ったマスにいる
                        self.known.retain(|p| p.sq != x);
                        let king = self.cands.contains(&x).then_some(x).into_iter().collect();
                        self.push_known(KnownPiece { sq: x, moved: BTreeSet::new(), king, sure: true });
                    }
                    self.drop_useless_known();
                }
                self.in_check = gave_check;
            }
            Observation::MyFoul { usi, .. } => {
                if self.in_check {
                    return;
                }
                let Some((sq, by_drop)) = self.foul_occupied(usi) else {
                    return;
                };
                if by_drop && on(Self::RULE_MOVED) {
                    // 前から居ると分かっていたマスなら、いま居ると分かったほうへ置き換える（こちらのほうが絞れる）
                    self.known.retain(|p| p.sq != sq);
                    let king = self.cands.contains(&sq).then_some(sq).into_iter().collect();
                    self.push_known(KnownPiece { sq, moved: BTreeSet::new(), king, sure: true });
                }
                if on(Self::RULE_FOUL_OCC)
                    && let Some(lo) = &self.last_opp
                {
                    let narrowed: BTreeSet<Coord> =
                        lo.recompute(my_color, rules, sq).intersection(&self.cands).copied().collect();
                    if !narrowed.is_empty() {
                        self.cands = narrowed;
                        self.drop_useless_known();
                    }
                }
            }
            _ => {}
        }
    }

    /// 王手を受けていない手番の反則から、相手の駒がいると確定するマス（と、それが打ちの反則か）。
    ///
    /// - 歩以外の打ち: 打ちで自玉が危なくなることは無いので、打ち先に相手の駒がいる（二歩・打ち歩詰めは歩だけ。
    ///   行き所のないマスと自駒のマスは念のため除く）。持っていない駒の打ちは空きマスでも反則になるので、
    ///   その駒種を持っていたときに限る（反則は持ち駒を変えないので、いまの持ち駒が打った時点の持ち駒）
    /// - 歩打ち（規則 8）: 二歩でなく、打ち歩詰めもありえない（打ち先の1つ前のマスが玉の候補でない）なら同じ
    /// - 間が1マスの飛び駒の移動（規則 4 だけが使う）: 行き先に相手の駒がいても取れるので、原因は間の1マスの
    ///   遮りか、動いた駒のピン。動いた駒が自玉の筋で最初の自駒で、移動がその筋に沿わないときはピンがありうるので
    ///   使わない（`rl::action` の `Deduction` の飛び越え反則と同じ条件）。不正な成り・行き所の無い不成は
    ///   空きマスでも反則なので除く
    fn foul_occupied(&self, usi: &str) -> Option<(Coord, bool)> {
        let mine: HashMap<Coord, Role> = self
            .model
            .my_pieces()
            .iter()
            .filter_map(|p| Some((crate::board::parse_usi_square(&p.square)?, p.role)))
            .collect();
        // 自分から見た段（1 が一番奥）
        let far = |rank: i8| if self.my_color == Color::Sente { rank } else { 10 - rank };
        match crate::shogi::parse_usi(usi)? {
            ShogiMove::Drop { role, to } => {
                if self.model.my_hand().get(&role).copied().unwrap_or(0) == 0 {
                    return None;
                }
                let dead_end = match role {
                    Role::Pawn | Role::Lance => far(to.rank) <= 1,
                    Role::Knight => far(to.rank) <= 2,
                    _ => false,
                };
                if dead_end || mine.contains_key(&to) {
                    return None;
                }
                if role == Role::Pawn {
                    if !self.has(Self::RULE_PAWN_FOUL) {
                        return None;
                    }
                    // 二歩
                    if mine.iter().any(|(c, r)| c.file == to.file && *r == Role::Pawn) {
                        return None;
                    }
                    // 打ち歩詰めは、打った歩が王手になる（玉が打ち先の1つ前にいる）ときだけ
                    let forward = if self.my_color == Color::Sente { -1 } else { 1 };
                    let ahead = Coord { file: to.file, rank: to.rank + forward };
                    if self.cands.contains(&ahead) {
                        return None;
                    }
                }
                Some((to, true))
            }
            ShogiMove::Board { from, to, promote } => {
                let (df, dr) = (to.file - from.file, to.rank - from.rank);
                if df.abs().max(dr.abs()) != 2 || !(df == 0 || dr == 0 || df.abs() == dr.abs()) {
                    return None;
                }
                let unit = (df.signum(), dr.signum());
                let role = *mine.get(&from)?;
                let mid = Coord { file: from.file + unit.0, rank: from.rank + unit.1 };
                // 自駒のマスへ・自駒を飛び越える移動は空きマスでも反則（候補外）
                if mine.contains_key(&to) || mine.contains_key(&mid) {
                    return None;
                }
                let forward = if self.my_color == Color::Sente { -1 } else { 1 };
                let orth = unit.0 == 0 || unit.1 == 0;
                let slides = match role {
                    Role::Rook | Role::Dragon => orth,
                    Role::Bishop | Role::Horse => !orth,
                    Role::Lance => unit == (0, forward),
                    _ => false,
                };
                if !slides {
                    return None;
                }
                let promotable = matches!(role, Role::Rook | Role::Bishop | Role::Lance);
                if promote && !(promotable && (far(from.rank) <= 3 || far(to.rank) <= 3)) {
                    return None;
                }
                if !promote && role == Role::Lance && far(to.rank) <= 1 {
                    return None;
                }
                // 自玉の筋で最初の自駒なら、その筋に沿わない移動はピンで反則になりうる
                let king = mine.iter().find(|(_, r)| **r == Role::King).map(|(c, _)| *c)?;
                let pinnable = (-1..=1i8).flat_map(|a| (-1..=1i8).map(move |b| (a, b))).any(|d| {
                    if d == (0, 0) || d == unit || d == (-unit.0, -unit.1) {
                        return false;
                    }
                    let mut c = Coord { file: king.file + d.0, rank: king.rank + d.1 };
                    while on_board(c) && !mine.contains_key(&c) {
                        c = Coord { file: c.file + d.0, rank: c.rank + d.1 };
                    }
                    c == from
                });
                if pinnable {
                    return None;
                }
                Some((mid, false))
            }
        }
    }

    /// 候補をもう絞れない駒を捨てる。候補が全部 `moved ∪ king` に入っていれば、その駒が動いていたと分かっても
    /// 何も落ちない。候補も `moved`・`king` も同じ操作で進むので、一度そうなれば以後もずっとそうなる（損は無い）
    fn drop_useless_known(&mut self) {
        let cands = &self.cands;
        self.known
            .retain(|p| !cands.iter().all(|k| p.moved.contains(k) || p.king.contains(k)));
    }

    fn push_known(&mut self, p: KnownPiece) {
        if self.known.len() >= MAX_KNOWN {
            self.known.remove(0);
        }
        self.known.push(p);
    }
}

/// 相手の1手ぶんの候補の進め方（`KingCandidatesTight`）
struct OppStep<'a> {
    my_color: Color,
    /// 相手の手の後の、自駒だけの盤
    board: &'a Position,
    /// 直前の自分の手が王手だったときの自駒だけの盤
    checking_board: Option<&'a Position>,
    captured_sq: Option<Coord>,
    /// 規則 1 を使う
    use_capture: bool,
    /// 規則 2 が効く手（こちらへ王手をかけた手）のときだけ
    discover: Option<DiscoveredCheck<'a>>,
    /// 直前の自分の受理手（着地点, 元のマス, 駒を取ったか）。王手駒の候補を出すのに使う（規則 7・9）
    my_move: Option<(Coord, Option<Coord>, bool)>,
    /// 直前の自分の手の直後に空と分かっていたマス（規則 7）
    empty: &'a [Coord],
    /// 規則 7 を使う
    ray: bool,
    /// 相手の手の後に空だったと分かったマス（規則 9。計算し直すときだけ入る）
    no_block: &'a [Coord],
}

impl OppStep<'_> {
    /// 直前に掛けた王手の王手駒が隣接していて（＝合駒で防げない）取られてもいないなら、玉は動くしかなかった
    fn forced(&self, k: Coord) -> bool {
        self.checking_board.is_some_and(|b| {
            b.pieces().any(|(from, pc)| {
                pc.color == self.my_color && unblockable(from, k) && b.attacks(from, k) && Some(from) != self.captured_sq
            })
        }) || self.forced_no_block(k)
    }

    /// 規則 9: k の玉への王手駒になりうる自駒のどれも、取られておらず、k との間のマスが全部 `no_block`
    /// （相手の手の後に空だった）なら、合駒も無かったので玉は動くしかなかった。王手駒の候補は上界なので、
    /// 1枚でも受けられたかもしれないものがあれば絞らない
    fn forced_no_block(&self, k: Coord) -> bool {
        if self.no_block.is_empty() {
            return false;
        }
        let checkers = self.possible_checkers(k);
        !checkers.is_empty()
            && checkers.iter().all(|&c| {
                Some(c) != self.captured_sq
                    && (unblockable(c, k)
                        || all_squares().into_iter().filter(|&t| between(c, k, t)).all(|t| self.no_block.contains(&t)))
            })
    }

    /// 直前の自分の手（王手）で k の玉に新たに利きが生じ得た自駒（`newly_attacked_squares` と同じ3通りの作り方）。
    /// 玉が k にいて王手を受けていたなら、本当の王手駒は必ずこの中にいる
    fn possible_checkers(&self, k: Coord) -> Vec<Coord> {
        let (Some(cb), Some((to, from, captured))) = (self.checking_board, self.my_move) else {
            return vec![];
        };
        cb.pieces()
            .filter(|&(p, pc)| {
                pc.color == self.my_color
                    && cb.attacks(p, k)
                    && (p == to || from.is_some_and(|f| between(p, k, f)) || (captured && between(p, k, to)))
            })
            .map(|(p, _)| p)
            .collect()
    }

    /// 規則 7: 玉が k から n へ動いたとき、n に自分の飛び駒の利きが確かに届くか。玉が動いたのなら玉のほかは
    /// 動いていないので、自分の手の直後に空と分かっていたマス・玉が離れた k・玉が受けていた王手の線
    /// （王手駒の候補が1枚のとき、その駒と k の間）は空のまま
    fn ray_attacked(&self, k: Coord, n: Coord) -> bool {
        if !self.ray || (self.empty.is_empty() && self.checking_board.is_none()) {
            return false;
        }
        let checkers = self.possible_checkers(k);
        let line = match checkers[..] {
            [c] => Some(c),
            _ => None,
        };
        attacked_through(self.board, n, self.my_color, |t| {
            t == k || self.empty.contains(&t) || line.is_some_and(|c| between(c, k, t))
        })
    }

    fn prune(&self, set: &mut std::collections::BTreeSet<Coord>) {
        // 相手は自玉を王手に晒す手を指せない
        set.retain(|&k| !surely_attacked(self.board, k, self.my_color));
        set.retain(|&k| self.board.piece_at(k).is_none());
    }

    /// 玉ではない駒の手だったとき
    fn stay(&self, set: &std::collections::BTreeSet<Coord>) -> std::collections::BTreeSet<Coord> {
        let mut next: std::collections::BTreeSet<Coord> = set.iter().copied().filter(|&k| !self.forced(k)).collect();
        self.prune(&mut next);
        next
    }

    /// 玉が動いた手だったときの移動先（`normal` から「動かなかった」を除いたもの）。移動先は `allow` を満たすものだけ
    fn king_moves(
        &self,
        set: &std::collections::BTreeSet<Coord>,
        allow: impl Fn(Coord) -> bool,
    ) -> std::collections::BTreeSet<Coord> {
        let mut next = std::collections::BTreeSet::new();
        for &k in set {
            let can_go = |n: Coord| {
                on_board(n)
                    && allow(n)
                    && self.discover.as_ref().is_none_or(|d| d.possible(k, n))
                    && !self.ray_attacked(k, n)
            };
            match self.captured_sq {
                Some(x) if self.use_capture => {
                    if (k.file - x.file).abs().max((k.rank - x.rank).abs()) == 1 && can_go(x) {
                        next.insert(x);
                    }
                }
                _ => {
                    for df in -1..=1i8 {
                        for dr in -1..=1i8 {
                            let n = Coord { file: k.file + df, rank: k.rank + dr };
                            if (df, dr) != (0, 0) && can_go(n) {
                                next.insert(n);
                            }
                        }
                    }
                }
            }
        }
        self.prune(&mut next);
        next
    }

    /// どの駒の手か分からないとき
    fn normal(&self, set: &std::collections::BTreeSet<Coord>) -> std::collections::BTreeSet<Coord> {
        let mut next = std::collections::BTreeSet::new();
        for &k in set {
            if !self.forced(k) {
                next.insert(k);
            }
            let can_go = |n: Coord| {
                on_board(n) && self.discover.as_ref().is_none_or(|d| d.possible(k, n)) && !self.ray_attacked(k, n)
            };
            match self.captured_sq {
                Some(x) if self.use_capture => {
                    if (k.file - x.file).abs().max((k.rank - x.rank).abs()) == 1 && can_go(x) {
                        next.insert(x);
                    }
                }
                _ => {
                    for df in -1..=1i8 {
                        for dr in -1..=1i8 {
                            let n = Coord { file: k.file + df, rank: k.rank + dr };
                            if (df, dr) != (0, 0) && can_go(n) {
                                next.insert(n);
                            }
                        }
                    }
                }
            }
        }
        self.prune(&mut next);
        next
    }
}

impl LastOpp {
    fn step<'a>(&'a self, my_color: Color, rules: u16, no_block: &'a [Coord]) -> OppStep<'a> {
        OppStep {
            my_color,
            board: &self.board,
            checking_board: self.checking_board.as_ref(),
            captured_sq: self.captured_sq,
            use_capture: rules & u16::from(KingCandidatesTight::RULE_CAPTURE) != 0,
            // 相手の手は王手ではない（王手なら材料を持たない）ので、規則 2 の出番は無い
            discover: None,
            my_move: self.my_move,
            empty: &self.empty,
            ray: rules & KingCandidatesTight::RULE_EMPTY_RAY != 0,
            no_block,
        }
    }

    /// 規則 9: 相手の手の後に空だったと分かったマス `z`（自分の次の手が通り抜けた・駒を取らずに着地した）から、
    /// 直前の相手の1手の後の候補を計算し直す。`z` に合駒は入っていないので、王手駒が取られておらず間のマスが
    /// 全部 `z` に入る玉は動くしかなかった（`OppStep::forced_no_block`）。`z` はいま空なので玉もいない
    fn recompute_no_block(&self, my_color: Color, rules: u16, z: &[Coord]) -> std::collections::BTreeSet<Coord> {
        let st = self.step(my_color, rules, z);
        let mut out = st.stay(&self.prev);
        out.extend(st.king_moves(&self.prev, |_| true));
        out.retain(|k| !z.contains(k));
        out
    }

    /// 規則 4: 相手の手の後（いま）に相手の駒がいると確定したマス `s` から、直前の相手の1手の後の候補を計算し直す。
    /// 相手の1手は1枚の駒しか動かさないので、`s` の駒の有無が変わるのは着手駒が `s` から出た・`s` に入ったときだけ。
    /// いま `s` が埋まっているので次のどれか:
    ///
    /// - 着手駒が玉でない（`s` への合駒・取りも含む）: 玉は動いていない（`OppStep::stay`）
    /// - 玉が `s` へ動いた
    /// - 玉が `s` 以外へ動いた: 玉は `s` にいなかった（いれば `s` が空く）うえ、`s` は手の前から埋まっていた。
    ///   直前の自分の手が王手なら、その王手は `s` が埋まった盤でも玉に届いていたはず。自分の手が `s` を
    ///   空けた・通り抜けた（その時点で `s` は空）なら、この場合は無い
    ///
    /// スクショの例（2026-11-29）: ▲6三竜の王手に相手が応じ、▲8三竜（6三→8三）が反則なら 7三に相手の駒がいる。
    /// 7三の玉は竜が隣なので動くしかなく、動けば 7三は空く。8三・9三の玉への王手は 7三が埋まっていては届かない。
    /// なので 7三の玉が逃げた先の 8二 は落ち、8三・9三（7三への合駒で受けた）は残る
    fn recompute(&self, my_color: Color, rules: u16, s: Coord) -> std::collections::BTreeSet<Coord> {
        let st = self.step(my_color, rules, &[]);
        let mut out = st.stay(&self.prev);
        let not_s: std::collections::BTreeSet<Coord> = self.prev.iter().copied().filter(|&k| k != s).collect();
        out.extend(st.king_moves(&not_s, |n| n == s));
        // 玉が s 以外へ動いた場合: 自分の手の後に s が埋まっていたこと
        let filled_before = match self.my_move {
            Some((to, from, _)) if from == Some(s) || from.is_some_and(|f| between(f, to, s)) => None,
            _ => Some(()),
        };
        if filled_before.is_some() {
            let before: std::collections::BTreeSet<Coord> = match (&self.checking_board, self.my_move) {
                (Some(cb), Some((to, from, captured))) if cb.piece_at(s).is_none() => {
                    let mut b = cb.clone();
                    b.set(s, Some(crate::shogi::Piece { color: my_color.other(), role: Role::Gold }));
                    let newly = newly_attacked_squares(&b, my_color, to, from, captured);
                    not_s.iter().copied().filter(|k| newly.contains(k)).collect()
                }
                _ => not_s,
            };
            out.extend(st.king_moves(&before, |n| n != s));
        }
        out
    }
}

/// 相手玉が動いて開き王手になりうるか（`KingCandidatesTight` の規則 2）。自駒の配置と相手の保有数だけで決める
struct DiscoveredCheck<'a> {
    board: &'a Position,
    my_king: Option<Coord>,
    /// 相手が持ちうる飛び駒（保有数 = 総数 − 自分の盤上 − 自分の持ち駒。成りは元の駒種で数える）
    rook: bool,
    bishop: bool,
    lance: bool,
    /// 相手の香が進む向き（段の増減）
    opp_forward: i8,
}

impl<'a> DiscoveredCheck<'a> {
    /// `board` は相手の手の後の自駒だけの盤、`hand` は自分の持ち駒
    fn new(hand: &HashMap<Role, u32>, board: &'a Position, me: Color) -> Self {
        let has = |role: Role, total: u32| {
            let on_board = board
                .pieces()
                .filter(|(_, p)| p.color == me && crate::shogi::unpromote_role(p.role) == role)
                .count() as u32;
            on_board + hand.get(&role).copied().unwrap_or(0) < total
        };
        Self {
            board,
            my_king: board.king_square(me),
            rook: has(Role::Rook, 2),
            bishop: has(Role::Bishop, 2),
            lance: has(Role::Lance, 4),
            opp_forward: if me == Color::Sente { 1 } else { -1 },
        }
    }

    /// 相手玉が k から n へ動いて、k の後ろにいる飛び駒の利きが自玉へ通りうるか
    fn possible(&self, k: Coord, n: Coord) -> bool {
        let Some(my_king) = self.my_king else { return true };
        let (df, dr) = (k.file - my_king.file, k.rank - my_king.rank);
        if !(df == 0 || dr == 0 || df.abs() == dr.abs()) {
            return false;
        }
        let d = (df.signum(), dr.signum());
        let orth = d.0 == 0 || d.1 == 0;
        // 飛び駒は k の先から自玉へ向かって（−d の向きに）利かせる
        let slider = if orth {
            self.rook || (self.lance && d == (0, -self.opp_forward))
        } else {
            self.bishop
        };
        if !slider {
            return false;
        }
        // 線から外れないと利きは通らない
        let on_line = |c: Coord| c == Coord { file: k.file + d.0, rank: k.rank + d.1 } || c == Coord { file: k.file - d.0, rank: k.rank - d.1 };
        if on_line(n) {
            return false;
        }
        // 自玉と k の間に自駒があれば遮る。k のすぐ後ろが自駒なら飛び駒の入る余地が無い
        let mut c = Coord { file: my_king.file + d.0, rank: my_king.rank + d.1 };
        while c != k {
            if self.board.piece_at(c).is_some() {
                return false;
            }
            c = Coord { file: c.file + d.0, rank: c.rank + d.1 };
        }
        let behind = Coord { file: k.file + d.0, rank: k.rank + d.1 };
        on_board(behind) && self.board.piece_at(behind).is_none()
    }
}

// ---- 以下は deduce.rs の同名の関数の写し（あちらは pin されているので共有にできない） ----

/// 規則 5 ②: 王手（`cb` = 王手をかけた手の後の自駒だけの盤、`my_move` = その手）を受けた玉が `k` にいて、相手が
/// `s` にいた駒（玉でない）を動かして王手を解消できたか。王手のとき `s` は埋まっていたので、`s` を相手の駒で
/// 埋めた盤で、`k` は自分の手で新たに利きが生じ得たマスで（王手を受けていた）、ある王手駒 `c` について
/// `s` の駒が1手で `c` を取る（相手が取ったマスが `c`）か `c` と `k` の間へ入れること。
/// 相手の駒の種類は分からないので、`s` から8方向の直線（自駒で止まる）と桂の跳び（向きは両方）を全部数える。
/// 必要条件だけを見るので健全（真の玉を落とさない）
fn resolvable_from(
    cb: &Position,
    my_color: Color,
    my_move: (Coord, Option<Coord>, bool),
    captured_sq: Option<Coord>,
    s: Coord,
) -> impl Fn(Coord) -> bool {
    // 自駒のマス（ここへは来ないはず）なら絞らない
    let own = cb.piece_at(s).is_some();
    let mut b = cb.clone();
    if !own {
        b.set(s, Some(crate::shogi::Piece { color: my_color.other(), role: Role::Gold }));
    }
    let (to, from, captured) = my_move;
    // 玉の候補 k によらず s ごとに決まる
    let newly = newly_attacked_squares(&b, my_color, to, from, captured);
    move |k: Coord| {
        if k == s {
            return false;
        }
        if own {
            return true;
        }
        if !newly.contains(&k) {
            return false;
        }
        let reach = |t: Coord| {
            let (df, dr) = (t.file - s.file, t.rank - s.rank);
            if df.abs() == 1 && dr.abs() == 2 {
                return true;
            }
            if (df, dr) == (0, 0) || !(df == 0 || dr == 0 || df.abs() == dr.abs()) {
                return false;
            }
            let unit = (df.signum(), dr.signum());
            let mut c = Coord { file: s.file + unit.0, rank: s.rank + unit.1 };
            while c != t {
                // 玉は k にいるので、k を通り抜けては動けない
                if c == k || b.piece_at(c).is_some() {
                    return false;
                }
                c = Coord { file: c.file + unit.0, rank: c.rank + unit.1 };
            }
            true
        };
        b.pieces().any(|(c, pc)| {
            if pc.color != my_color || !b.attacks(c, k) {
                return false;
            }
            match captured_sq {
                Some(x) => x == c && reach(c),
                None => all_squares().into_iter().any(|t| between(c, k, t) && reach(t)),
            }
        })
    }
}

fn all_squares() -> std::collections::BTreeSet<Coord> {
    (1..=9)
        .flat_map(|file| (1..=9).map(move |rank| Coord { file, rank }))
        .collect()
}

/// 自駒だけを置いた盤（未知のマスは空。走り駒のレイはここで最大まで伸びる）
fn my_only_board(model: &crate::model::GameModel) -> Position {
    let me = model.my_color();
    let mut pos = Position::empty(me);
    for p in model.my_pieces() {
        if let Some(sq) = crate::board::parse_usi_square(&p.square) {
            pos.set(sq, Some(crate::shogi::Piece { color: me, role: p.role }));
        }
    }
    pos
}

/// from から to への攻撃が未知の駒に遮られ**得ない**か（隣接1マス or 桂の跳び）
fn unblockable(from: Coord, to: Coord) -> bool {
    let df = (from.file - to.file).abs();
    let dr = (from.rank - to.rank).abs();
    (df <= 1 && dr <= 1) || (df == 1 && dr == 2)
}

/// sq が me の駒に**確実に**利かれているか（遮られ得ない利きだけを数える）
fn surely_attacked(board: &Position, sq: Coord, me: Color) -> bool {
    board
        .pieces()
        .any(|(from, pc)| pc.color == me && unblockable(from, sq) && board.attacks(from, sq))
}

/// sq に me の飛び駒の利きが、`is_empty` のマスだけを通って届いているか（規則 7）。sq から8方向へたどり、
/// 空と分かっているマスが続くかぎり進んで、最初に当たった自駒が sq に利いていれば届いている。
/// 空と分かっていないマスに当たればその方向は分からない（隣と桂の利きは `surely_attacked` が見る）
fn attacked_through(board: &Position, sq: Coord, me: Color, is_empty: impl Fn(Coord) -> bool) -> bool {
    for df in -1..=1i8 {
        for dr in -1..=1i8 {
            if (df, dr) == (0, 0) {
                continue;
            }
            let mut c = Coord { file: sq.file + df, rank: sq.rank + dr };
            while on_board(c) {
                if let Some(pc) = board.piece_at(c) {
                    if pc.color == me && board.attacks(c, sq) {
                        return true;
                    }
                    break;
                }
                if !is_empty(c) {
                    break;
                }
                c = Coord { file: c.file + df, rank: c.rank + dr };
            }
        }
    }
    false
}

/// sq が me の駒に利き**うる**か（未知のマスを空とみなした上界）
fn possibly_attacked(board: &Position, sq: Coord, me: Color) -> bool {
    board
        .pieces()
        .any(|(from, pc)| pc.color == me && board.attacks(from, sq))
}

/// from から to への直線上（両端を除く）に x があるか。走り駒の「線が開いたか」判定用
fn between(from: Coord, to: Coord, x: Coord) -> bool {
    let (df, dr) = (to.file - from.file, to.rank - from.rank);
    let step = |v: i8| v.signum();
    // 直線（縦横斜め）でなければ通り道は無い
    if !(df == 0 || dr == 0 || df.abs() == dr.abs()) {
        return false;
    }
    let (sf, sr) = (step(df), step(dr));
    let mut c = Coord { file: from.file + sf, rank: from.rank + sr };
    while c != to {
        if c == x {
            return true;
        }
        c = Coord { file: c.file + sf, rank: c.rank + sr };
    }
    false
}

/// 自分の着手によって**新たに**自駒の利きが生じ得るマスの上界。
/// 相手は自分から自玉を王手に晒す手を指せないので、新しい王手は必ず自分の手が作る。
/// 作り方は3通りしかない:
/// - (A) 着手した駒が着地点から利かせる
/// - (B) 出て行ったマス（from）を通る自分の走り駒の線が開く（開き王手）
/// - (C) 取った駒が居たマス（to）を通る自分の走り駒の線が開く
///
/// 集合の**差分**（after で利く ∧ before で利かない）では計算しない: 上界どうしの
/// 差は上界にならず（before 側が過大に主張すると真の新規王手マスを落とす）健全性が壊れる。
/// A/B/C を構成的に足し上げることで上界を保つ
fn newly_attacked_squares(
    after: &Position,
    me: Color,
    to: Coord,
    from: Option<Coord>,
    captured: bool,
) -> std::collections::BTreeSet<Coord> {
    let mut out = std::collections::BTreeSet::new();
    for file in 1..=9i8 {
        for rank in 1..=9i8 {
            let s = Coord { file, rank };
            if s == to {
                continue; // 着地点には自駒が居る
            }
            // (A) 着手した駒の利き
            if after.attacks(to, s) {
                out.insert(s);
                continue;
            }
            // (B)(C) 開いた線
            let opened = after.pieces().any(|(p, pc)| {
                pc.color == me
                    && p != to
                    && after.attacks(p, s)
                    && (from.is_some_and(|f| between(p, s, f)) || (captured && between(p, s, to)))
            });
            if opened {
                out.insert(s);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::make_usi_square;
    use crate::deduce::opp_king_candidates;
    use crate::scenario_core::{load_scenario, replay, scenarios_dir, side_idx};
    use crate::deduce::ImmobilePawns as ImmobilePawnsAlias;

    fn sq(s: &str) -> Coord {
        crate::board::parse_usi_square(s).unwrap()
    }

    fn set(v: &[&str]) -> std::collections::BTreeSet<Coord> {
        v.iter().map(|s| sq(s)).collect()
    }

    /// **健全性（締めた版）**: 真の玉を落とさず、元の版より広くもならない（2局・全手数・両視点）。
    /// 規則なしは元の版と同じ候補になり、続きだけ食わせた結果・手番の頭の近道の結果は先頭からたどり直した結果と同じ
    #[test]
    fn 締めた敵玉候補は真実を落とさない() {
        for name in ["archive/king-deduction.kif", "archive/quest_20260731.kif"] {
            let path = scenarios_dir().join(name);
            let kifu = load_scenario(&path.to_string_lossy(), Some(0), None, None)
                .unwrap()
                .kifu;
            let mut grown = [KingCandidatesTight::new(Color::Sente), KingCandidatesTight::new(Color::Gote)];
            let mut narrower = 0;
            for ply in 0..=kifu.plies.len() {
                let rep = replay(&kifu, ply);
                for me in [Color::Sente, Color::Gote] {
                    let log = &rep.logs[side_idx(me)];
                    let locked = immobile_opponent_pawns(me, log);
                    let old = opp_king_candidates(me, log);
                    let tight = opp_king_candidates_tight(me, log);
                    let truth = rep.pos.king_square(me.other()).expect("玉");
                    assert!(
                        tight.contains(&truth),
                        "{name} ply={ply} {me:?}視点: 真実 {} が候補{}件に無い",
                        make_usi_square(truth),
                        tight.len()
                    );
                    assert!(tight.is_subset(&old), "{name} ply={ply} {me:?}視点: 元の版より広い");
                    narrower += (tight.len() < old.len()) as usize;
                    let mut none = KingCandidatesTight::with_rules(me, 0u8);
                    none.advance(log);
                    assert_eq!(none.candidates(log, &locked), old, "{name} ply={ply} {me:?}視点: 規則なし");
                    let g = &mut grown[side_idx(me)];
                    g.advance(log);
                    assert_eq!(g.candidates(log, &locked), tight, "{name} ply={ply} {me:?}視点: 続きだけ食わせた結果");
                    // 末尾の相手の手を、近道でなくふつうに処理させる（後ろに1つ足す）
                    let mut longer = ObservationLog::default();
                    for e in log.events() {
                        longer.record(e.clone());
                    }
                    longer.record(Observation::OpponentFoul { count: 0 });
                    assert_eq!(opp_king_candidates_tight(me, &longer), tight, "{name} ply={ply} {me:?}視点: 近道");
                }
            }
            assert!(narrower > 0, "{name}: 一度も絞れていない");
        }
    }

    /// 規則 1: 相手が駒を取った手では、候補は「動かなかった」か「取ったマス（玉が取った）」だけ
    #[test]
    fn 駒を取った手では取ったマスにしか広げない() {
        let board = Position::empty(Color::Sente);
        let step = |x: Option<&str>| OppStep {
            my_color: Color::Sente,
            board: &board,
            checking_board: None,
            captured_sq: x.map(sq),
            use_capture: true,
            discover: None,
            my_move: None,
            empty: &[],
            ray: false,
            no_block: &[],
        };
        // 玉の隣で取った: 取ったのが玉かもしれない
        assert_eq!(step(Some("4b")).normal(&set(&["5a"])), set(&["5a", "4b"]));
        // 離れたマスで取った: 玉は動いていない
        assert_eq!(step(Some("2b")).normal(&set(&["5a"])), set(&["5a"]));
        // 駒を取っていない手は今までどおり1マス広げる
        assert_eq!(step(None).normal(&set(&["5a"])), set(&["4a", "4b", "5a", "5b", "6a", "6b"]));
    }

    /// 規則 2: 相手がこちらへ王手をかけた手で玉が動いたなら開き王手。玉が自玉と同じ線にいて、その線から外れる
    /// 移動先にだけ広げる
    #[test]
    fn 王手をかけた手では開き王手になる移動にしか広げない() {
        use crate::shogi::Piece;
        let mine = |role| Some(Piece { color: Color::Sente, role });
        let mut board = Position::empty(Color::Sente);
        board.set(sq("5i"), mine(Role::King));
        let none = HashMap::new();
        let d = DiscoveredCheck::new(&none, &board, Color::Sente);
        // 同じ筋: 後ろ（5b・5a）の飛車か香の利きが通る
        assert!(d.possible(sq("5c"), sq("4c")));
        assert!(d.possible(sq("5c"), sq("6b")));
        assert!(!d.possible(sq("5c"), sq("5b")), "線の上を動いても利きは通らない");
        assert!(!d.possible(sq("5c"), sq("5d")), "線の上を動いても利きは通らない");
        // 斜め: 後ろ（1e）の角の利きが通る
        assert!(d.possible(sq("2f"), sq("2e")));
        assert!(!d.possible(sq("1e"), sq("1d")), "後ろに飛び駒の入るマスが無い");
        assert!(!d.possible(sq("4c"), sq("3c")), "自玉と同じ線にいない");
        // 候補の進め方: 5c の玉は線から外れる6マスへ、4c の玉は動かない
        let step = OppStep {
            my_color: Color::Sente,
            board: &board,
            checking_board: None,
            captured_sq: None,
            use_capture: true,
            discover: Some(DiscoveredCheck::new(&none, &board, Color::Sente)),
            my_move: None,
            empty: &[],
            ray: false,
            no_block: &[],
        };
        assert_eq!(
            step.normal(&set(&["4c", "5c"])),
            set(&["4b", "4c", "4d", "5c", "6b", "6c", "6d"])
        );
        // 間に自駒があれば遮る
        let mut blocked = board.clone();
        blocked.set(sq("5g"), mine(Role::Pawn));
        assert!(!DiscoveredCheck::new(&none, &blocked, Color::Sente).possible(sq("5c"), sq("4c")));
        // 飛車を2枚とも自分が持っていれば縦横は香だけ。相手の香は自分の側へしか利かない
        let rooks: HashMap<Role, u32> = [(Role::Rook, 2)].into();
        let d = DiscoveredCheck::new(&rooks, &board, Color::Sente);
        assert!(d.possible(sq("5c"), sq("4c")), "後ろの香");
        assert!(!d.possible(sq("2i"), sq("2h")), "横は飛車だけ");
        assert!(d.possible(sq("2f"), sq("2e")), "斜めは角");
        let mut low = Position::empty(Color::Sente);
        low.set(sq("5e"), mine(Role::King));
        assert!(!DiscoveredCheck::new(&rooks, &low, Color::Sente).possible(sq("5g"), sq("4g")), "香は後ろへ利かない");
        // 香も4枚とも自分のものなら縦横は無い
        let all: HashMap<Role, u32> = [(Role::Rook, 2), (Role::Lance, 4)].into();
        assert!(!DiscoveredCheck::new(&all, &board, Color::Sente).possible(sq("5c"), sq("4c")));
    }

    /// 規則 3: 居ると分かっていた相手の駒が動いていたと分かれば、間の1手は玉の手ではない（その駒が玉だった
    /// 場合は、玉がそのマスにいたことになる）
    #[test]
    fn 居ると分かっていた駒が動いていたら絞れる() {
        let mut log = ObservationLog::default();
        let mine = |n: u32, usi: &str| Observation::MyMove {
            move_number: n,
            usi: usi.to_string(),
            captured: None,
        };
        let theirs = |n: u32| Observation::OpponentMoved {
            move_number: n,
            captured_my_piece_at: None,
        };
        log.record(mine(1, "7g7f"));
        log.record(theirs(2));
        // 角を取って持ち駒にする（打ちの反則を「駒がいる」証拠にするには、その駒を持っている必要がある）
        log.record(Observation::MyMove {
            move_number: 3,
            usi: "8h2b+".to_string(),
            captured: Some(Role::Bishop),
        });
        log.record(theirs(4));
        // 王手を受けていない手番の角打ちが反則 = 3c に相手の駒がいる
        log.record(Observation::MyFoul {
            move_number: 5,
            usi: "B*3c".to_string(),
        });
        log.record(mine(5, "2g2f"));
        log.record(theirs(6));
        let before = opp_king_candidates_tight(Color::Sente, &log);
        // 馬の隣（3a・3b・3c）を除いた相手の2手ぶんから、もう1手広げたもの
        assert!(before.len() > 12, "まだ絞れていない: {}件", before.len());
        // 馬が 3c を通り抜けて 4d に着地できた = 3c の駒は相手の直前の1手で動いていた。その1手は玉の手では
        // ないので、玉は1手前（2g2f の後）の候補のまま。そこから 4d の馬の隣（4c・5c）が消える
        log.record(mine(7, "2b4d"));
        let tight = opp_king_candidates_tight(Color::Sente, &log);
        assert_eq!(
            tight,
            set(&["4a", "4b", "5a", "5b", "6a", "6b", "6c", "7a", "7b", "7c"])
        );
        let old = opp_king_candidates(Color::Sente, &log);
        assert!(tight.is_subset(&old) && tight.len() < old.len(), "元の版より絞れる: {}件", old.len());
    }

    /// 規則 4（2026-11-29 の実戦のスクショ）: ▲6一竜→▲6三竜と王手を続け、相手が応じた後の ▲8三竜（6三→8三）の
    /// 反則で 7三に相手の駒がいると分かる。7三の玉は竜が隣なので動くしかなく、動けば 7三は空くので、7三から
    /// 逃げた先の 8二は落ちる。9三の玉への王手は 7三が埋まっていては届かないので、9三の玉が 8二へ逃げた形も無い。
    /// 9三の玉が 7三への合駒で受けた形は残る
    #[test]
    fn 反則で埋まったと分かったマスから直前の相手の手を絞り直す() {
        use crate::shogi::Piece;
        let me = Color::Sente;
        let mut board = Position::empty(me);
        for (s, role) in [
            ("6c", Role::Dragon),
            ("7b", Role::Silver),
            ("7f", Role::Pawn),
            ("9g", Role::Pawn),
            ("8g", Role::Pawn),
            ("7g", Role::King),
            ("6g", Role::Gold),
            ("4g", Role::Pawn),
            ("2g", Role::Pawn),
            ("1g", Role::Pawn),
            ("8h", Role::Bishop),
            ("9i", Role::Lance),
            ("8i", Role::Knight),
            ("7i", Role::Silver),
            ("3i", Role::Silver),
            ("1i", Role::Lance),
        ] {
            board.set(sq(s), Some(Piece { color: me, role }));
        }
        // ▲6三竜の王手の直後の候補（竜の利きの中。8三は 7二の銀が利いているので玉はいない）
        let prev = set(&["7c", "9c", "6b", "5b", "5c", "4c", "5d", "7d", "6d"]);
        let lo = LastOpp {
            prev: prev.clone(),
            board: board.clone(),
            checking_board: Some(board.clone()),
            captured_sq: None,
            my_move: Some((sq("6c"), Some(sq("6a")), false)),
            empty: vec![],
        };
        let step = OppStep {
            my_color: me,
            board: &board,
            checking_board: Some(&board),
            captured_sq: None,
            use_capture: true,
            discover: None,
            my_move: None,
            empty: &[],
            ray: false,
            no_block: &[],
        };
        let before = step.normal(&prev);
        assert!(before.contains(&sq("8b")), "規則 4 の前は 8二が残る: {before:?}");
        let after: std::collections::BTreeSet<Coord> = lo
            .recompute(me, KingCandidatesTight::RULES_ALL, sq("7c"))
            .intersection(&before)
            .copied()
            .collect();
        assert!(!after.contains(&sq("8b")), "8二が落ちていない: {after:?}");
        assert!(after.contains(&sq("9c")), "7三への合駒で受けた 9三の玉は残る: {after:?}");
        assert!(!after.contains(&sq("7c")), "7三は竜の隣");
        // 盤上の駒の反則から埋まったマスを読む（初期局面）
        let t = KingCandidatesTight::latest(me);
        assert_eq!(t.foul_occupied("2h4h"), Some((sq("3h"), false)), "2八飛→4八飛は 3八が埋まっている");
        assert_eq!(t.foul_occupied("8h6f"), None, "7七の自分の歩を飛び越える（候補外）");
        assert_eq!(t.foul_occupied("2h2f"), None, "2七の自分の歩を飛び越える（候補外）");
        assert_eq!(t.foul_occupied("1i1g"), None, "自駒のマスへは動けない（候補外）");
        assert_eq!(t.foul_occupied("2h2g"), None, "1マスの移動は使わない");
        assert_eq!(t.foul_occupied("7g7e"), None, "歩は飛び駒でない");
        assert_eq!(t.foul_occupied("2h2f+"), None, "成れない場所での成りは空きマスでも反則");
    }

    /// 規則 5（2026-12-10 ユーザー指摘）: 打ちの反則で 4四に相手の駒がいると分かった直後に ▲7七角打の王手。
    /// 応手の後で ▲4四馬（2二→4四）が駒を取らずに着地できた = 4四の駒はその応手で動いた。4四の駒が玉でないなら、
    /// その応手は 4四から王手を解消する手のはずだが、5五の玉への合駒の 6六へは 5五（玉）を通り抜けないと届かない。
    /// なので玉は 4四にいて、そこから逃げた
    #[test]
    fn 王手の後で居ると分かっていた駒が動いていたら玉はそのマスにいた() {
        const RULES_V8: u8 = KingCandidatesTight::RULE_CAPTURE
            | KingCandidatesTight::RULE_CHECK
            | KingCandidatesTight::RULE_MOVED
            | KingCandidatesTight::RULE_FOUL_OCC;
        let mine = |n: u32, usi: &str| Observation::MyMove { move_number: n, usi: usi.to_string(), captured: None };
        let theirs = |n: u32| Observation::OpponentMoved { move_number: n, captured_my_piece_at: None };
        let check = || Observation::Check { in_check: Color::Gote };
        let mut log = ObservationLog::default();
        log.record(mine(1, "7g7f"));
        log.record(theirs(2));
        log.record(Observation::MyMove { move_number: 3, usi: "8h2b+".to_string(), captured: Some(Role::Bishop) });
        log.record(theirs(4));
        log.record(mine(5, "1g1f"));
        log.record(theirs(6));
        log.record(mine(7, "9g9f"));
        log.record(theirs(8));
        // 王手を受けていない手番の角打ちが反則 = 4四に相手の駒がいる
        log.record(Observation::MyFoul { move_number: 9, usi: "B*4d".to_string() });
        log.record(mine(9, "B*7g"));
        log.record(check());
        let run = |rules: u16, log: &ObservationLog| {
            let mut t = KingCandidatesTight::with_rules(Color::Sente, rules);
            t.advance(log);
            t.candidates(log, &immobile_opponent_pawns(Color::Sente, log))
        };
        // 王手の時点: 角の利きの 5五・4四（3三は 2二の馬の隣）
        assert_eq!(run(KingCandidatesTight::RULES_ALL, &log), set(&["5e", "4d"]));
        log.record(theirs(10));
        log.record(mine(11, "2b4d"));
        log.record(check());
        let all = run(KingCandidatesTight::RULES_ALL, &log);
        let v8 = run(RULES_V8.into(), &log);
        assert!(v8.contains(&sq("5e")), "規則 1〜4 では残る: {v8:?}");
        assert!(all.is_subset(&v8));
        let around: std::collections::BTreeSet<Coord> =
            set(&["3c", "3d", "3e", "4c", "4e", "5c", "5d", "5e"]);
        assert!(!all.is_empty() && all.is_subset(&around), "4四の玉が逃げた先だけ: {all:?}");
    }

    /// 規則 1〜6（規則 6 だけの効きを見るテスト用。規則 7 は通り抜けたマスを別の理由でも落とす）
    const RULES_1_6: u16 = (KingCandidatesTight::RULE_CAPTURE
        | KingCandidatesTight::RULE_CHECK
        | KingCandidatesTight::RULE_MOVED
        | KingCandidatesTight::RULE_FOUL_OCC
        | KingCandidatesTight::RULE_KNOWN_CHECK
        | KingCandidatesTight::RULE_PASSED) as u16;

    /// 規則 6: 飛び駒が通り抜けたマスには玉はいない（▲4六飛→4二飛成で 4四は空いていた）
    #[test]
    fn 飛び駒が通り抜けたマスに玉はいない() {
        let mine = |n: u32, usi: &str| Observation::MyMove { move_number: n, usi: usi.to_string(), captured: None };
        let theirs = |n: u32| Observation::OpponentMoved { move_number: n, captured_my_piece_at: None };
        let mut log = ObservationLog::default();
        log.record(mine(1, "2g2f"));
        for n in 0..4u32 {
            log.record(theirs(2 + 2 * n));
            log.record(mine(3 + 2 * n, ["9g9f", "9f9e", "1g1f", "1f1e"][n as usize]));
        }
        log.record(theirs(10));
        log.record(mine(11, "2f2e"));
        log.record(theirs(12));
        log.record(mine(13, "2h2f"));
        log.record(theirs(14));
        let run = |rules: u16, log: &ObservationLog| {
            let mut t = KingCandidatesTight::with_rules(Color::Sente, rules);
            t.advance(log);
            t.candidates(log, &Default::default())
        };
        // ▲2六飛→4六飛→4二飛成。4二へ成り込む手は 4五・4四・4三を通り抜ける
        log.record(mine(15, "2f4f"));
        log.record(theirs(16));
        let before = run(RULES_1_6, &log);
        assert!(before.contains(&sq("4d")), "{before:?}");
        log.record(mine(17, "4f4b+"));
        let all = run(RULES_1_6, &log);
        let without = run(RULES_1_6 & !u16::from(KingCandidatesTight::RULE_PASSED), &log);
        // 4五は 4六の飛車の、4三は 4二の竜の隣なので元から候補に無い
        for x in ["4d"] {
            assert!(without.contains(&sq(x)), "規則 6 なしでは {x} が残る: {without:?}");
            assert!(!all.contains(&sq(x)), "{x} は飛車が通り抜けた: {all:?}");
        }
    }

    /// 規則 6 を、候補を盤全体に広げた上で確かめる: 角の斜め・香・王手を受けている手番の飛車の横の動き
    #[test]
    fn 飛び駒の斜め香王手中も通り抜けたマスを落とす() {
        let mine = |n: u32, usi: &str| Observation::MyMove { move_number: n, usi: usi.to_string(), captured: None };
        let theirs = |n: u32| Observation::OpponentMoved { move_number: n, captured_my_piece_at: None };
        // 候補を自駒のいないマス全部にしてから、末尾の自分の手を処理させる
        let after = |prefix: &[Observation], usi: &str, rules: u16| {
            let mut log = ObservationLog::default();
            for e in prefix {
                log.record(e.clone());
            }
            log.record(mine(prefix.len() as u32 + 1, usi));
            // 末尾の自分の手の手前まで処理させる（自分の手は宣言を待って保留される）
            let mut t = KingCandidatesTight::with_rules(Color::Sente, rules);
            t.advance(&log);
            let board = my_only_board(&t.model);
            t.cands = all_squares().into_iter().filter(|&k| board.piece_at(k).is_none()).collect();
            t.known.clear();
            t.candidates(&log, &Default::default())
        };
        // `passed` = 通り抜けたマスのうち、自駒の隣などで元から落ちないもの。落ちるのはちょうどそれだけ
        let check = |without: &std::collections::BTreeSet<Coord>, all: &std::collections::BTreeSet<Coord>, passed: &[&str]| {
            let dropped: std::collections::BTreeSet<Coord> = without.difference(all).copied().collect();
            assert!(all.is_subset(without));
            assert_eq!(dropped, set(passed));
        };
        let no6 = RULES_1_6 & !u16::from(KingCandidatesTight::RULE_PASSED);
        // 角の斜め: ▲7六歩の後の ▲8八角→3三角は 7七・6六・5五・4四を通る（7七は 8九の桂、6六は 6七の歩、4四は 3三の角の
        // 隣で元から落ちる）
        let prefix = [mine(1, "7g7f"), theirs(2)];
        check(&after(&prefix, "8h3c", no6), &after(&prefix, "8h3c", RULES_1_6), &["5e"]);
        // 香: ▲9六歩の後の ▲9九香→9七香は 9八を通る
        let prefix = [mine(1, "9g9f"), theirs(2)];
        check(&after(&prefix, "9i9g", no6), &after(&prefix, "9i9g", RULES_1_6), &["9h"]);
        // 王手を受けている手番: 2筋の歩を伸ばした後、▲2八飛→2五飛は 2七・2六を通る（2六は飛車の隣で元から落ちる）
        let prefix = [
            mine(1, "2g2f"),
            theirs(2),
            mine(3, "2f2e"),
            theirs(4),
            mine(5, "2e2d"),
            theirs(6),
            Observation::Check { in_check: Color::Sente },
        ];
        let (a, b) = (after(&prefix, "2h2e", no6), after(&prefix, "2h2e", RULES_1_6));
        check(&a, &b, &["2g"]);
    }

    /// 規則 7: 飛車が通り抜けたマスには、相手の次の1手の後も玉はいない（玉が動いたのなら玉のほかは動いておらず、
    /// 通り抜けたマスは空のままなので、竜の利きが届いている）
    #[test]
    fn 通り抜けたマスには相手の次の手でも玉は入れない() {
        let mine = |n: u32, usi: &str| Observation::MyMove { move_number: n, usi: usi.to_string(), captured: None };
        let theirs = |n: u32| Observation::OpponentMoved { move_number: n, captured_my_piece_at: None };
        let mut log = ObservationLog::default();
        log.record(mine(1, "2g2f"));
        for n in 0..4u32 {
            log.record(theirs(2 + 2 * n));
            log.record(mine(3 + 2 * n, ["9g9f", "9f9e", "1g1f", "1f1e"][n as usize]));
        }
        for (n, usi) in [(11, "2f2e"), (13, "2h2f"), (15, "2f4f")] {
            log.record(theirs(n - 1));
            log.record(mine(n, usi));
        }
        log.record(theirs(16));
        // ▲4六飛→4二飛成は 4五・4四・4三を通り抜ける。元のマスの 4六も空いた
        log.record(mine(17, "4f4b+"));
        log.record(theirs(18));
        let run = |rules: u16| {
            let mut t = KingCandidatesTight::with_rules(Color::Sente, rules);
            t.advance(&log);
            t.candidates(&log, &Default::default())
        };
        let without = run(RULES_1_6);
        let with = run(RULES_1_6 | KingCandidatesTight::RULE_EMPTY_RAY);
        assert!(with.is_subset(&without));
        assert!(without.contains(&sq("4d")), "規則 7 なしでは隣の候補から 4四へ戻れる: {without:?}");
        for x in ["4d", "4e", "4f"] {
            assert!(!with.contains(&sq(x)), "{x} は竜の利きが通っている: {with:?}");
        }
    }

    /// 規則 7: 隣の飛車に王手された玉は、飛車の線に沿って下がれない（玉が離れたマスを利きが通り抜ける）
    #[test]
    fn 王手の線に沿っては逃げられない() {
        use crate::shogi::Piece;
        let mut board = Position::empty(Color::Sente);
        board.set(sq("5c"), Some(Piece { color: Color::Sente, role: Role::Rook }));
        let step = |ray: bool| OppStep {
            my_color: Color::Sente,
            board: &board,
            checking_board: Some(&board),
            captured_sq: None,
            use_capture: true,
            discover: None,
            my_move: Some((sq("5c"), Some(sq("5h")), false)),
            empty: &[],
            ray,
            no_block: &[],
        };
        // 5二の玉は動くしかない。4三・6三は飛車の隣。5一は飛車の線の先
        assert_eq!(step(false).normal(&set(&["5b"])), set(&["4a", "5a", "6a", "4b", "6b"]));
        assert_eq!(step(true).normal(&set(&["5b"])), set(&["4a", "6a", "4b", "6b"]));
        // 離れた飛車（5六）の王手: 5三の玉は 5二へも 5四へも動けない（王手駒が1枚なので、間の 5五・5四は空）
        let mut far = Position::empty(Color::Sente);
        far.set(sq("5f"), Some(Piece { color: Color::Sente, role: Role::Rook }));
        let st = OppStep {
            board: &far,
            checking_board: Some(&far),
            my_move: Some((sq("5f"), Some(sq("5i")), false)),
            ray: true,
            ..step(true)
        };
        assert_eq!(
            st.king_moves(&set(&["5c"]), |_| true),
            set(&["4b", "6b", "4c", "6c", "4d", "6d"])
        );
    }

    /// 規則 8: 歩打ちの反則は、打ち歩詰めがありえないときだけ打ち先に相手の駒がいる証拠にする
    #[test]
    fn 歩打ちの反則も打ち歩詰めでなければ駒がいる証拠にする() {
        let mine = |n: u32, usi: &str, captured: Option<Role>| Observation::MyMove {
            move_number: n,
            usi: usi.to_string(),
            captured,
        };
        let theirs = |n: u32, x: Option<&str>| Observation::OpponentMoved {
            move_number: n,
            captured_my_piece_at: x.map(str::to_string),
        };
        // ▲7六歩 △？ ▲3三角成（歩を取る）△7六の歩を取る。7筋に自分の歩が無くなり、歩を1枚持っている
        // `extra` は反則の前に1手ずつ挟む（相手の手が1つ増えて、玉の候補が1マス広がる）
        let run = |foul: &str, extra: bool, rules: u16| {
            let mut log = ObservationLog::default();
            log.record(mine(1, "7g7f", None));
            log.record(theirs(2, None));
            log.record(mine(3, "8h3c+", Some(Role::Pawn)));
            log.record(theirs(4, Some("7f")));
            let mut n = 5;
            if extra {
                log.record(mine(n, "1g1f", None));
                log.record(theirs(n + 1, None));
                n += 2;
            }
            log.record(Observation::MyFoul { move_number: n, usi: foul.to_string() });
            log.record(mine(n, "9g9f", None));
            log.record(theirs(n + 1, None));
            // 反則になったマスへ、今度は打てた: そこにいた駒は直前の相手の手で動いた（＝その手で玉は動いていない）
            log.record(mine(n + 2, foul, None));
            let mut t = KingCandidatesTight::with_rules(Color::Sente, rules);
            t.advance(&log);
            t.candidates(&log, &Default::default())
        };
        let with8 = RULES_1_6 | KingCandidatesTight::RULE_PAWN_FOUL;
        // ▲7五歩打の反則: 1つ前の 7四に玉は届いていないので打ち歩詰めではない → 7五に相手の駒がいた
        let (a, b) = (run("P*7e", false, RULES_1_6), run("P*7e", false, with8));
        assert!(b.is_subset(&a) && b.len() < a.len(), "規則 8 で絞れる: {a:?} → {b:?}");
        // △4手目は離れたマスの駒取りなので、どちらでも玉は動いていない。差が出るのは△6手目
        assert!(a.contains(&sq("5c")) && !b.contains(&sq("5c")), "△6手目で玉は動いていない: {b:?}");
        // ▲7四歩打の反則も、1つ前の 7三に玉が届いていないうちは同じ
        let (a, b) = (run("P*7d", false, RULES_1_6), run("P*7d", false, with8));
        assert!(b.len() < a.len(), "{a:?} → {b:?}");
        // 相手がもう1手指していると 7三は玉の候補（5一→6二→7三）なので、打ち歩詰めかもしれない → 証拠にしない
        assert_eq!(run("P*7d", true, RULES_1_6), run("P*7d", true, with8));
        // 二歩（5筋には自分の歩がいる）の反則は証拠にしない
        assert_eq!(run("P*5e", false, RULES_1_6), run("P*5e", false, with8));
    }

    /// 規則 9: 王手駒との間を通り抜けられたら合駒は無かったので、その玉は動いていた
    #[test]
    fn 合駒が無かったと分かれば玉は動いていた() {
        use crate::shogi::Piece;
        let me = Color::Sente;
        let mut board = Position::empty(me);
        board.set(sq("5f"), Some(Piece { color: me, role: Role::Rook }));
        // ▲5六飛の王手の直後の候補が 5三・5二。相手が応じた後、▲5四飛（5五を通り、駒を取らずに着地）が受理された
        let prev = set(&["5c", "5b"]);
        let lo = LastOpp {
            prev: prev.clone(),
            board: board.clone(),
            checking_board: Some(board.clone()),
            captured_sq: None,
            my_move: Some((sq("5f"), Some(sq("5i")), false)),
            empty: vec![],
        };
        let rules = KingCandidatesTight::RULES_ALL;
        assert!(lo.step(me, rules, &[]).normal(&prev).contains(&sq("5c")), "規則 9 の前は 5三が残る");
        let after = lo.recompute_no_block(me, rules, &[sq("5e"), sq("5d")]);
        // 5三の玉は合駒が無かったので動いた（線に沿っては動けない）。5二の玉は 5三への合駒で受けたかもしれない
        assert_eq!(after, set(&["5b", "4a", "6a", "4b", "6b", "4c", "6c", "4d", "6d"]));
        // 王手駒を取られていたら絞らない（その後の飛車の手は別の話なので、ここでは判定だけを見る）
        let taken = LastOpp { captured_sq: Some(sq("5f")), ..lo.clone() };
        assert!(taken.step(me, rules, &[sq("5e"), sq("5d")]).stay(&prev).contains(&sq("5c")));
    }

    /// 規則 5 ②の判定（`resolvable_from`）を決まった盤で: 王手駒を取る応手・合駒・開き王手・両王手
    #[test]
    fn 王手を解消できる駒のマスだけ残す() {
        use crate::shogi::Piece;
        let me = Color::Sente;
        let mine = |role| Some(Piece { color: me, role });
        // ▲7七角打の王手、玉 5五
        let mut cb = Position::empty(me);
        cb.set(sq("5i"), mine(Role::King));
        cb.set(sq("7g"), mine(Role::Bishop));
        let drop = (sq("7g"), None, false);
        let ok = |captured: Option<&str>, s: &str, k: &str| resolvable_from(&cb, me, drop, captured.map(sq), sq(s))(sq(k));
        assert!(ok(None, "8f", "5e"), "8六の駒は 6六へ合駒できる（7六を通る）");
        assert!(ok(Some("7g"), "8f", "5e"), "8六の駒は 7七の角を取れる");
        assert!(!ok(Some("7g"), "9h", "5e"), "9八から 7七へは1手で届かない");
        assert!(!ok(None, "9h", "5e"), "9八から 6六へは1手で届かない");
        assert!(!ok(None, "4d", "5e"), "4四から 6六へは玉の 5五を通り抜けないと届かない");
        assert!(!ok(None, "4d", "4d"), "そのマスの駒が玉の場合はこの判定の外");
        assert!(ok(None, "6c", "5e"), "6三から 6六へは筋を下りて届く");
        assert!(ok(None, "7d", "5e"), "7四から 6六へは桂の跳び（向きは両方数える）");
        // 開き王手: 5六の駒が 4七へ動いて 5八の飛車の筋が開いた。玉 5三
        let mut cb = Position::empty(me);
        cb.set(sq("5i"), mine(Role::King));
        cb.set(sq("5h"), mine(Role::Rook));
        cb.set(sq("4g"), mine(Role::Silver));
        let discover = (sq("4g"), Some(sq("5f")), false);
        let ok = |s: &str, k: &str| resolvable_from(&cb, me, discover, None, sq(s))(sq(k));
        assert!(ok("4d", "5c"), "4四から 5四へ合駒できる");
        assert!(!ok("2i", "5c"), "2九からは 4七の銀に遮られて筋へ届かない");
        // 両王手（角 7七・飛 5八、玉 5五）: どちらか1つを解消できれば残す（真の応手を落とさない弱めの条件）
        let mut cb = Position::empty(me);
        cb.set(sq("5i"), mine(Role::King));
        cb.set(sq("5h"), mine(Role::Rook));
        cb.set(sq("7g"), mine(Role::Bishop));
        let ok = |s: &str| resolvable_from(&cb, me, (sq("7g"), None, false), None, sq(s))(sq("5e"));
        assert!(ok("4f"), "4六から 5六（飛の筋）へ届く");
        assert!(!ok("1a"), "1一からはどちらの筋へも届かない");
    }

    /// 規則 5 ①: いまも確かにいる相手の駒は王手の利きを遮る。打ちの反則で 5二が埋まっていると分かった直後の
    /// ▲7四角打の王手では、5二の向こうの 4一には利きが届かない
    #[test]
    fn 居ると分かっている駒は王手の利きを遮る() {
        let mine = |n: u32, usi: &str| Observation::MyMove { move_number: n, usi: usi.to_string(), captured: None };
        let theirs = |n: u32| Observation::OpponentMoved { move_number: n, captured_my_piece_at: None };
        let mut log = ObservationLog::default();
        log.record(mine(1, "7g7f"));
        log.record(theirs(2));
        log.record(Observation::MyMove { move_number: 3, usi: "8h2b+".to_string(), captured: Some(Role::Bishop) });
        log.record(theirs(4));
        log.record(Observation::MyFoul { move_number: 5, usi: "B*5b".to_string() });
        log.record(mine(5, "B*7d"));
        log.record(Observation::Check { in_check: Color::Gote });
        let run = |rules: u16| {
            let mut t = KingCandidatesTight::with_rules(Color::Sente, rules);
            t.advance(&log);
            t.candidates(&log, &Default::default())
        };
        let base = run(KingCandidatesTight::RULES_ALL & !u16::from(KingCandidatesTight::RULE_KNOWN_CHECK));
        let all = run(KingCandidatesTight::RULES_ALL);
        assert!(base.contains(&sq("4a")), "規則 5 なしでは 4一が残る: {base:?}");
        assert!(!all.contains(&sq("4a")) && all.contains(&sq("5b")), "{all:?}");
    }

    /// 規則 4 の健全性: 自玉の筋で最初の自駒が筋から外れる移動の反則は、ピンが原因かもしれないので使わない
    #[test]
    fn ピンされうる駒の反則は埋まった証拠にしない() {
        let mine = |n: u32, usi: &str| Observation::MyMove { move_number: n, usi: usi.to_string(), captured: None };
        let theirs = |n: u32| Observation::OpponentMoved { move_number: n, captured_my_piece_at: None };
        let mut log = ObservationLog::default();
        // ▲7六歩 △(?) ▲5八飛 △(?) ▲5六歩 △(?)。5九玉の筋の最初の自駒は 5八飛
        log.record(mine(1, "7g7f"));
        log.record(theirs(2));
        log.record(mine(3, "2h5h"));
        log.record(theirs(4));
        let mut t = KingCandidatesTight::latest(Color::Sente);
        t.advance(&log);
        assert_eq!(t.foul_occupied("5h3h"), None, "5八飛は 5九玉の筋の最初の自駒で、横の移動はピンでも反則になる");
        assert_eq!(t.foul_occupied("5h5f"), None, "5七の自分の歩を飛び越える（候補外）");
        log.record(mine(5, "5g5f"));
        log.record(theirs(6));
        let mut t = KingCandidatesTight::latest(Color::Sente);
        t.advance(&log);
        assert_eq!(t.foul_occupied("5h5f"), None, "自駒のマスへは動けない");
        assert_eq!(t.foul_occupied("5h7h"), None, "筋から外れる移動");
    }

    /// 規則 3 の健全性: 持っていない駒の打ちは空きマスでも反則になるので、「駒がいる」証拠にしない。
    /// 証拠にすると、後でそのマスへ進めたときに玉が動いていないことにされ、真の玉（3b）を落とす（codex の反例）
    #[test]
    fn 持っていない駒の打ちの反則は駒がいる証拠にしない() {
        let mine = |n: u32, usi: &str| Observation::MyMove {
            move_number: n,
            usi: usi.to_string(),
            captured: None,
        };
        let theirs = |n: u32| Observation::OpponentMoved {
            move_number: n,
            captured_my_piece_at: None,
        };
        // ▲2六歩 △4一玉 ▲2五金打（金を持っていない反則）▲7六歩 △3二玉 ▲2五歩
        let build = |with_foul: bool| {
            let mut log = ObservationLog::default();
            log.record(mine(1, "2g2f"));
            log.record(theirs(2));
            if with_foul {
                log.record(Observation::MyFoul {
                    move_number: 3,
                    usi: "G*2e".to_string(),
                });
            }
            log.record(mine(3, "7g7f"));
            log.record(theirs(4));
            log.record(mine(5, "2f2e"));
            log
        };
        let tight = opp_king_candidates_tight(Color::Sente, &build(true));
        assert!(tight.contains(&sq("3b")), "真の玉 3b が候補{}件に無い", tight.len());
        // 反則が無かったときと同じ候補になる（反則から何も推論しない）
        assert_eq!(tight, opp_king_candidates_tight(Color::Sente, &build(false)));
    }

    /// 規則 3 で居場所が分かった相手の駒（テスト側が真実から追う。数えるだけで、判定は本体に任せる）
    struct Tracked {
        sq: Coord,
        /// 分かった時点でそのマスにいたのが玉
        was_king: bool,
        /// 分かった時点までの相手の着手数
        opp_moves_at: u32,
    }

    /// **健全性（ランダム対局）**: 審判に流したランダム対局の全試行の後で、両視点とも真の玉を落とさず、元の版
    /// より広くならない。人工の入力では試していない次の場面が実際に起きたことも数えて確かめる:
    ///
    /// - 規則 3 で居場所が分かった駒が玉だった（玉が取った・打ちの反則の打ち先が玉）うえで、そのマスが後で空と分かった
    /// - 居場所が分かってから空と分かるまでに、相手の手が2手以上挟まった
    /// - 玉が駒を取った手が開き王手にもなった（規則 1 と規則 2 が同じ手に掛かる）
    /// - 持っていない駒を打って反則した（規則 3 の証拠にしてはいけない）
    ///
    /// 局数と seed は env で増やせる:
    /// `DEDUCE_KING_FUZZ_GAMES=5000 DEDUCE_KING_FUZZ_SEED=1 cargo test --release --lib ランダム対局で締めた`
    #[test]
    fn ランダム対局で締めた敵玉候補は真実を落とさない() {
        use crate::deduce::{ImmobilePawns, KingCandidates};
        use crate::referee::{Referee, StepResult};
        use rand::{Rng, SeedableRng, rngs::StdRng};

        let games: u32 = std::env::var("DEDUCE_KING_FUZZ_GAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(150);
        let seed: u64 = std::env::var("DEDUCE_KING_FUZZ_SEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20261122);
        let mut rng = StdRng::seed_from_u64(seed);
        let colors = [Color::Sente, Color::Gote];
        let drop_roles = [Role::Lance, Role::Knight, Role::Silver, Role::Gold, Role::Bishop, Role::Rook];
        let (mut checked, mut narrower) = (0usize, 0usize);
        let (mut king_known_resolved, mut multi_resolved, mut king_capture_check, mut no_hand_fouls) = (0, 0, 0, 0);

        for game in 0..games {
            let mut referee = Referee::new();
            let mut tight = colors.map(KingCandidatesTight::new);
            let mut old = colors.map(KingCandidates::new);
            let mut locked = colors.map(ImmobilePawns::new);
            let mut tracked: [Vec<Tracked>; 2] = [vec![], vec![]];
            let mut opp_moves = [0u32; 2];
            let mut step_no = 0u32;
            while referee.ended().is_none() {
                let side = referee.to_move();
                let s = side_idx(side);
                let pos = referee.position().clone();
                let legal = pos.legal_moves();
                let gives_check = |mv: &ShogiMove| {
                    let mut p = pos.clone();
                    p.play_unchecked(mv);
                    p.in_check(p.turn())
                };
                let is_capture = |mv: &ShogiMove| match mv {
                    ShogiMove::Board { to, .. } => pos.piece_at(*to).is_some(),
                    ShogiMove::Drop { .. } => false,
                };
                let is_king = |mv: &ShogiMove| match mv {
                    ShogiMove::Board { from, .. } => pos.piece_at(*from).is_some_and(|p| p.role == Role::King),
                    ShogiMove::Drop { .. } => false,
                };
                let pick = |v: Vec<&ShogiMove>, rng: &mut StdRng| {
                    (!v.is_empty()).then(|| v[rng.random_range(0..v.len())].to_usi())
                };
                let empty_or_theirs: Vec<Coord> = all_squares()
                    .into_iter()
                    .filter(|&c| pos.piece_at(c).is_none_or(|p| p.color != side))
                    .collect();
                let random_drop = |role: Role, rng: &mut StdRng| {
                    let to = empty_or_theirs[rng.random_range(0..empty_or_theirs.len())];
                    crate::board::make_usi_drop(role, to)
                };
                let held: Vec<Role> = drop_roles.iter().copied().filter(|&r| pos.hand_count(side, r) > 0).collect();
                let not_held: Vec<Role> = drop_roles.iter().copied().filter(|&r| pos.hand_count(side, r) == 0).collect();
                let r: f64 = rng.random();
                let usi = if r < 0.03 && !not_held.is_empty() {
                    // 持っていない駒の打ち（必ず反則）
                    random_drop(not_held[rng.random_range(0..not_held.len())], &mut rng)
                } else if r < 0.15 && !held.is_empty() {
                    // 持っている駒を、相手の駒がいるかもしれないマスへ打つ（規則 3 の証拠が立つ）
                    random_drop(held[rng.random_range(0..held.len())], &mut rng)
                } else {
                    None
                };
                let usi = usi
                    .or_else(|| {
                        let kcc: Vec<&ShogiMove> =
                            legal.iter().filter(|m| is_king(m) && is_capture(m) && gives_check(m)).collect();
                        pick(kcc, &mut rng)
                    })
                    .or_else(|| {
                        if rng.random_bool(0.3) {
                            pick(legal.iter().filter(|m| gives_check(m)).collect(), &mut rng)
                        } else {
                            None
                        }
                    })
                    .or_else(|| {
                        if rng.random_bool(0.3) {
                            pick(legal.iter().filter(|m| is_capture(m)).collect(), &mut rng)
                        } else {
                            None
                        }
                    })
                    .or_else(|| pick(legal.iter().collect(), &mut rng));
                let Some(usi) = usi else { break };

                // 真実から、規則 3 の証拠と場面を数える（観測者 = 指した側 s / 相手側 o）
                let o = side_idx(side.other());
                let mv = crate::shogi::parse_usi(&usi).expect("usi");
                let was_in_check = pos.in_check(side);
                let result = referee.step(&usi, 0);
                let accepted = match result {
                    StepResult::Accepted => true,
                    StepResult::Foul => false,
                    StepResult::Ended { move_accepted, .. } => move_accepted,
                };
                match (&mv, accepted) {
                    (ShogiMove::Drop { role, to }, false) => {
                        if pos.hand_count(side, *role) == 0 {
                            no_hand_fouls += 1;
                        } else if *role != Role::Pawn
                            && !was_in_check
                            && !crate::board::dead_end_rank(*role, to.rank, side)
                        {
                            let p = pos.piece_at(*to).expect("持ち駒の打ちの反則は相手の駒のマス");
                            assert_ne!(p.color, side);
                            tracked[s].retain(|t| t.sq != *to);
                            tracked[s].push(Tracked {
                                sq: *to,
                                was_king: p.role == Role::King,
                                opp_moves_at: opp_moves[s],
                            });
                        }
                    }
                    (_, true) => {
                        opp_moves[o] += 1;
                        let (to, from) = match mv {
                            ShogiMove::Board { from, to, .. } => (to, Some(from)),
                            ShogiMove::Drop { to, .. } => (to, None),
                        };
                        let captured = is_capture(&mv);
                        if is_king(&mv) && captured && referee.position().in_check(side.other()) {
                            king_capture_check += 1;
                        }
                        // 指した側: 着地・通り抜けで空と分かった
                        tracked[s].retain(|t| {
                            let landed = t.sq == to;
                            if !(landed || from.is_some_and(|f| between(f, to, t.sq))) {
                                return true;
                            }
                            if !(landed && captured) {
                                king_known_resolved += t.was_king as usize;
                                multi_resolved += (opp_moves[s] - t.opp_moves_at >= 2) as usize;
                            }
                            false
                        });
                        // 相手側: 取った駒は取ったマスにいる
                        if captured {
                            tracked[o].retain(|t| t.sq != to);
                            tracked[o].push(Tracked {
                                sq: to,
                                was_king: is_king(&mv),
                                opp_moves_at: opp_moves[o],
                            });
                        }
                    }
                    _ => {}
                }

                step_no += 1;
                for me in colors {
                    let i = side_idx(me);
                    let log = referee.log(me);
                    tight[i].advance(log);
                    old[i].advance(log);
                    locked[i].advance(log);
                    let lk = locked[i].result();
                    let t = tight[i].candidates(log, &lk);
                    let ol = old[i].candidates(log, &lk);
                    let truth = referee.position().king_square(me.other()).expect("玉");
                    assert!(
                        t.contains(&truth),
                        "seed={seed} 局{game} 試行{step_no} {me:?}視点: 真の玉 {} が候補{}件に無い（直前 {usi}）",
                        make_usi_square(truth),
                        t.len()
                    );
                    assert!(t.is_subset(&ol), "seed={seed} 局{game} 試行{step_no} {me:?}視点: 元の版より広い");
                    narrower += (t.len() < ol.len()) as usize;
                    checked += 1;
                    if step_no % 16 == 0 {
                        assert_eq!(
                            opp_king_candidates_tight(me, log),
                            t,
                            "seed={seed} 局{game} 試行{step_no} {me:?}視点: 続きだけ食わせた結果"
                        );
                    }
                }
            }
        }
        println!(
            "検査 {checked} / 元の版より絞れた {narrower} / 居場所が分かった玉が去った {king_known_resolved} / \
             2手以上挟んで空と分かった {multi_resolved} / 玉が取って開き王手 {king_capture_check} / \
             持っていない駒の打ちの反則 {no_hand_fouls}"
        );
        assert!(narrower > checked / 10, "絞れた局面が少なすぎる: {narrower}/{checked}");
        assert!(king_known_resolved > 0, "居場所が分かった駒が玉だった場面が無い");
        assert!(multi_resolved > 0, "2手以上挟んだ場面が無い");
        assert!(king_capture_check > 0, "玉が取って開き王手の場面が無い");
        assert!(no_hand_fouls > 0, "持っていない駒の打ちの反則が無い");
    }

    /// **健全性（規則 4・5、ランダム対局）**: 飛び駒の2マスの移動（遮られていれば反則）と打ちを混ぜたランダム対局で、
    /// 全規則の候補が両視点とも真の玉を落とさず、規則 1〜3 の候補より広くならない。規則 4 で絞れた局面があることも数える。
    /// `DEDUCE_KING_FUZZ_GAMES=5000 DEDUCE_KING_FUZZ_SEED=1 cargo test --release --lib 規則4はランダム対局で`
    #[test]
    fn 規則4はランダム対局で真実を落とさない() {
        use crate::referee::Referee;
        use rand::{Rng, SeedableRng, rngs::StdRng};

        let games: u32 = std::env::var("DEDUCE_KING_FUZZ_GAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(150);
        let seed: u64 = std::env::var("DEDUCE_KING_FUZZ_SEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20261130);
        let mut rng = StdRng::seed_from_u64(seed);
        let colors = [Color::Sente, Color::Gote];
        // 歩も打つ（規則 8。二歩・打ち歩詰め・行き所のない段の反則も混ざる）
        let drop_roles = [Role::Pawn, Role::Pawn, Role::Lance, Role::Knight, Role::Silver, Role::Gold, Role::Bishop, Role::Rook];
        let (mut checked, mut narrower, mut slider_fouls, mut promote_fouls) = (0usize, 0usize, 0usize, 0usize);
        let (mut narrower5, mut narrower6) = (0usize, 0usize);
        let (mut narrower7, mut narrower8, mut narrower9, mut pawn_fouls) = (0usize, 0usize, 0usize, 0usize);
        let rules6 = u16::from(
            KingCandidatesTight::RULE_CAPTURE
                | KingCandidatesTight::RULE_CHECK
                | KingCandidatesTight::RULE_MOVED
                | KingCandidatesTight::RULE_FOUL_OCC
                | KingCandidatesTight::RULE_KNOWN_CHECK
                | KingCandidatesTight::RULE_PASSED,
        );
        let rules4 = KingCandidatesTight::RULE_CAPTURE
            | KingCandidatesTight::RULE_CHECK
            | KingCandidatesTight::RULE_MOVED
            | KingCandidatesTight::RULE_FOUL_OCC;
        for game in 0..games {
            let mut referee = Referee::new();
            let mut all = colors.map(KingCandidatesTight::latest);
            let mut upto4 = colors.map(|c| KingCandidatesTight::with_rules(c, rules4));
            let mut upto5 = colors.map(|c| KingCandidatesTight::with_rules(c, rules4 | KingCandidatesTight::RULE_KNOWN_CHECK));
            let mut upto6 = colors.map(|c| KingCandidatesTight::with_rules(c, rules6));
            let mut upto7 = colors.map(|c| KingCandidatesTight::with_rules(c, rules6 | KingCandidatesTight::RULE_EMPTY_RAY));
            let mut upto8 = colors.map(|c| {
                KingCandidatesTight::with_rules(c, rules6 | KingCandidatesTight::RULE_EMPTY_RAY | KingCandidatesTight::RULE_PAWN_FOUL)
            });
            let mut base = colors.map(KingCandidatesTight::new);
            let mut locked = colors.map(ImmobilePawnsAlias::new);
            let mut step_no = 0u32;
            while referee.ended().is_none() && step_no < 600 {
                let side = referee.to_move();
                let pos = referee.position().clone();
                let legal = pos.legal_moves();
                let gives_check = |mv: &ShogiMove| {
                    let mut p = pos.clone();
                    p.play_unchecked(mv);
                    p.in_check(p.turn())
                };
                let pick = |v: Vec<&ShogiMove>, rng: &mut StdRng| {
                    (!v.is_empty()).then(|| v[rng.random_range(0..v.len())].to_usi())
                };
                // 自分の飛び駒の2マスの直線移動（行き先が自駒でないもの。遮られていれば反則）
                let sliders: Vec<String> = pos
                    .pieces()
                    .filter(|(_, p)| {
                        p.color == side && matches!(p.role, Role::Rook | Role::Dragon | Role::Bishop | Role::Horse | Role::Lance)
                    })
                    .flat_map(|(from, p)| {
                        let pos = &pos;
                        (-1..=1i8)
                            .flat_map(|a| (-1..=1i8).map(move |b| (a, b)))
                            .filter(|&d| d != (0, 0))
                            .flat_map(move |d| {
                                let to = Coord { file: from.file + 2 * d.0, rank: from.rank + 2 * d.1 };
                                let orth = d.0 == 0 || d.1 == 0;
                                let fwd = if side == Color::Sente { -1 } else { 1 };
                                let ok = match p.role {
                                    Role::Rook | Role::Dragon => orth,
                                    Role::Bishop | Role::Horse => !orth,
                                    _ => d == (0, fwd),
                                };
                                let ok = ok && on_board(to) && pos.piece_at(to).is_none_or(|q| q.color != side);
                                // 成りと不成の両方を混ぜる。成れない成り（竜・馬・敵陣の外）と香の行き所のない不成は
                                // 間のマスが空でも反則になるので、`foul_occupied` がそれを根拠にしないことを踏む
                                [false, true]
                                    .into_iter()
                                    .filter(move |_| ok)
                                    .map(move |promote| crate::board::make_usi_move(from, to, promote))
                            })
                    })
                    .collect();
                let held: Vec<Role> = drop_roles.iter().copied().filter(|&r| pos.hand_count(side, r) > 0).collect();
                let r: f64 = rng.random();
                let usi = if r < 0.25 && !sliders.is_empty() {
                    Some(sliders[rng.random_range(0..sliders.len())].clone())
                } else if r < 0.35 && !held.is_empty() {
                    let empty_or_theirs: Vec<Coord> = all_squares()
                        .into_iter()
                        .filter(|&c| pos.piece_at(c).is_none_or(|p| p.color != side))
                        .collect();
                    let to = empty_or_theirs[rng.random_range(0..empty_or_theirs.len())];
                    crate::board::make_usi_drop(held[rng.random_range(0..held.len())], to)
                } else {
                    None
                };
                let usi = usi
                    .or_else(|| {
                        if rng.random_bool(0.4) {
                            pick(legal.iter().filter(|m| gives_check(m)).collect(), &mut rng)
                        } else {
                            None
                        }
                    })
                    .or_else(|| pick(legal.iter().collect(), &mut rng));
                let Some(usi) = usi else { break };
                let fouls_before = referee.log(side).events().len();
                referee.step(&usi, 0);
                if sliders.contains(&usi)
                    && matches!(referee.log(side).events().get(fouls_before), Some(Observation::MyFoul { .. }))
                {
                    slider_fouls += 1;
                    promote_fouls += usi.ends_with('+') as usize;
                }
                if usi.starts_with("P*")
                    && matches!(referee.log(side).events().get(fouls_before), Some(Observation::MyFoul { .. }))
                {
                    pawn_fouls += 1;
                }
                step_no += 1;
                for me in colors {
                    let i = side_idx(me);
                    let log = referee.log(me);
                    all[i].advance(log);
                    base[i].advance(log);
                    locked[i].advance(log);
                    let lk = locked[i].result();
                    let a = all[i].candidates(log, &lk);
                    let b = base[i].candidates(log, &lk);
                    upto4[i].advance(log);
                    let c4 = upto4[i].candidates(log, &lk);
                    assert!(a.is_subset(&c4), "seed={seed} 局{game} 試行{step_no} {me:?}視点: 規則 1〜4 より広い");
                    upto5[i].advance(log);
                    let c5 = upto5[i].candidates(log, &lk);
                    assert!(c5.is_subset(&c4) && a.is_subset(&c5));
                    narrower5 += (c5.len() < c4.len()) as usize;
                    upto6[i].advance(log);
                    let c6 = upto6[i].candidates(log, &lk);
                    upto7[i].advance(log);
                    let c7 = upto7[i].candidates(log, &lk);
                    upto8[i].advance(log);
                    let c8 = upto8[i].candidates(log, &lk);
                    assert!(c6.is_subset(&c5), "seed={seed} 局{game} 試行{step_no} {me:?}視点: 規則 1〜5 より広い");
                    assert!(c7.is_subset(&c6), "seed={seed} 局{game} 試行{step_no} {me:?}視点: 規則 1〜6 より広い");
                    assert!(c8.is_subset(&c7), "seed={seed} 局{game} 試行{step_no} {me:?}視点: 規則 1〜7 より広い");
                    assert!(a.is_subset(&c8), "seed={seed} 局{game} 試行{step_no} {me:?}視点: 規則 1〜8 より広い");
                    narrower6 += (c6.len() < c5.len()) as usize;
                    narrower7 += (c7.len() < c6.len()) as usize;
                    narrower8 += (c8.len() < c7.len()) as usize;
                    narrower9 += (a.len() < c8.len()) as usize;
                    for (name, c) in [("1〜7", &c7), ("1〜8", &c8)] {
                        let truth = referee.position().king_square(me.other()).expect("玉");
                        assert!(c.contains(&truth), "seed={seed} 局{game} 試行{step_no} {me:?}視点: 規則 {name} が真の玉を落とした（直前 {usi}）");
                    }
                    let truth = referee.position().king_square(me.other()).expect("玉");
                    assert!(
                        a.contains(&truth),
                        "seed={seed} 局{game} 試行{step_no} {me:?}視点: 真の玉 {} が候補{}件に無い（直前 {usi}）",
                        make_usi_square(truth),
                        a.len()
                    );
                    assert!(a.is_subset(&b), "seed={seed} 局{game} 試行{step_no} {me:?}視点: 規則 1〜3 より広い");
                    narrower += (a.len() < b.len()) as usize;
                    checked += 1;
                }
            }
        }
        println!(
            "検査 {checked} / 規則 4〜9 で絞れた {narrower}（規則 5 で {narrower5}・規則 6 で {narrower6}・規則 7 で {narrower7}・\
             規則 8 で {narrower8}・規則 9 で {narrower9}） / 飛び駒の2マスの反則 {slider_fouls}（うち成りの指定 {promote_fouls}） / \
             歩打ちの反則 {pawn_fouls}"
        );
        assert!(narrower5 > 0, "規則 5 で一度も絞れていない");
        assert!(narrower6 > 0, "規則 6 で一度も絞れていない");
        assert!(narrower7 > 0, "規則 7 で一度も絞れていない");
        // 規則 8 はランダム対局ではほぼ発火しない（候補が広く、打ち先の1つ前が候補から外れない）。
        // 決まった盤のテスト（`歩打ちの反則も打ち歩詰めでなければ駒がいる証拠にする`）と対局記録で確かめる
        let _ = narrower8;
        assert!(narrower9 > 0, "規則 9 で一度も絞れていない");
        assert!(pawn_fouls > 0, "歩打ちの反則が起きていない");
        assert!(slider_fouls > 0, "飛び駒の反則が起きていない");
        assert!(promote_fouls > 0, "成りを指定した飛び駒の反則が起きていない");
        assert!(narrower > 0, "規則 4 で一度も絞れていない");
    }

    /// **健全性（規則 4・5、対局記録）**: 記録の真実を再生し、全決定点（反則を食った後）の両視点で、全規則の候補が
    /// 真の玉を落とさないこと・規則 1〜3 より広くならないことを確かめ、規則 4 で絞れた決定点を数える。
    /// `KING_RECORDS=<dir> cargo test --release --lib 規則4は対局記録で -- --ignored --nocapture`（既定は records/）
    #[test]
    #[ignore]
    fn 規則4は対局記録で真実を落とさない() {
        let dir = std::env::var("KING_RECORDS").unwrap_or_else(|_| "records".into());
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .expect("記録のディレクトリ")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
            .collect();
        files.sort();
        let (mut games, mut checked, mut narrower, mut removed) = (0usize, 0usize, 0usize, 0usize);
        let (mut narrower5, mut removed5) = (0usize, 0usize);
        // 規則 7・8・9 を順に足したときの（絞れた決定点, 落としたマス）と、候補が9マス以下の決定点
        let mut steps = [(0usize, 0usize); 4];
        let mut small = [0usize; 5];
        let rules6 = u16::from(
            KingCandidatesTight::RULE_CAPTURE
                | KingCandidatesTight::RULE_CHECK
                | KingCandidatesTight::RULE_MOVED
                | KingCandidatesTight::RULE_FOUL_OCC
                | KingCandidatesTight::RULE_KNOWN_CHECK
                | KingCandidatesTight::RULE_PASSED,
        );
        let ladder = [
            rules6,
            rules6 | KingCandidatesTight::RULE_EMPTY_RAY,
            rules6 | KingCandidatesTight::RULE_EMPTY_RAY | KingCandidatesTight::RULE_PAWN_FOUL,
            KingCandidatesTight::RULES_ALL,
        ];
        let rules4 = KingCandidatesTight::RULE_CAPTURE
            | KingCandidatesTight::RULE_CHECK
            | KingCandidatesTight::RULE_MOVED
            | KingCandidatesTight::RULE_FOUL_OCC;
        let mut time = [std::time::Duration::ZERO; 2];
        // 候補のマス数の合計: 規則 1〜3 / 規則 1〜9 / 規則 1〜9 に「相手の各手で玉が動いたか」の真実を足したもの（上限の目安）
        let mut total = [0usize; 3];
        let mut small_oracle = 0usize;
        for path in &files {
            let Some(end) = crate::truth_replay::load_end(&path.to_string_lossy()) else { continue };
            games += 1;
            // 視点ごとの、相手の各手で玉が動いたか
            let mut king_moved: [Vec<bool>; 2] = [vec![], vec![]];
            {
                let mut pos = Position::initial();
                for m in &end.moves {
                    let Some(mv) = crate::shogi::parse_usi(&m.usi) else { break };
                    let is_king = match &mv {
                        ShogiMove::Board { from, .. } => pos.piece_at(*from).is_some_and(|p| p.role == Role::King),
                        ShogiMove::Drop { .. } => false,
                    };
                    king_moved[side_idx(pos.turn().other())].push(is_king);
                    pos.play_unchecked(&mv);
                }
            }
            let king_moved = king_moved.map(std::rc::Rc::new);
            crate::truth_replay::for_each_decision_full(&end, |d| {
                for me in [Color::Sente, Color::Gote] {
                    let log = &d.logs[side_idx(me)];
                    let lk = immobile_opponent_pawns(me, log);
                    let t0 = std::time::Instant::now();
                    let mut a = KingCandidatesTight::latest(me);
                    a.advance(log);
                    let a = a.candidates(log, &lk);
                    let t1 = std::time::Instant::now();
                    let mut b = KingCandidatesTight::new(me);
                    b.advance(log);
                    let b = b.candidates(log, &lk);
                    time[0] += t1 - t0;
                    time[1] += t1.elapsed();
                    let truth = d.pos.king_square(me.other()).expect("玉");
                    assert!(a.contains(&truth), "{} 決定点{} {me:?}視点: 真の玉を落とした", path.display(), d.decision_id);
                    assert!(a.is_subset(&b));
                    let mut c = KingCandidatesTight::with_rules(me, rules4);
                    c.advance(log);
                    let c = c.candidates(log, &lk);
                    assert!(a.is_subset(&c));
                    if a.len() < c.len() {
                        narrower5 += 1;
                        removed5 += c.len() - a.len();
                    }
                    if a.len() < b.len() {
                        narrower += 1;
                        removed += b.len() - a.len();
                    }
                    small[0] += (b.len() <= 9) as usize;
                    let mut o = KingCandidatesTight::latest(me);
                    o.oracle = Some(king_moved[side_idx(me)].clone());
                    o.advance(log);
                    let o = o.candidates(log, &lk);
                    assert!(o.contains(&truth), "{} 決定点{} {me:?}視点: 真実つきが真の玉を落とした", path.display(), d.decision_id);
                    total[0] += b.len();
                    total[1] += a.len();
                    total[2] += o.len();
                    small_oracle += (o.len() <= 9) as usize;
                    let mut prev = c.len();
                    for (j, &rules) in ladder.iter().enumerate() {
                        let mut t = KingCandidatesTight::with_rules(me, rules);
                        t.advance(log);
                        let t = t.candidates(log, &lk);
                        assert!(t.contains(&truth), "{} 決定点{} {me:?}視点: 規則の組 {j} が真の玉を落とした", path.display(), d.decision_id);
                        if t.len() < prev {
                            steps[j].0 += 1;
                            steps[j].1 += prev - t.len();
                        }
                        prev = t.len();
                        small[j + 1] += (t.len() <= 9) as usize;
                    }
                    checked += 1;
                }
            });
        }
        println!("{games}局 / 検査 {checked} / 規則 4〜9 で絞れた {narrower}（落としたマス 計{removed}）");
        println!("うち規則 5〜9（規則 1〜4 より）で絞れた {narrower5}（落としたマス 計{removed5}）");
        for (j, name) in ["規則 5・6", "規則 7", "規則 8", "規則 9"].iter().enumerate() {
            println!("{name} を足して絞れた {}（落としたマス 計{}）", steps[j].0, steps[j].1);
        }
        println!(
            "候補が9マス以下: 規則 1〜3 {} / 1〜6 {} / 1〜7 {} / 1〜8 {} / 1〜9 {} / 玉が動いたかの真実つき {small_oracle}",
            small[0], small[1], small[2], small[3], small[4]
        );
        let mean = |x: usize| x as f64 / checked as f64;
        println!(
            "候補の平均マス数: 規則 1〜3 {:.2} / 規則 1〜9 {:.2} / 玉が動いたかの真実つき {:.2}",
            mean(total[0]),
            mean(total[1]),
            mean(total[2])
        );
        // 先頭からたどり直す時間（エンコーダは続きだけ食わせるので、1手番あたりはこれよりずっと小さい）
        println!(
            "先頭からたどり直す時間 / 決定点: 規則 1〜9 {:.1}µs, 規則 1〜3 {:.1}µs",
            time[0].as_secs_f64() * 1e6 / checked as f64,
            time[1].as_secs_f64() * 1e6 / checked as f64
        );
    }
}
