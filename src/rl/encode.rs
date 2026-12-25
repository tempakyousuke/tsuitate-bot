//! 観測 → 入力テンソル（docs/rl-deepnash-design.md の「2. 観測エンコード」）。
//!
//! 入力は `Strategy::choose` と同じ `(PlayerView, ObservationLog, foul_tried)` だけ。
//! 学習中の環境も arena・本番の方策 Strategy もこの関数を通るので、学習時と推論時で
//! 特徴量が食い違わない。observation.rs にない情報（相手駒の位置など）は受け取れない。
//!
//! 出力は `[NUM_PLANES, 9, 9]` を平らにした f32 列（プレーン優先、マス番号は
//! `action::square_index`）。盤は手番側を先手向きに正規化する。

use std::collections::{HashMap, HashSet};

use crate::board::{Coord, Promotion, on_board, orient, parse_usi_square, promotion_choice, rays, steps};
use crate::deduce::{ImmobilePawns, KingCandidates};
use crate::deduce_king::KingCandidatesTight;
use crate::model::GameModel;
use crate::observation::{Observation, ObservationLog};
use crate::protocol::{Color, PlayerView, Role};
use crate::rl::action::{checker_squares_at, checker_squares_versioned, deduced_facts, deduced_facts_version, normalize, square_index};
use crate::selfplay::{MAX_FOULS, MAX_PLIES};
use crate::shogi::{HAND_ROLES, Piece, Position, ShogiMove, hand_index, parse_usi, promote_role, unpromote_role};

/// 自駒の駒種（`Role` の宣言順）
pub(crate) const ROLES: [Role; 14] = [
    Role::Pawn,
    Role::Lance,
    Role::Knight,
    Role::Silver,
    Role::Gold,
    Role::Bishop,
    Role::Rook,
    Role::King,
    Role::Tokin,
    Role::Promotedlance,
    Role::Promotedknight,
    Role::Promotedsilver,
    Role::Horse,
    Role::Dragon,
];
/// 自分の着手履歴として持つ直近の手数
pub const HISTORY_MOVES: usize = 8;
/// 鮮度の減衰（1手 = 1 move_number あたり）
const DECAY: f32 = 0.95;
/// 各駒種の総数（両者合計。`HAND_ROLES` 順）。相手の保有数の算出と正規化に使う
pub(crate) const ROLE_TOTAL: [u32; 7] = crate::shogi::HAND_ROLE_TOTAL;

// プレーンの配置
pub(crate) const P_OWN: usize = 0; // 14
pub(crate) const P_HIST: usize = P_OWN + 14; // 2 × HISTORY_MOVES（移動元, 移動先）
pub(crate) const P_CAP: usize = P_HIST + 2 * HISTORY_MOVES; // 取ったマスの鮮度
pub(crate) const P_CAP_ROLE: usize = P_CAP + 1; // 7: 取った駒種ごとの鮮度
pub(crate) const P_LOST: usize = P_CAP_ROLE + 7; // 取られたマスの鮮度
pub(crate) const P_LOST_COUNT: usize = P_LOST + 1; // 取られた回数
// 反則は「今の手番」と「過去の手番」を同じ形で持つ（1組 = 移動元・移動先・成りの移動先・
// 打ち先×駒種7）。打ちの駒種と成りを分けるのは、同じマスでも反則の原因（打ち歩詰め・
// 成れない位置など）が違い、隠れた盤面への証拠が別物になるため
pub(crate) const FOUL_GROUP: usize = 3 + 7;
pub(crate) const P_FOUL: usize = P_LOST_COUNT + 1; // 今の手番の反則（値は 1）
pub(crate) const P_PAST_FOUL: usize = P_FOUL + FOUL_GROUP; // 過去の手番の反則（値は鮮度）
pub(crate) const F_FROM: usize = 0;
pub(crate) const F_TO: usize = 1;
pub(crate) const F_PROMO_TO: usize = 2;
pub(crate) const F_DROP: usize = 3;
pub(crate) const P_CHECKED_KING: usize = P_PAST_FOUL + FOUL_GROUP; // 王手されたときの自玉の位置（鮮度）
pub(crate) const P_GAVE_CHECK: usize = P_CHECKED_KING + 1; // 王手をかけた手の移動先（鮮度）
pub(crate) const P_UNMOVED: usize = P_GAVE_CHECK + 1; // 初期配置から一度も動いていない自駒
pub(crate) const P_HAND: usize = P_UNMOVED + 1; // 7: 自分の持ち駒（全面に放送）
pub(crate) const P_OPP_HOLD: usize = P_HAND + 7; // 7: 相手の駒種別保有数（盤上＋持ち駒。自分側から確定）
pub(crate) const P_SCALAR: usize = P_OPP_HOLD + 7; // 以下のスカラー
pub(crate) const S_MY_FOULS: usize = 0;
pub(crate) const S_OPP_FOULS: usize = 1;
pub(crate) const S_MY_LAST_FOUL: usize = 2; // あと1回で反則負け
pub(crate) const S_OPP_LAST_FOUL: usize = 3;
pub(crate) const S_FOULS_THIS_TURN: usize = 4;
pub(crate) const S_IN_CHECK: usize = 5;
pub(crate) const S_GAVE_CHECK_LAST: usize = 6; // 直前の自分の手で王手をかけた
pub(crate) const S_MOVE_NUMBER: usize = 7;
/// 観測ログから再構成した自駒・持ち駒が視界と食い違う（再起動で履歴を失った等）。
/// 履歴由来の特徴（鮮度・未着手駒・王手履歴）が信用できないことをネットへ知らせる
pub(crate) const S_HISTORY_BROKEN: usize = 8;
pub(crate) const NUM_SCALARS: usize = 9;

pub const NUM_PLANES: usize = P_SCALAR + NUM_SCALARS;
pub const OBS_LEN: usize = NUM_PLANES * 81;

// 確定事実のプレーン（エンコーダ v2、2026-10-16。docs/rl-deepnash-design.md の改善案2）。
// v1（`NUM_PLANES`）の後ろに足すだけなので、v1 の重みの stem に 0 の列を足せば同じ関数から始められる。
// どれも観測から論理的に確定する事実（真の盤面と矛盾しない）で、`action::deduced_facts` と `deduce` が作る
pub(crate) const D_OCC: usize = NUM_PLANES; // 相手の駒がいると確定したマス
pub(crate) const D_BLOCK: usize = D_OCC + 1; // 飛び越え反則の間のマス（どれかに相手の駒がいる。値は 1/マス数）
pub(crate) const D_CHECKER: usize = D_BLOCK + 1; // 王手中: 王手駒がいうるマス（値は 1/仮説数）
pub(crate) const D_KING: usize = D_CHECKER + 1; // 相手玉がいうるマス（deduce::opp_king_candidates）
pub(crate) const D_PAWN: usize = D_KING + 1; // 動けないと確定した相手の歩（deduce::immobile_opponent_pawns）
/// エンコーダ v2 のプレーン数（v1 + 確定事実 5枚）
pub const NUM_PLANES_DEDUCED: usize = D_PAWN + 1;

// エンコーダ v3（2026-11-08。docs/rl-deepnash-design.md の「エンコーダ v3」）。v2 の後ろに、観測と自分側の
// 情報だけで決まる事実を2組足す。**並びは固定**で、学習でどの組を使うかはネットの側が持つ（tsuitate-nn の
// `--opp-hand-planes` / `--opp-foul-planes`。使わない組は stem の重みの列が 0 に固定されるので、ここで書いた値は
// 出力に効かない）。並びを固定にしておくと、組の選び方が違うネットどうし（錨・リーグ）が同じ観測を読める
pub(crate) const E_HAND: usize = NUM_PLANES_DEDUCED; // 7: 相手の持ち駒の上界（駒種別。全面に放送）
pub(crate) const E_FOUL: usize = E_HAND + 7; // 3: 相手の反則の時系列（全面に放送）
pub(crate) const EF_LAST: usize = 0; // 相手の直前の手番の反則数
pub(crate) const EF_CHECKED: usize = 1; // 王手を受けていた相手の手番の反則数（鮮度つきの合計）
pub(crate) const EF_FREE: usize = 2; // 王手を受けていない相手の手番の反則数（鮮度つきの合計）
/// エンコーダ v3 のプレーン数（v2 + 相手の持ち駒の上界 7枚 + 相手の反則の時系列 3枚）
pub const NUM_PLANES_V3: usize = E_FOUL + 3;
// エンコーダ v4（2026-11-08。設計 doc の「エンコーダ v3」の節の v4）。v3 の後ろに1枚足すだけなので、v3 の重みは
// v4 の観測の先頭を読めばよい（v3 の実験の checkpoint をそのまま使える）。組の扱いは v3 と同じ（tsuitate-nn の
// `--king-foul-planes`）
pub(crate) const E_KING_FOUL: usize = NUM_PLANES_V3; // 1: 自玉の移動で反則したマス（鮮度は反則した手数から）
/// エンコーダ v4 のプレーン数（v3 + 玉の移動で反則したマス 1枚）
pub const NUM_PLANES_V4: usize = E_KING_FOUL + 1;
// エンコーダ v5（2026-11-17。設計 doc の「エンコーダ v3」の節の v5）。v4 の後ろに「取った駒・取られた駒の一覧」を4組。
// v1 の取った駒のプレーン（`P_CAP_ROLE`）は1手ごとに薄れ、同じマスの2回目で上書きされる。取られた駒は場所だけで
// 駒種が無い（`P_LOST`）。ここでは薄れない回数と、取られた駒種・歩の切れた筋を持つ。組の扱いは v3 / v4 と同じ
// （並びは固定で、使う組はネットが選ぶ。tsuitate-nn の `--lost-fresh-planes` / `--lost-role-planes` /
// `--cap-role-planes` / `--pawn-file-planes`）
pub(crate) const E_LOST_FRESH: usize = NUM_PLANES_V4; // 7: 取られた駒種ごとの、最後に取られた手数からの鮮度（全面に放送）
pub(crate) const E_LOST_ROLE: usize = E_LOST_FRESH + 7; // 7: 取られた駒種ごとのマス（回数。薄れない）
pub(crate) const E_CAP_ROLE: usize = E_LOST_ROLE + 7; // 7: 取った駒種ごとのマス（回数。薄れない）
pub(crate) const E_PAWN_FILE: usize = E_CAP_ROLE + 7; // 1: 相手の歩を取った筋（筋の全マスに回数。薄れない）
/// 回数のプレーンの1回ぶん（3回で 1 に張り付く。`P_LOST_COUNT` と同じ）
const COUNT_STEP: f32 = 1.0 / 3.0;
/// エンコーダ v5 のプレーン数（v4 + 取られた駒種の鮮度 7枚 + 取られた駒種のマス 7枚 + 取った駒種のマス 7枚 + 歩を取った筋 1枚）
pub const NUM_PLANES_V5: usize = E_PAWN_FILE + 1;
// エンコーダ v6（2026-11-23。設計 doc の「エンコーダ v3」の節の v6）。v5 の後ろに、安く作れる確定事実と集計を7組。
// 1組ずつ効きを確かめるのは高くつく（本番の大きさで3日、CI の大きさでは v5 の差も再現しなかった。
// docs/rl-input-ab.md）ので、まとめて足して版ごとに1回確かめる。組の扱いは v3〜v5 と同じ（並びは固定で、使う組は
// ネットが選ぶ。tsuitate-nn の `--king-tight-planes` / `--check-clock-planes` / `--checker-memo-planes` /
// `--own-attack-planes` / `--king-line-planes` / `--opp-count-planes` / `--exposed-planes`）
pub(crate) const E_KING_TIGHT: usize = NUM_PLANES_V5; // 1: 相手玉がいうるマス（締めた版。deduce_king::opp_king_candidates_tight）
pub(crate) const E_CHECK_CLOCK: usize = E_KING_TIGHT + 1; // 6: 王手からの手数（全面に放送）
pub(crate) const CC_GAVE_EVER: usize = 0; // 王手をかけたことがある
pub(crate) const CC_GAVE_MOVES: usize = 1; // 最後にかけてからの相手の手数（かけていなければ初手から）
pub(crate) const CC_GAVE_FREE: usize = 2; // そのうち自由な手（王手への応手・駒取り・王手のどれでもない手）
pub(crate) const CC_GOT_EVER: usize = 3; // 王手を受けたことがある
pub(crate) const CC_GOT_MOVES: usize = 4; // 最後に受けてからの相手の手数（受けていなければ初手から）
pub(crate) const CC_GOT_FREE: usize = 5; // そのうち自由な手
/// 王手からの手数の上限（この手数で 1 に張り付く）
pub(crate) const CLOCK_CAP: u32 = 12;
pub(crate) const E_CHECKER_MEMO: usize = E_CHECK_CLOCK + 6; // 1: 取らずに逃げた王手駒がいたかもしれないマス（鮮度 ÷ 候補数）
pub(crate) const E_OWN_ATTACK: usize = E_CHECKER_MEMO + 1; // 2: 自駒の利き（確実な利きの枚数, 遮られうる利きの枚数）
pub(crate) const E_KING_LINE: usize = E_OWN_ATTACK + 2; // 2: 自玉の筋（最初の自駒の手前まで, ピンされうる自駒）
pub(crate) const E_OPP_COUNT: usize = E_KING_LINE + 2; // 4: 相手の手数の合計（全面に放送）
pub(crate) const OC_CHECKS: usize = 0; // 相手が王手をかけてきた手
pub(crate) const OC_CAPTURES: usize = 1; // 相手が駒を取ってきた手
pub(crate) const OC_BOTH: usize = 2; // 相手が王手をかけながら駒を取ってきた手
pub(crate) const OC_MOVES: usize = 3; // 相手が指した手
/// 相手の手数の合計の上限（この回数で 1 に張り付く。並びは `OC_*`）。本番 705局と自己対局 1,200局の手番ごとの分布から、
/// 張り付くのが 1% に満たない値にした（王手 99% 点 10〜15・最大 37、駒取り 99% 点 16〜20・最大 33、
/// 王手かつ駒取り 99% 点 3〜5・最大 15。指した手は手数の上限の半分）
pub(crate) const OPP_COUNT_CAPS: [u32; 4] = [20, 30, 10, MAX_PLIES / 2];
// 相手に位置が伝わっている自駒。相手は「自分の駒を取られたマス」と「王手を受けたこと」を審判から知らされるので、
// 駒を取った自駒はそのマスにいると分かり、王手をかけた手で動かした駒も王手の筋から当たりを付けられる。その駒が
// 動くか取られるまで印を残す。値はその手からの鮮度（0.95^手数。`P_CAP` / `P_GAVE_CHECK` の同じマスの値と同じ）
pub(crate) const E_EXPOSED: usize = E_OPP_COUNT + 4; // 2: 駒を取ったまま動いていない自駒, 王手をかけた手で動かしたまま動いていない自駒
/// エンコーダ v6 のプレーン数（v5 + 締めた相手玉の候補 1枚 + 王手からの手数 6枚 + 逃げた王手駒の候補 1枚 +
/// 自駒の利き 2枚 + 自玉の筋 2枚 + 相手の手数の合計 4枚 + 相手に位置が伝わっている自駒 2枚）
pub const NUM_PLANES_V6: usize = E_EXPOSED + 2;
// エンコーダ v7（2026-11-27）。v6 の後ろに「飛び駒の線の先の確定駒」を1組。方策の行動は「移動元のマス × 方向・距離」で、
// 取る先のマスの情報は畳み込みで移動元まで運ばないと使えない。3×3 畳み込み13層の幹は理論上は盤全体に届くが、
// 実測では信号が1マスごとに4〜5割ずつ減り、確定した相手駒の印に対して取る手のロジットが飛車で6〜7マス、角で4〜5マスより
// 先ではまったく動かなかった（rl_scratch5_v2 / rl_scratch6_v2 / 128ch の rl_scratch6w_v1 でも同じ。設計 doc の v7）。
// そこで答えを移動元のマスに直接置く: 自分の飛び駒（飛・角・香・竜・馬）のマスに、正規化した8方向ごとに、その線を
// 自駒の手前まで辿って最初に当たる「相手の駒がいると確定したマス」（`D_OCC` と同じ集合）までの距離を書く。
// 値は (9 − 距離) / 8（隣 = 1、8マス先 = 1/8。当たらなければ 0）。方向の並びは `action` の行動の方向と同じ
// （正規化後の前・左前・左・左後ろ・後ろ・右後ろ・右・右前。手番側から見た向きで、筋の番号が増えるのが左）。間のマスに見えない相手の駒がいて取れないことはありうる
// （その見積もりはネットの領分）。組の扱いは v3〜v6 と同じ（tsuitate-nn の `--ray-hit-planes`）
pub(crate) const E_RAY_HIT: usize = NUM_PLANES_V6; // 8: 飛び駒の線の先の確定駒（方向ごと、移動元のマスに距離）
/// エンコーダ v7 のプレーン数（v6 + 飛び駒の線の先の確定駒 8枚）
pub const NUM_PLANES_V7: usize = E_RAY_HIT + 8;
// エンコーダ v8（2026-11-30）。v7 の後ろに「歩以外の打ちの反則」を1組（今の手番, 過去の手番）。v1 の反則の組は打ち先を
// 駒種7つに分けて持つが、歩以外の打ちが反則になる原因は駒種によらない: 打ち先に相手の駒がいる（駒種によらず反則）か、
// 王手中に王手を防いでいない（合駒になるかはマスだけで決まる。打った駒で王手駒は取れない）かのどちらかで、二歩・行き所の
// ない駒は自駒だけで分かるので候補手に入らない（`board::drop_targets`）。駒種が意味を持つのは打ち歩詰めのある歩だけ。
// 行動マスクも歩以外の打ちの反則を駒種によらず「打ち先に相手の駒がいる」として扱っている（`action` の `occupied`）。
// そこで歩以外の6駒種を1枚にまとめた（値はどれかの駒種のプレーンの最大 = 同じマスなら同じ値）。歩の打ち先は v1 の
// `F_DROP`（歩 = 0番目）のまま使う。組の扱いは v3〜v7 と同じ（tsuitate-nn の `--drop-foul-planes`）で、この組を使う
// ネットは v1 の歩以外の打ち先の 12枚（`DROP_ROLE_PLANES`）を読まない（v6 の締めた相手玉の候補が 89番を読まなくするのと
// 同じ。観測の並びは変えないので、v1 の駒種別のプレーンを読むネットは同じ観測を読める）
pub(crate) const E_DROP_FOUL: usize = NUM_PLANES_V7; // 2: 歩以外の打ちの反則の打ち先（今の手番 = 1, 過去の手番 = 鮮度）
pub(crate) const DF_NOW: usize = 0;
pub(crate) const DF_PAST: usize = 1;
// v8 のもう1組: 締めた相手玉の候補に規則 4（今の手番の反則で相手の駒がいると確定したマスから、直前の相手の1手を
// 計算し直す。`KingCandidatesTight::RULE_FOUL_OCC`、PR #186）を足した版。v6 の `king_tight`（124番）は学習済みのネットが
// 規則 1〜3 で読んでいるので変えず、別の1枚に置く。この組を使うネットは 124番と元の候補の 89番を読まない
// （tsuitate-nn の `--king-tight4-planes`）。履歴が欠けたときに上界へ戻すのは 124番と同じ
pub(crate) const E_KING_TIGHT4: usize = E_DROP_FOUL + 2; // 1: 相手玉がいうるマス（締めた版の規則 4 込み）
// v8 の3組目: 相手の初期配置の桂の居場所（`rl::home_knight`）。2一の桂は {2一, 1三, 3三, 2五, 4五}（8一の桂は
// {8一, 9三, 7三, 8五, 6五}）を出るには 2五・4五から 1七・3七・5七（9七・7七・5七）へ跳ぶしかなく、跳んだ先に自駒が
// いれば駒を取られたと観測に出る。そこで相手の手番ごとに桂が跳べたマスを追い、枠の中でいうるマスと「枠を出たか、
// 自分が取ったかもしれない」を持つ。駒を取らない王手が来たとき、王手できる桂の居場所が絞れる（3七玉桂馬狩で 4五に
// いないと分かったら 2五。docs/rl-deepnash-design.md の v8）。並びは [2一の桂のマス, 8一の桂のマス, 2一の桂が枠の外
// かもしれない（全面）, 8一の桂が枠の外かもしれない（全面）]。履歴が欠けたら上界（枠の中の自駒のいないマスと、枠の外 = 1）
pub(crate) const E_HOME_KNIGHT: usize = E_KING_TIGHT4 + 1; // 4: 初期配置の桂がいうる枠の中のマス ×2・枠の外かもしれない ×2
// v8 の4組目: 相手の盤上の駒数の下界と上界（駒種別、成りは戻す。全面に放送）。盤上の数 = 保有数（`P_OPP_HOLD`。厳密）−
// 持ち駒なので、下界 = 保有数 − 持ち駒の上界（`E_HAND` と同じ値）、上界 = 保有数 − 持ち駒の下界。下界は既存の2組の差で
// 1次式どおりに書けるが、幹がその差を実際に作っているかは別なので明示する（2026-11-30 ユーザー判断）。持ち駒の下界は
// 既存の入力に無い情報: 相手が駒を取った手は打ちではないので、取られた自駒は、その後の相手の「駒を取らない手」の数
// だけしか打たれていない。駒種ごとに「取られたら +1、相手が駒を取らない手を指したら −1（0 で止める）」と数えると、
// 相手がその駒種を打てるときは必ず打ったとしたときの持ち駒になり、これが下界（駒種ごとに別々に最小にしてよい）。
// 履歴が欠けたら持ち駒の下界は 0・上界は保有数（= 盤上の下界は 0、上界は保有数）。並びは [下界 ×7, 上界 ×7]
// （`HAND_ROLES` 順。tsuitate-nn の `--opp-board-planes`）
pub(crate) const E_OPP_BOARD: usize = E_HOME_KNIGHT + 4; // 14: 相手の盤上の駒数の下界 ×7・上界 ×7
pub(crate) const OB_LO: usize = 0;
pub(crate) const OB_HI: usize = 7;
/// エンコーダ v8 のプレーン数（v7 + 歩以外の打ちの反則 2枚 + 締めた相手玉の候補の規則 4 込み 1枚 + 初期配置の桂の居場所 4枚 +
/// 相手の盤上の駒数の下界・上界 14枚）
pub const NUM_PLANES_V8: usize = E_OPP_BOARD + 14;
// エンコーダ v9（2026-12-11）。v8 の後ろに、既存の確定事実を新しい推論で作り直した版と、相手の持ち駒の合計を足す。
// v8 までのプレーンは学習済みのネットと凍結版が読んでいるので中身を変えず、別のプレーンに置く（v8 の 152番と同じやり方）。
// 組の扱いは v3〜v8 と同じ（並びは固定で、使う組はネットが選ぶ。tsuitate-nn の `--checkers8-planes` /
// `--checker-memo8-planes` / `--king-tight6-planes` / `--hand-total-planes`）。
// - 王手駒がいうるマス（`checkers8`）: v2 の 88番はマスク v2 の推論で固定してある。マスク v3〜v8 で足した推論（自駒の遮り・
//   相手が持ちうる駒種・開き王手の元のマスの否定）で作り直す。**版は 8 で固定**（`MASK_VERSION` を渡すとマスクを上げたときに
//   学習済みのネットの入力が変わる）。自己対局 200局の計測で王手中の 38% で候補が減り（平均 10.8 → 9.4マス）、真の王手駒を
//   落とさなかった。この組を使うネットは 88番を読まない
// - 逃げた王手駒の候補（`checker_memo8`）: v6 の 131番はマスク v3 相当の候補から作る。王手を受けた時点の自駒と持ち駒で、
//   版 8 の推論の候補から作る（それ以外は 131番と同じ）。この組を使うネットは 131番を読まない
// - 締めた相手玉の候補の規則 1〜6（`king_tight6`）: 規則 5（居ると分かっている駒を王手の読みに使う、#205）と規則 6（自分の
//   飛び駒が通り抜けたマスに玉はいない、#206）を足した版。規則は名指しで渡す（v8 の 152番と同じ理由）。この組を使うネットは
//   152番・124番・89番を読まない
// - 相手の持ち駒の合計の下界・上界（`hand_total`）: 駒種ごとの下界（v8 の盤上の上界の裏）は駒種ごとに別々に最小にしているが、
//   相手が1手で打てるのは1枚なので、合計では「取られたら +1、相手が駒を取らない手を指したら −1」をまとめて数えたものが下界に
//   なる（駒種ごとの下界の和以上）。計測で決定点の 17% で和より高く、そこでの差は平均 +1.6枚。上界は駒種ごとの上界の和。
//   値は枚数 ÷ `HAND_TOTAL_CAP`（1 で止める）。履歴が欠けたら下界 0・上界は保有数の和
pub(crate) const E_CHECKER8: usize = NUM_PLANES_V8; // 1: 王手駒がいうるマス（マスク版 8 の推論。値は 1/マス数）
pub(crate) const E_CHECKER_MEMO8: usize = E_CHECKER8 + 1; // 1: 逃げた王手駒の候補（版 8 の推論。鮮度 ÷ 候補数）
pub(crate) const E_KING_TIGHT6: usize = E_CHECKER_MEMO8 + 1; // 1: 相手玉がいうるマス（締めた版の規則 1〜6）
pub(crate) const E_HAND_TOTAL: usize = E_KING_TIGHT6 + 1; // 2: 相手の持ち駒の合計の下界・上界（全面に放送）
pub(crate) const HT_LO: usize = 0;
pub(crate) const HT_HI: usize = 1;
/// 持ち駒の合計の正規化（この枚数で 1 に張り付く）
pub(crate) const HAND_TOTAL_CAP: u32 = 20;
/// 締めた相手玉の候補の v9 の規則（1〜6 を名指し）
const RULES_V9: u8 = KingCandidatesTight::RULE_CAPTURE
    | KingCandidatesTight::RULE_CHECK
    | KingCandidatesTight::RULE_MOVED
    | KingCandidatesTight::RULE_FOUL_OCC
    | KingCandidatesTight::RULE_KNOWN_CHECK
    | KingCandidatesTight::RULE_PASSED;
/// v9 の王手駒の候補の推論に使うマスクの版
const CHECKER_MASK_V9: u32 = 8;
/// エンコーダ v9 のプレーン数（v8 + 王手駒の候補 1枚 + 逃げた王手駒の候補 1枚 + 締めた相手玉の候補の規則 1〜6 1枚 +
/// 相手の持ち駒の合計の下界・上界 2枚）
pub const NUM_PLANES_V9: usize = E_HAND_TOTAL + 2;
// エンコーダ v10（2026-12-13）。v9 の後ろに、過去の情報を2組と、玉の候補を1組足す（2026-12-12 のユーザーとの議論。計測は
// `bin/king_free_probe` で取り、設計 doc の v10 に写してある）。
// - 相手玉がいないと最後に確かめてからの鮮度（`king_free`）: 締めた相手玉の候補（規則 1〜9 を名指し）は、相手が指すたびに
//   「玉が動いたかもしれない」で 1マスずつ広がるので、一度候補の外になったマスもすぐ候補へ戻る。実際には相手の手のほとんどは
//   玉の手ではないので、最近候補の外だったマスに玉がいる見込みは低い（自己対局 300局の計測で、王手前に新しく確実な利きを
//   作ったマスが王手になった割合は、9手以内に候補の外だったマス 0.5〜0.8%・一度も外になっていないマス 12.9%）。
//   値は、自分の手番の頭（自分の着手・反則の直前と、今。今の時点は書くときだけ重ねて途中状態には残さない）ごとに候補の外だったマスを記録し、最後にそうだった時点からの相手の
//   手数で 0.95^手数。一度も外になっていないマスは 0、今候補の外のマスは 1。自駒がいたマスも候補の外なので入る（ユーザー案:
//   確実な利きだけで数えると歩などは調べられる範囲が半分になる）。着手履歴・王手宣言が欠けた、相手の反則が相手の手番の外にあるログでは書かない（全部 0）
// - 相手の直近の手の種類（`opp_seq`）: 相手の手の合計（v6 の `opp_counts`）は回数だけで並びが無い。直近 `OPP_SEQ_LEN` 手の
//   相手の手それぞれについて [駒を取った, 王手をかけた, その手番の反則数 ÷ `OPP_SEQ_FOUL_CAP`（1 で止める）] を全面に放送する。
//   k 番目（0 が直前）の手の特徴が `E_OPP_SEQ + OPP_SEQ_FEATURES * k + OS_*`。手がまだ無い枠は 0（指した手の合計は 139番）。
//   同じく欠けたログでは書かない
// - 締めた相手玉の候補の規則 1〜9（`king_tight9`）: v9 の 173番（規則 1〜6）に規則 7〜9（玉が動いたなら玉のほかは動いて
//   いないので空と分かったマスは空のまま・打ち歩詰めのありえない歩打ちの反則も占有の証拠・通り抜けたマスに合駒は入って
//   いない）を足した版。規則は名指し（`RULES_V10`、`king_free` と同じ）。この組を使うネットは 173番・152番・124番・89番を
//   読まない
pub(crate) const E_KING_FREE: usize = NUM_PLANES_V9; // 1: 相手玉がいないと最後に確かめてからの鮮度
pub(crate) const E_OPP_SEQ: usize = E_KING_FREE + 1; // OPP_SEQ_LEN × OPP_SEQ_FEATURES: 相手の直近の手の種類（全面に放送）
/// 相手の直近の手として持つ手数
pub(crate) const OPP_SEQ_LEN: usize = 8;
/// 相手の手1つあたりの特徴の数
pub(crate) const OPP_SEQ_FEATURES: usize = 3;
pub(crate) const OS_CAPTURE: usize = 0;
pub(crate) const OS_CHECK: usize = 1;
pub(crate) const OS_FOULS: usize = 2;
/// 相手の手番の反則数の正規化（この回数で 1 に張り付く）
pub(crate) const OPP_SEQ_FOUL_CAP: u32 = 3;
pub(crate) const E_KING_TIGHT9: usize = E_OPP_SEQ + OPP_SEQ_LEN * OPP_SEQ_FEATURES; // 1: 相手玉がいうるマス（締めた版の規則 1〜9）
/// 締めた相手玉の候補の v10 の規則（1〜9 を名指し。`RULES_ALL` は規則を足すたびに増えるので使わない）
const RULES_V10: u16 = KingCandidatesTight::RULE_CAPTURE as u16
    | KingCandidatesTight::RULE_CHECK as u16
    | KingCandidatesTight::RULE_MOVED as u16
    | KingCandidatesTight::RULE_FOUL_OCC as u16
    | KingCandidatesTight::RULE_KNOWN_CHECK as u16
    | KingCandidatesTight::RULE_PASSED as u16
    | KingCandidatesTight::RULE_EMPTY_RAY
    | KingCandidatesTight::RULE_PAWN_FOUL
    | KingCandidatesTight::RULE_NO_BLOCK;
/// エンコーダ v10 のプレーン数（v9 + 相手玉がいないと確かめてからの鮮度 1枚 + 相手の直近の手の種類 24枚 +
/// 締めた相手玉の候補の規則 1〜9 1枚）
pub const NUM_PLANES_V10: usize = E_KING_TIGHT9 + 1;
// エンコーダ v11（2026-12-21）。v10 の後ろに、過去の手番の盤上の駒の移動の反則を「どの手か」が分かる形で2組足す
// （ユーザーとの議論。発端は実戦で、王手中に 2五→5五 の飛車の反則 → 5五玉で角を取る → 2手後にまた 2五→5五 で反則した局）。
// - 過去の移動の反則（`move_fouls`）: v1 の過去の反則（`P_PAST_FOUL`）は移動元・移動先・成りの移動先を別々の面に max で
//   重ねるので、反則が多い局ではどの移動元とどの移動先が同じ反則かが入力から分からない。行動は移動元のマスに付くので、
//   移動元のマスに向きごとに書く。組は [王手中でない手番の反則, 王手中の手番の反則] の2つ（王手中の反則は「王手を解消しない」が
//   原因でありうるので意味が違う）。1組 = 向き8つの鮮度（0.95^手数）・向き8つの距離（÷8）・桂の2方向の鮮度。向きは行動と同じ
//   正規化後の並び（`RAY_DIRS`・桂は左前・右前）。同じ移動元・組・向きで複数の距離を反則していたら最も近い距離を残す
//   （同じ距離なら新しいほうの鮮度）。成り・不成は区別しない（合法かは占有だけで決まる）。反則した駒が移動元から動いた・
//   取られたら消す（別の駒の話になる）。今の手番の反則は v1 の `P_FOUL` とマスクの領分なので載せない
// - 持ち越した遮り（`carried_block`）: 2マス以上の飛び駒の移動 F→T の反則で、原因が「間に相手の駒がいる」に絞れたものの
//   間のマスに 1/マス数 × 鮮度を書く（D_BLOCK の手番をまたぐ版）。絞れる条件は、F の駒がピンされえない（マスク v2 の
//   `blocked_beyond` と同じ）うえで、王手中でない手番の反則か、王手中の反則で、同じ手番の受理手が T の駒を取り、その駒が
//   反則の時点の自玉に確かに利いていた（T が玉の隣か桂の跳び先で、取った駒種が成っていてもいなくても玉へ利く）もの。
//   後者は両王手だった場合を除けない（王手駒を取っても両王手なら反則）ので確定ではなく「ほぼ確実」。自駒がその間のマスに
//   止まった・通り抜けたら消す。ただし反則と同じ手番の受理手なら、相手はまだ指していないので遮りは残りのマスにいる:
//   空と分かったマスだけを除き、残りのマス数で 1/マス数 を付け直す（間のマスで駒を取った・残りが無くなったなら消す）
// どちらも着手履歴・王手宣言が欠けたログでは書かない（v10 と同じ条件）
pub(crate) const E_MOVE_FOUL: usize = NUM_PLANES_V10; // 2 × MOVE_FOUL_GROUP: 過去の移動の反則（王手中でない・王手中）
pub(crate) const MF_FRESH: usize = 0; // 8: 向きごとの鮮度
pub(crate) const MF_DIST: usize = 8; // 8: 向きごとの距離 ÷ 8
pub(crate) const MF_KNIGHT: usize = 16; // 2: 桂の2方向の鮮度
pub(crate) const MOVE_FOUL_GROUP: usize = 18;
pub(crate) const E_CARRIED_BLOCK: usize = E_MOVE_FOUL + 2 * MOVE_FOUL_GROUP; // 1: 持ち越した遮り（1/マス数 × 鮮度）
/// エンコーダ v11 のプレーン数（v10 + 過去の移動の反則 36枚 + 持ち越した遮り 1枚）
pub const NUM_PLANES_V11: usize = E_CARRIED_BLOCK + 1;
// エンコーダ v12（2026-12-25）。v11 の後ろに、過去に確かめたマスの記憶を2枚と、王手が消える見込みを2枚足す（過去のモデルに
// 負けた対局の分析から。計測は設計 doc の v12）。
// - 空と確かめたマスの鮮度（`empty_fresh`）: 自分の着手が受理されたとき、直前に自駒がいたマス・盤上の移動で通り抜けたマス・
//   着地したマス（打ちも）に相手の駒はいなかった（着地で取った駒はもういない）。最後にそう確かめてからの相手の手数で
//   0.95^手数。いま自駒がいるマスは 1、一度も確かめていないマスは 0。その後に自駒が取られた・相手の駒がいると確定したら 0 に戻す
// - 相手の駒を最後に見たマスの鮮度（`seen_fresh`）: 自駒を取られたマスと、反則から相手の駒がいると確定したマス（確定占有）を、
//   最後にそう分かってからの相手の手数で 0.95^手数。後で自駒がいた・通り抜けた・着地したら消す。確定占有の 86番は今の手番の
//   分だけなので、次の手番で消えるのを残す
// - 王手が消える見込み（`check_resolve`。王手中だけ）: 王手駒がいうるマス（171番と同じ集合）を同じ重みで平均して、
//   1枚目は玉以外の駒がそのマスへ行けば王手が消える割合（候補のマス = 取る、候補と自玉の間 = 合駒。打ちは間だけ）、
//   2枚目は候補が自玉の隣か桂の位置（= 合駒が効かない）にある割合を全面に放送
// 確定占有と王手駒の候補は、マスクの版 `FACTS_MASK_V12` の推論で固定する。着手履歴・王手宣言が欠けたログでは書かない（v11 と同じ条件）
pub(crate) const E_EMPTY_FRESH: usize = NUM_PLANES_V11; // 1: 空と確かめたマスの鮮度
pub(crate) const E_SEEN_FRESH: usize = E_EMPTY_FRESH + 1; // 1: 相手の駒を最後に見たマスの鮮度
pub(crate) const E_CHECK_RESOLVE: usize = E_SEEN_FRESH + 1; // 2: 王手が消える見込み
pub(crate) const CR_SQUARE: usize = 0; // 玉以外の駒がそのマスへ行けば王手が消える割合
pub(crate) const CR_CONTACT: usize = 1; // 王手駒の候補が隣か桂の位置にある割合（全面に放送）
/// v12 の確定占有と王手駒の候補の推論に使うマスクの版（`MASK_VERSION` を渡すと、マスクを上げたときに学習済みのネットの入力が変わる）
const FACTS_MASK_V12: u32 = 8;
/// エンコーダ v12 のプレーン数（v11 + 空と確かめたマス 1枚 + 最後に見た相手の駒 1枚 + 王手が消える見込み 2枚）
pub const NUM_PLANES_V12: usize = E_CHECK_RESOLVE + 2;
/// `drop_fouls` を使うネットが読まない v1 のプレーン（歩以外の打ち先 6駒種。[今の手番, 過去の手番]）。
/// tsuitate-nn の `model.DROPPABLE_PLANES` の `drop_roles` / `past_drop_roles` と同じ
pub const DROP_ROLE_PLANES: [[usize; 6]; 2] = {
    let mut out = [[0; 6]; 2];
    let mut i = 0;
    while i < 6 {
        out[0][i] = P_FOUL + F_DROP + 1 + i;
        out[1][i] = P_PAST_FOUL + F_DROP + 1 + i;
        i += 1;
    }
    out
};
/// v3 以降で足したプレーンの組（名前, 先頭のプレーン, 枚数）。tsuitate-nn の `model.EXTRA_PLANES` と同じ
pub const EXTRA_PLANE_GROUPS: [(&str, usize, usize); 31] = [
    ("opp_hand", E_HAND, 7),
    ("opp_fouls", E_FOUL, 3),
    ("king_fouls", E_KING_FOUL, 1),
    ("lost_fresh", E_LOST_FRESH, 7),
    ("lost_roles", E_LOST_ROLE, 7),
    ("cap_roles", E_CAP_ROLE, 7),
    ("pawn_files", E_PAWN_FILE, 1),
    ("king_tight", E_KING_TIGHT, 1),
    ("check_clock", E_CHECK_CLOCK, 6),
    ("checker_memo", E_CHECKER_MEMO, 1),
    ("own_attacks", E_OWN_ATTACK, 2),
    ("king_lines", E_KING_LINE, 2),
    ("opp_counts", E_OPP_COUNT, 4),
    ("exposed", E_EXPOSED, 2),
    ("ray_hits", E_RAY_HIT, 8),
    ("drop_fouls", E_DROP_FOUL, 2),
    ("king_tight4", E_KING_TIGHT4, 1),
    ("home_knights", E_HOME_KNIGHT, 4),
    ("opp_board", E_OPP_BOARD, 14),
    ("checkers8", E_CHECKER8, 1),
    ("checker_memo8", E_CHECKER_MEMO8, 1),
    ("king_tight6", E_KING_TIGHT6, 1),
    ("hand_total", E_HAND_TOTAL, 2),
    ("king_free", E_KING_FREE, 1),
    ("opp_seq", E_OPP_SEQ, OPP_SEQ_LEN * OPP_SEQ_FEATURES),
    ("king_tight9", E_KING_TIGHT9, 1),
    ("move_fouls", E_MOVE_FOUL, 2 * MOVE_FOUL_GROUP),
    ("carried_block", E_CARRIED_BLOCK, 1),
    ("empty_fresh", E_EMPTY_FRESH, 1),
    ("seen_fresh", E_SEEN_FRESH, 1),
    ("check_resolve", E_CHECK_RESOLVE, 2),
];

/// プレーン数 → 観測の長さ。対応するエンコーダが無いプレーン数は None
pub fn obs_len(planes: usize) -> Option<usize> {
    [
        NUM_PLANES,
        NUM_PLANES_DEDUCED,
        NUM_PLANES_V3,
        NUM_PLANES_V4,
        NUM_PLANES_V5,
        NUM_PLANES_V6,
        NUM_PLANES_V7,
        NUM_PLANES_V8,
        NUM_PLANES_V9,
        NUM_PLANES_V10,
        NUM_PLANES_V11,
        NUM_PLANES_V12,
    ]
    .contains(&planes)
        .then_some(planes * 81)
}

/// 反則1件を1組のプレーンへ書く（`base` は `P_FOUL` か `P_PAST_FOUL`）。`merged` は v8 の歩以外の打ちの反則の
/// プレーン（`E_DROP_FOUL + DF_NOW` か `+ DF_PAST`。v7 以前の観測では None）
fn put_foul(p: &mut Planes, base: usize, merged: Option<usize>, usi: &str, v: f32) {
    match parse_usi(usi) {
        Some(ShogiMove::Board { from, to, promote }) => {
            p.max(base + F_FROM, from, v);
            p.max(base + F_TO, to, v);
            if promote {
                p.max(base + F_PROMO_TO, to, v);
            }
        }
        Some(ShogiMove::Drop { role, to }) => {
            if let Some(i) = hand_index(role) {
                p.max(base + F_DROP + i, to, v);
                if let (Some(m), true) = (merged, role != Role::Pawn) {
                    p.max(m, to, v);
                }
            }
        }
        None => {}
    }
}

/// 相手の盤上の駒数の上界（駒種別、成りは戻す。`HAND_ROLES` 順）。エンコーダ v8 の `opp_board` の上界と同じ値:
/// 保有数 − 持ち駒の下界。持ち駒の下界は「取られたら +1、相手が駒を取らない手を指したら −1」で、履歴が欠けていたら 0
/// （上界は保有数に戻る）。行動マスク v9 のピンの判定が使う
pub(crate) fn opp_board_upper(view: &PlayerView, log: &ObservationLog) -> [u32; 7] {
    let mut mine = [0u32; 7];
    for piece in &view.your_pieces {
        if let Some(i) = hand_index(unpromote_role(piece.role)) {
            mine[i] += 1;
        }
    }
    let mut hold = [0u32; 7];
    for (i, role) in HAND_ROLES.iter().enumerate() {
        let n = view.your_hand.get(role).copied().unwrap_or(0);
        hold[i] = ROLE_TOTAL[i].saturating_sub(mine[i] + n);
    }
    let mut model = GameModel::new(view.your_color);
    let mut hand_lo = [0u32; 7];
    for event in log.events() {
        let lost_before = model.lost_pieces().len();
        model.apply(event);
        if let Observation::OpponentMoved { captured_my_piece_at, .. } = event {
            match model.lost_pieces().get(lost_before) {
                Some(&(_, role)) => {
                    if let Some(i) = hand_index(unpromote_role(role)) {
                        hand_lo[i] += 1;
                    }
                }
                None if captured_my_piece_at.is_none() => {
                    for n in &mut hand_lo {
                        *n = n.saturating_sub(1);
                    }
                }
                None => {}
            }
        }
    }
    let lost_counted = history_consistent(&model, view) && moves_contiguous(log, view.move_number);
    let mut lost = [0u32; 7];
    for &(_, role) in model.lost_pieces() {
        if let Some(i) = hand_index(unpromote_role(role)) {
            lost[i] += 1;
        }
    }
    let mut upper = hold;
    if lost_counted {
        for i in 0..7 {
            // 持ち駒の下界は持ち駒の上界（取られた数と保有数の小さいほう）を超えない
            upper[i] = hold[i] - hand_lo[i].min(lost[i].min(hold[i]));
        }
    }
    upper
}

/// 観測ログから再構成した自分側（盤上・持ち駒）が視界と一致するか
fn history_consistent(model: &GameModel, view: &PlayerView) -> bool {
    if !model.consistent() {
        return false;
    }
    let mut a: Vec<(String, Role)> = view
        .your_pieces
        .iter()
        .map(|v| (v.square.clone(), v.role))
        .collect();
    let mut b: Vec<(String, Role)> = model
        .my_pieces()
        .into_iter()
        .map(|v| (v.square, v.role))
        .collect();
    a.sort();
    b.sort();
    let hand_a: Vec<u32> = HAND_ROLES
        .iter()
        .map(|r| view.your_hand.get(r).copied().unwrap_or(0))
        .collect();
    let model_hand = model.my_hand();
    let hand_b: Vec<u32> = HAND_ROLES
        .iter()
        .map(|r| model_hand.get(r).copied().unwrap_or(0))
        .collect();
    a == b && hand_a == hand_b
}

/// 受理手（自分の着手・相手の着手）が1つも欠けずに、今の手数 `now` まで並んでいるか。手数は初期局面で 1、受理の
/// たびに +1 なので、欠けていなければ受理手の数は `now − 1`。受理手に付く手数の規約は2つある:
/// 適用後の値（初手が 2、最後が `now`。審判・サーバー・Socket.IO 版、2026-11-24 からは webhook のセッションも）と、
/// 適用前の値（初手が 1、最後が `now − 1`。〜2026-11-24 の webhook のセッション）。どちらの規約でも、手数が 1 ずつ
/// 増えていて数が合えば欠けていない（片方の規約だけを受け付けると、もう片方では常に欠けている扱いになる）。
/// なお鮮度のプレーンは手数そのものから測るので、適用前の規約のログでは1手ぶん古く出る
pub(crate) fn moves_contiguous(log: &ObservationLog, now: u32) -> bool {
    let mut prev: Option<u32> = None;
    let mut count = 0u32;
    for event in log.events() {
        if let Observation::MyMove { move_number, .. } | Observation::OpponentMoved { move_number, .. } = event {
            if prev.is_some_and(|p| *move_number != p + 1) {
                return false;
            }
            prev = Some(*move_number);
            count += 1;
        }
    }
    count + 1 == now
        && match prev {
            None => true,
            Some(last) => last == now || last + 1 == now,
        }
}

/// 最後の受理手についての王手の通知が、視界の「王手中か」と合っているか。相手の手の直後の王手の通知が無いことを
/// 「王手でなかった」と読む推論（`rl::home_knight`）は、通知だけが欠けたログでは真実を落とす。受理手の手数も自駒も
/// 合うので [`moves_contiguous`] では見つからない。最後の受理手ぶんは視界と突き合わせられるので、食い違えば使わない
/// （それより前の通知だけの欠けは見分けられない。同じ接続では着手 → 王手の順に届き、再接続は `resume::reconcile` が
/// 視界から作り直すので、通常の経路では出ない形）
pub(crate) fn check_notice_matches(log: &ObservationLog, color: Color, you_in_check: bool) -> bool {
    let events = log.events();
    let last = events.iter().rposition(|e| matches!(e, Observation::MyMove { .. } | Observation::OpponentMoved { .. }));
    let logged = match last {
        Some(i) if matches!(events[i], Observation::OpponentMoved { .. }) => {
            matches!(events.get(i + 1), Some(Observation::Check { in_check }) if *in_check == color)
        }
        // 自分の手が受理された直後・初期局面では、自玉に王手はかかっていない
        _ => false,
    };
    logged == you_in_check
}

/// 相手の反則（`OpponentFoul`）が、どれも相手の手番の中（最後の受理手が自分の手、または初期局面で相手が先手）にあるか。
/// `resume::reconcile` は、閉じた相手の手番の取りこぼした反則を自分の手番の末尾へ足すことがある（前の作り直しに失敗したとき
/// だけ。どの手番の反則だったかは分からない）。その並びでは、反則を次の相手の手に付ける数え方（v10 の `opp_seq`）がずれる
pub(crate) fn opp_fouls_in_turn(log: &ObservationLog, color: Color) -> bool {
    let mut opp_to_move = color != Color::Sente;
    for event in log.events() {
        match event {
            Observation::MyMove { .. } => opp_to_move = true,
            Observation::OpponentMoved { .. } => opp_to_move = false,
            Observation::OpponentFoul { .. } if !opp_to_move => return false,
            _ => {}
        }
    }
    true
}

struct Planes<'a> {
    buf: &'a mut [f32],
    color: Color,
}

impl Planes<'_> {
    fn at(&mut self, plane: usize, c: Coord) -> &mut f32 {
        &mut self.buf[plane * 81 + square_index(normalize(c, self.color))]
    }
    fn set(&mut self, plane: usize, c: Coord, v: f32) {
        *self.at(plane, c) = v;
    }
    fn max(&mut self, plane: usize, c: Coord, v: f32) {
        let x = self.at(plane, c);
        *x = x.max(v);
    }
    fn add(&mut self, plane: usize, c: Coord, v: f32) {
        *self.at(plane, c) += v;
    }
    fn fill(&mut self, plane: usize, v: f32) {
        self.buf[plane * 81..(plane + 1) * 81].fill(v);
    }
}

fn move_squares(usi: &str) -> Option<(Option<Coord>, Coord)> {
    match parse_usi(usi)? {
        ShogiMove::Board { from, to, .. } => Some((Some(from), to)),
        ShogiMove::Drop { to, .. } => Some((None, to)),
    }
}

/// 確定事実のプレーンのうち、観測ログを先頭からたどって求めるもの（相手玉の候補・動けない歩）の
/// 途中状態。同じ局・同じ側の観測を、ログを伸ばしながら何度も書くとき（RL の環境）に使い回すと、
/// 伸びたぶんだけ処理すれば済む（毎回たどり直すと長い対局ほど重い）。結果は使い回さないときと同じ
#[derive(Clone, Default)]
pub struct DeducedCache {
    state: Option<(Color, KingCandidates, ImmobilePawns)>,
    /// 締めた相手玉の候補（v6 の観測を書くときだけ作る。`state` を作り直すときに一緒に捨てる）
    tight: Option<KingCandidatesTight>,
    /// 同じく規則 4 込み（v8 の観測を書くときだけ作る）
    tight4: Option<KingCandidatesTight>,
    /// 同じく規則 1〜6（v9 の観測を書くときだけ作る）
    tight6: Option<KingCandidatesTight>,
    /// 同じく規則 1〜9（v10 の観測を書くときだけ作る）
    tight9: Option<KingCandidatesTight>,
    /// 相手玉がいないと最後に確かめた時点（v10 の観測を書くときだけ作る）
    free: Option<FreeTracker>,
    /// 空と確かめたマス・相手の駒を最後に見たマス（v12 の観測を書くときだけ作る）
    squares: Option<SquareMemo>,
}

/// 空と確かめたマスと、相手の駒を最後に見たマス（v12 の `E_EMPTY_FRESH` / `E_SEEN_FRESH`）の途中状態。値はどちらも
/// 「最後にそう分かった時点の相手の手数」（マスは `sq_index`）。確定した出来事だけから作る: 今の手番の反則から分かる
/// 確定占有は手番が閉じる（自分の着手が受理される）ときに記録し、今の分は [`DeducedCache::square_memo`] が出力のときだけ重ねる
#[derive(Clone)]
struct SquareMemo {
    done: usize,
    model: GameModel,
    opp_moves: u32,
    /// 今の手番の反則と、王手を受けているか
    fouls: HashSet<String>,
    in_check: bool,
    empty: [Option<u32>; 81],
    seen: [Option<u32>; 81],
}

impl SquareMemo {
    fn new(color: Color) -> Self {
        Self {
            done: 0,
            model: GameModel::new(color),
            opp_moves: 0,
            fouls: HashSet::new(),
            in_check: false,
            empty: [None; 81],
            seen: [None; 81],
        }
    }

    fn mark_empty(&mut self, c: Coord) {
        self.empty[sq_index(c)] = Some(self.opp_moves);
        self.seen[sq_index(c)] = None;
    }

    fn mark_seen(&mut self, c: Coord) {
        self.seen[sq_index(c)] = Some(self.opp_moves);
        self.empty[sq_index(c)] = None;
    }

    /// `log` の続きを処理する。`view` は同じ局・同じ側の今の視界で、過去の手番の視界を作る雛形にだけ使う
    fn advance(&mut self, view: &PlayerView, log: &ObservationLog) {
        for (i, e) in log.events().iter().enumerate().skip(self.done) {
            match e {
                Observation::MyFoul { usi, .. } => {
                    self.fouls.insert(usi.clone());
                }
                Observation::Check { in_check } if *in_check == view.your_color => self.in_check = true,
                Observation::MyMove { move_number, usi, .. } => {
                    // 手番が閉じる: この手番の反則から相手の駒がいると確定したマス（取られたマスは記録済みで、王手中の
                    // 反則からは増えない）。着手で空と分かるマスより先に記録する
                    if !self.fouls.is_empty() && !self.in_check {
                        for c in self.occupied_at_turn_end(view, &log.events()[..i], *move_number) {
                            self.mark_seen(c);
                        }
                    }
                    for v in self.model.my_pieces() {
                        if let Some(c) = parse_usi_square(&v.square) {
                            self.mark_empty(c);
                        }
                    }
                    if let Some((from, to)) = move_squares(usi) {
                        for i in 0..81 {
                            let c = Coord { file: (i % 9 + 1) as i8, rank: (i / 9 + 1) as i8 };
                            if c == to || from.is_some_and(|f| on_path(f, to, c)) {
                                self.mark_empty(c);
                            }
                        }
                    }
                    self.fouls.clear();
                    self.in_check = false;
                }
                Observation::OpponentMoved { captured_my_piece_at, .. } => {
                    self.opp_moves += 1;
                    if let Some(c) = captured_my_piece_at.as_deref().and_then(parse_usi_square) {
                        self.mark_seen(c);
                    }
                }
                _ => {}
            }
            self.model.apply(e);
        }
        self.done = log.events().len();
    }

    /// 自分の着手（適用後の手数 `move_number`）の直前の、確定占有
    fn occupied_at_turn_end(&self, view: &PlayerView, events: &[Observation], move_number: u32) -> Vec<Coord> {
        let mut then = view.clone();
        then.your_pieces = self.model.my_pieces();
        then.your_hand = self.model.my_hand();
        then.turn = view.your_color;
        then.move_number = move_number.saturating_sub(1);
        then.you_in_check = false;
        then.opponent_in_check = false;
        // 推論が見るのは直前の相手の手だけ（末尾から自分の着手まで）
        let from = events.iter().rposition(|e| matches!(e, Observation::MyMove { .. })).unwrap_or(0);
        let mut log = ObservationLog::default();
        for e in &events[from..] {
            log.record(e.clone());
        }
        deduced_facts_version(&then, &log, &self.fouls, FACTS_MASK_V12).occupied
    }
}

/// 相手玉がいないと最後に確かめた時点（v10 の `E_KING_FREE`）の途中状態。自分の手番の頭（自分の着手・反則の直前）ごとに、
/// その時点までのログで締めた相手玉の候補（規則 1〜9）を作り、候補の外のマスに「その時点の相手の手数」を記録する
struct FreeTracker {
    /// 処理し終えたイベント（候補はこの時点までのログで作るので、写しを持つ）
    prefix: ObservationLog,
    king: KingCandidatesTight,
    pawns: ImmobilePawns,
    /// `prefix` の中の相手の手の数
    opp_moves: u32,
    /// マス（`sq_index`）ごとの、最後に候補の外だった時点の相手の手数
    last_free: [Option<u32>; 81],
}

impl Clone for FreeTracker {
    fn clone(&self) -> Self {
        let mut prefix = ObservationLog::default();
        for e in self.prefix.events() {
            prefix.record(e.clone());
        }
        Self {
            prefix,
            king: self.king.clone(),
            pawns: self.pawns.clone(),
            opp_moves: self.opp_moves,
            last_free: self.last_free,
        }
    }
}

/// `FreeTracker` のマスの番号（盤の向きによらない。書くときに `Planes::set` が向きを直す）
fn sq_index(c: Coord) -> usize {
    (c.rank as usize - 1) * 9 + (c.file as usize - 1)
}

impl FreeTracker {
    fn new(color: Color) -> Self {
        Self {
            prefix: ObservationLog::default(),
            king: KingCandidatesTight::with_rules(color, RULES_V10),
            pawns: ImmobilePawns::new(color),
            opp_moves: 0,
            last_free: [None; 81],
        }
    }

    /// `prefix` の時点の、締めた相手玉の候補
    fn candidates_now(&mut self) -> std::collections::BTreeSet<Coord> {
        self.king.advance(&self.prefix);
        self.pawns.advance(&self.prefix);
        self.king.candidates(&self.prefix, &self.pawns.result())
    }

    /// `prefix` の時点の候補の外のマスに、今の相手の手数を記録する
    fn mark(&mut self) {
        let cands = self.candidates_now();
        for (i, slot) in self.last_free.iter_mut().enumerate() {
            let c = Coord { file: (i % 9 + 1) as i8, rank: (i / 9 + 1) as i8 };
            if !cands.contains(&c) {
                *slot = Some(self.opp_moves);
            }
        }
    }

    /// `log` の続きを処理する。記録するのは自分の着手・反則の直前（手番の頭）だけで、`log` の末尾の時点は記録しない
    /// （末尾は呼んだ時点で決まるので、記録すると途中状態が「いつ書いたか」で変わる。今の時点は [`DeducedCache::king_free`]
    /// が出力のときだけ重ねる）
    fn advance(&mut self, log: &ObservationLog) {
        for e in &log.events()[self.prefix.events().len()..] {
            if matches!(e, Observation::MyMove { .. } | Observation::MyFoul { .. }) {
                self.mark();
            }
            if matches!(e, Observation::OpponentMoved { .. }) {
                self.opp_moves += 1;
            }
            self.prefix.record(e.clone());
        }
    }
}

impl DeducedCache {
    /// `log` まで進めた途中状態。色が違う・ログが前回より短い（別の局）ときは作り直す
    fn advance(&mut self, color: Color, log: &ObservationLog) -> (&KingCandidates, &ImmobilePawns) {
        let stale = self
            .state
            .as_ref()
            .is_none_or(|(c, _, pawns)| *c != color || pawns.done() > log.events().len());
        if stale {
            self.state = Some((color, KingCandidates::new(color), ImmobilePawns::new(color)));
            self.tight = None;
            self.tight4 = None;
            self.tight6 = None;
            self.tight9 = None;
            self.free = None;
            self.squares = None;
        }
        let (_, king, pawns) = self.state.as_mut().expect("作った");
        king.advance(log);
        pawns.advance(log);
        (king, pawns)
    }

    /// `log` の時点の、締めた相手玉の候補（`deduce_king::opp_king_candidates_tight` と同じ。動けない歩のマスも除く）
    pub(crate) fn tight_candidates(&mut self, color: Color, log: &ObservationLog) -> std::collections::BTreeSet<Coord> {
        let locked = self.advance(color, log).1.result();
        let tight = self.tight.get_or_insert_with(|| KingCandidatesTight::new(color));
        tight.advance(log);
        tight.candidates(log, &locked)
    }

    /// `tight_candidates` の規則 4 込み（v8 の `E_KING_TIGHT4`）。**規則 1〜4 を名指しで渡す**: `KingCandidatesTight::latest`
    /// （`RULES_ALL`）は規則を足すたびに増えるので、それで作ると学習済みの v8 のネットが読む 152番の中身が後から変わる
    /// （`new` を規則 1〜3 に固定してあるのと同じ理由）。次の規則は次のエンコーダの版で別のプレーンに置く
    pub(crate) fn tight4_candidates(&mut self, color: Color, log: &ObservationLog) -> std::collections::BTreeSet<Coord> {
        const RULES_V8: u8 = KingCandidatesTight::RULE_CAPTURE
            | KingCandidatesTight::RULE_CHECK
            | KingCandidatesTight::RULE_MOVED
            | KingCandidatesTight::RULE_FOUL_OCC;
        let locked = self.advance(color, log).1.result();
        let tight = self.tight4.get_or_insert_with(|| KingCandidatesTight::with_rules(color, RULES_V8));
        tight.advance(log);
        tight.candidates(log, &locked)
    }

    /// `tight_candidates` の規則 1〜6（v9 の `E_KING_TIGHT6`）。規則は名指し（`RULES_V9`）
    pub(crate) fn tight6_candidates(&mut self, color: Color, log: &ObservationLog) -> std::collections::BTreeSet<Coord> {
        let locked = self.advance(color, log).1.result();
        let tight = self.tight6.get_or_insert_with(|| KingCandidatesTight::with_rules(color, RULES_V9));
        tight.advance(log);
        tight.candidates(log, &locked)
    }

    /// `tight_candidates` の規則 1〜9（v10 の `E_KING_TIGHT9`）。規則は名指し（`RULES_V10`）
    pub(crate) fn tight9_candidates(&mut self, color: Color, log: &ObservationLog) -> std::collections::BTreeSet<Coord> {
        let locked = self.advance(color, log).1.result();
        let tight = self.tight9.get_or_insert_with(|| KingCandidatesTight::with_rules(color, RULES_V10));
        tight.advance(log);
        tight.candidates(log, &locked)
    }

    /// v10 の `E_KING_FREE` の値（盤の向きによらない `sq_index` の順）。0.95^(最後に締めた相手玉の候補〔規則 1〜9〕の
    /// 外だった時点からの相手の手数)、一度も外になっていないマスは 0
    pub(crate) fn king_free(&mut self, color: Color, log: &ObservationLog) -> [f32; 81] {
        self.advance(color, log);
        let free = self.free.get_or_insert_with(|| FreeTracker::new(color));
        free.advance(log);
        let mut out = [0.0; 81];
        for (i, t) in free.last_free.iter().enumerate() {
            if let Some(t) = t {
                out[i] = DECAY.powi((free.opp_moves - t) as i32);
            }
        }
        // 今の時点（途中状態には残さない）
        let cands = free.candidates_now();
        for (i, v) in out.iter_mut().enumerate() {
            if !cands.contains(&Coord { file: (i % 9 + 1) as i8, rank: (i / 9 + 1) as i8 }) {
                *v = 1.0;
            }
        }
        out
    }
}

impl DeducedCache {
    /// v12 の（`E_EMPTY_FRESH`, `E_SEEN_FRESH`）の値（`sq_index` の順）。`occupied` は今の確定占有（`FACTS_MASK_V12`）で、
    /// 途中状態には残さず重ねるだけ。いま自駒がいるマスは空と確かめた側を 1 にする
    fn square_memo(&mut self, view: &PlayerView, log: &ObservationLog, occupied: &[Coord]) -> [[f32; 81]; 2] {
        self.advance(view.your_color, log);
        let memo = self.squares.get_or_insert_with(|| SquareMemo::new(view.your_color));
        memo.advance(view, log);
        let now = memo.opp_moves;
        let mut out = [memo.empty, memo.seen].map(|m| m.map(|t| t.map_or(0.0, |t| DECAY.powi((now - t) as i32))));
        for &c in occupied {
            out[0][sq_index(c)] = 0.0;
            out[1][sq_index(c)] = 1.0;
        }
        for c in view.your_pieces.iter().filter_map(|v| parse_usi_square(&v.square)) {
            out[0][sq_index(c)] = 1.0;
        }
        out
    }
}

/// from から to への直線（縦横斜め）の、両端を除く途中に x があるか
fn on_path(from: Coord, to: Coord, x: Coord) -> bool {
    let (df, dr) = (to.file - from.file, to.rank - from.rank);
    if !(df == 0 || dr == 0 || df.abs() == dr.abs()) {
        return false;
    }
    let (sf, sr) = (df.signum(), dr.signum());
    let mut c = Coord { file: from.file + sf, rank: from.rank + sr };
    while c != to {
        if c == x {
            return true;
        }
        c = Coord { file: c.file + sf, rank: c.rank + sr };
    }
    false
}

/// 縦横斜めの8方向（筋, 段）
const LINE_DIRS: [(i8, i8); 8] = [(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)];

/// 観測をテンソルへ書く。`out` の長さでエンコーダの版を選ぶ: `OBS_LEN` は v1、
/// `NUM_PLANES_DEDUCED * 81` は v2（v1 の後ろに確定事実のプレーン）、`NUM_PLANES_V3 * 81` は v3
/// （v2 の後ろに相手の持ち駒の上界と相手の反則の時系列）、`NUM_PLANES_V4 * 81` は v4（v3 の後ろに玉の移動で反則したマス）、
/// `NUM_PLANES_V5 * 81` は v5（v4 の後ろに取った駒・取られた駒の一覧）、`NUM_PLANES_V6 * 81` は v6
/// （v5 の後ろに、締めた相手玉の候補・王手からの手数・逃げた王手駒の候補・自駒の利き・自玉の筋・相手の手数の合計・
/// 相手に位置が伝わっている自駒）、`NUM_PLANES_V7 * 81` は v7（v6 の後ろに飛び駒の線の先の確定駒）、
/// `NUM_PLANES_V8 * 81` は v8（v7 の後ろに歩以外の打ちの反則・締めた相手玉の候補の規則 4 込み・初期配置の桂の居場所・
/// 相手の盤上の駒数の下界と上界）、`NUM_PLANES_V9 * 81` は v9（v8 の後ろに版 8 の推論の王手駒の候補・逃げた王手駒の候補・
/// 締めた相手玉の候補の規則 1〜6・相手の持ち駒の合計の下界と上界）、`NUM_PLANES_V10 * 81` は v10（v9 の後ろに相手玉が
/// いないと最後に確かめてからの鮮度・相手の直近の手の種類・締めた相手玉の候補の規則 1〜9）、`NUM_PLANES_V11 * 81` は
/// v11（v10 の後ろに過去の移動の反則を移動元・向きごとに・持ち越した遮り）、`NUM_PLANES_V12 * 81` は v12（v11 の後ろに
/// 空と確かめたマスの鮮度・相手の駒を最後に見たマスの鮮度・王手が消える見込み）
pub fn encode_into(
    view: &PlayerView,
    log: &ObservationLog,
    foul_tried: &HashSet<String>,
    out: &mut [f32],
) {
    encode_into_cached(view, log, foul_tried, out, &mut DeducedCache::default());
}

/// `encode_into` と同じ観測を、確定事実の途中状態 `cache` を使い回して書く。`cache` は同じ局・同じ側の
/// 観測を書くときだけ使い回すこと（局が変わったら作り直す。色が違う・ログが短くなったときは中で作り直す）
pub fn encode_into_cached(
    view: &PlayerView,
    log: &ObservationLog,
    foul_tried: &HashSet<String>,
    out: &mut [f32],
    cache: &mut DeducedCache,
) {
    assert!(
        out.len() % 81 == 0 && obs_len(out.len() / 81).is_some(),
        "観測の長さ {} に対応するエンコーダが無い",
        out.len()
    );
    let v3 = out.len() >= NUM_PLANES_V3 * 81;
    let v4 = out.len() >= NUM_PLANES_V4 * 81;
    let v5 = out.len() >= NUM_PLANES_V5 * 81;
    let v6 = out.len() >= NUM_PLANES_V6 * 81;
    let v7 = out.len() >= NUM_PLANES_V7 * 81;
    let v8 = out.len() >= NUM_PLANES_V8 * 81;
    let v9 = out.len() >= NUM_PLANES_V9 * 81;
    let v10 = out.len() >= NUM_PLANES_V10 * 81;
    let v11 = out.len() >= NUM_PLANES_V11 * 81;
    let v12 = out.len() == NUM_PLANES_V12 * 81;
    out.fill(0.0);
    let occupied = if out.len() > OBS_LEN {
        encode_deduced(view, log, foul_tried, out, cache)
    } else {
        vec![]
    };
    let color = view.your_color;
    let now = view.move_number;
    let fresh = |mn: u32| DECAY.powi(now.saturating_sub(mn) as i32);
    let mut p = Planes { buf: out, color };

    // 自駒
    for piece in &view.your_pieces {
        if let (Some(c), Some(r)) = (
            parse_usi_square(&piece.square),
            ROLES.iter().position(|&r| r == piece.role),
        ) {
            p.set(P_OWN + r, c, 1.0);
        }
    }

    // 履歴を先頭から辿る。自駒の配置（王手されたときの自玉の位置）は GameModel で追う
    let mut model = GameModel::new(color);
    let mut my_moves: Vec<&str> = vec![];
    let mut last_mn = 1u32;
    let mut gave_check_last = false;
    let initial: HashSet<Coord> = Position::initial()
        .pieces_of(color)
        .iter()
        .filter_map(|v| parse_usi_square(&v.square))
        .collect();
    let mut unmoved = initial.clone();
    // 相手の反則（v3）。反則は手番を変えないので、相手の手番の反則は `OpponentMoved` の手前に並ぶ。
    // 相手が王手を受けていた手番か = その手番の前の自分の手が王手（`gave_check_last`）
    let mut opp_fouls_pending = 0u32;
    let mut opp_fouls_last = 0u32;
    let (mut opp_fouls_checked, mut opp_fouls_free) = (0.0f32, 0.0f32);
    // 自玉の移動で反則したマス（v4）→ 最後に反則した手数。玉の手が反則になるのは「移動先に相手の利きがある」
    // ときだけ（自駒のマスへの手は候補に無い）なので、反則した時点でそのマスに相手の利きがあったことが確定する。
    // その後に玉がそのマスへ移動できたら（受理されたら）消す
    let mut king_sq = Position::initial().king_square(color);
    let mut king_fouls: Vec<(Coord, u32)> = vec![];
    // 取られた駒種ごとの、最後に取られた手数（v5）
    let mut lost_mn: [Option<u32>; 7] = [None; 7];
    // 相手の持ち駒の下界（v8）。取られたら +1、相手が駒を取らない手を指したら −1（その手が打ちだったかもしれない）
    let mut hand_lo = [0u32; 7];
    // 相手の持ち駒の合計の下界（v9）。同じ数え方を合計でする（1手で打てるのは1枚）
    let mut hand_total_lo = 0u32;
    // 王手からの手数（v6）。「自由な手」= 王手への応手でも駒取りでも王手でもない相手の手（行き先の手掛かりが無い）。
    // 王手かどうかは直後の `Check` で分かるので、いったん数えて王手だったら戻す
    let (mut gave_ever, mut got_ever) = (false, false);
    let (mut since_gave, mut free_gave, mut since_got, mut free_got) = (0u32, 0u32, 0u32, 0u32);
    let mut last_opp_free = false;
    // 逃げた王手駒の候補（v6）。`pending_check` = いま受けている王手の候補と手数（解消するまで）、
    // `checker_memo` = 最後に解消した王手の（残っている候補, 王手の時点の候補数, 手数）
    let mut last_opp_capture: Option<Coord> = None;
    // 並びは [v6 の 131番（マスク v3 相当の候補）, v9 の版 8 の推論の候補]。v9 でなければ 2つ目は作らない
    let mut pending_check: [Option<(Vec<Coord>, u32)>; 2] = [None, None];
    let mut checker_memo: [Option<(Vec<Coord>, usize, u32)>; 2] = [None, None];
    // 相手の手数の合計（v6。並びは `OC_*`）。王手かどうかは直後の `Check` で分かる
    let mut opp_counts = [0u32; 4];
    // 相手の直近の手の種類（v10）: 相手の手ごとの [駒を取った, 王手をかけた, その手番の反則数]。王手は直後の `Check` で立てる
    let mut opp_seq: Vec<[u32; OPP_SEQ_FEATURES]> = vec![];
    // 相手に位置が伝わっている自駒（v6）: [駒を取った, 王手をかけた手で動かした] ごとの（マス, その手の手数）。
    // その駒が動いたら・取られたら外す
    let mut exposed: [Vec<(Coord, u32)>; 2] = Default::default();
    // 過去の移動の反則と持ち越した遮り（v11）
    let mut foul_memo = FoulMemo::default();
    for event in log.events() {
        let lost_before = model.lost_pieces().len();
        match event {
            Observation::MyMove {
                move_number,
                usi,
                captured,
            } => {
                last_mn = *move_number;
                my_moves.push(usi);
                gave_check_last = false;
                if let (true, Some((from, to))) = (v6, move_squares(usi)) {
                    // 王手を受けていた手番の受理手 = 王手を解消した。玉以外の駒で候補のマスの駒を取って解消したなら、
                    // 取ったのが王手駒（両王手は駒取りでは解消しない）なので何も残さない
                    for k in 0..2 {
                        if let Some((cands, mn)) = pending_check[k].take() {
                            let by_king = from.is_some() && from == king_sq;
                            let took_checker = captured.is_some() && !by_king && cands.contains(&to);
                            checker_memo[k] = (!took_checker).then(|| {
                                let n = cands.len();
                                (cands, n, mn)
                            });
                        }
                        // 自駒が着地した・通り抜けたマスに、いまその駒はいない
                        if let Some((cands, _, _)) = &mut checker_memo[k] {
                            cands.retain(|&c| c != to && !from.is_some_and(|f| on_path(f, to, c)));
                        }
                    }
                    // 動いた駒の印は外す。駒を取った駒は、取ったマスにいると相手に伝わる
                    for marks in &mut exposed {
                        marks.retain(|&(c, _)| Some(c) != from && c != to);
                    }
                    if captured.is_some() {
                        exposed[0].push((to, *move_number));
                    }
                }
                if let Some((from, to)) = move_squares(usi) {
                    if let Some(from) = from {
                        unmoved.remove(&from);
                        if Some(from) == king_sq {
                            king_sq = Some(to);
                            king_fouls.retain(|&(c, _)| c != to);
                        }
                    }
                    if let Some(role) = captured {
                        p.max(P_CAP, to, fresh(*move_number));
                        if let Some(i) = hand_index(*role) {
                            p.max(P_CAP_ROLE + i, to, fresh(*move_number));
                        }
                        if let (true, Some(i)) = (v5, hand_index(unpromote_role(*role))) {
                            p.add(E_CAP_ROLE + i, to, COUNT_STEP);
                            // 歩を取った筋: 相手の歩は初めに各筋1枚で、打ち直さない限りその筋から歩が消える
                            // （相手が歩を打てる筋 = 二歩にならない筋）。通知の駒種は成りを戻したものなので、
                            // と金を取ったときも区別できず歩として数える
                            if unpromote_role(*role) == Role::Pawn {
                                for rank in 1..=9 {
                                    p.add(E_PAWN_FILE, Coord { file: to.file, rank }, COUNT_STEP);
                                }
                            }
                        }
                    }
                }
            }
            Observation::OpponentMoved {
                move_number,
                captured_my_piece_at,
            } => {
                last_mn = *move_number;
                if let Some(c) = captured_my_piece_at.as_deref().and_then(parse_usi_square) {
                    p.max(P_LOST, c, fresh(*move_number));
                    p.add(P_LOST_COUNT, c, 1.0 / 3.0);
                    unmoved.remove(&c);
                }
                // 王手からの手数（v6）
                last_opp_capture = captured_my_piece_at.as_deref().and_then(parse_usi_square);
                opp_counts[OC_MOVES] += 1;
                opp_counts[OC_CAPTURES] += last_opp_capture.is_some() as u32;
                if let Some(x) = last_opp_capture {
                    for marks in &mut exposed {
                        marks.retain(|&(c, _)| c != x);
                    }
                }
                since_gave += 1;
                since_got += 1;
                last_opp_free = !gave_check_last && last_opp_capture.is_none();
                if last_opp_free {
                    free_gave += 1;
                    free_got += 1;
                }
                if v10 {
                    let mut seq = [0u32; OPP_SEQ_FEATURES];
                    seq[OS_CAPTURE] = last_opp_capture.is_some() as u32;
                    seq[OS_FOULS] = opp_fouls_pending;
                    if opp_seq.len() == OPP_SEQ_LEN {
                        opp_seq.remove(0);
                    }
                    opp_seq.push(seq);
                }
                // 相手の手番がここで閉じる
                let w = opp_fouls_pending as f32 * fresh(*move_number);
                if gave_check_last {
                    opp_fouls_checked += w;
                } else {
                    opp_fouls_free += w;
                }
                opp_fouls_last = opp_fouls_pending;
                opp_fouls_pending = 0;
            }
            Observation::MyFoul { move_number, usi } => {
                if let Some((Some(from), to)) = move_squares(usi) {
                    if Some(from) == king_sq {
                        king_fouls.retain(|&(c, _)| c != to);
                        king_fouls.push((to, *move_number));
                    }
                }
                // 今の手番の反則は下で foul_tried から載せる（反則は手番を変えないので
                // move_number が今と同じものが今の手番）
                if *move_number != now {
                    put_foul(&mut p, P_PAST_FOUL, v8.then_some(E_DROP_FOUL + DF_PAST), usi, fresh(*move_number));
                }
            }
            Observation::Check { in_check } => {
                if *in_check == color {
                    // 直前の相手の手で王手された。自玉の位置は model が持つ（この後で apply）
                    let king = model
                        .my_pieces()
                        .into_iter()
                        .find(|v| v.role == Role::King)
                        .and_then(|v| parse_usi_square(&v.square));
                    if let Some(k) = king {
                        p.max(P_CHECKED_KING, k, fresh(last_mn));
                    }
                    if let Some(seq) = opp_seq.last_mut() {
                        seq[OS_CHECK] = 1;
                    }
                    got_ever = true;
                    since_got = 0;
                    free_got = 0;
                    opp_counts[OC_CHECKS] += 1;
                    opp_counts[OC_BOTH] += last_opp_capture.is_some() as u32;
                    if std::mem::take(&mut last_opp_free) {
                        free_gave = free_gave.saturating_sub(1); // 王手の手は相手玉の周りに使った手ではない
                    }
                    if let (true, Some(k)) = (v6, king) {
                        // 王手駒がいうるマス（この時点の自駒から。model は直前の駒取りを反映済み）
                        let own: HashSet<Coord> =
                            model.my_pieces().iter().filter_map(|v| parse_usi_square(&v.square)).collect();
                        pending_check[0] = Some((checker_squares_at(&own, k, color, last_opp_capture), last_mn));
                        if v9 {
                            let cands = checker_squares_versioned(
                                &model.my_pieces(),
                                &model.my_hand(),
                                color,
                                last_opp_capture,
                                CHECKER_MASK_V9,
                            );
                            pending_check[1] = Some((cands, last_mn));
                        }
                    }
                } else {
                    if let Some((_, to)) = my_moves.last().and_then(|u| move_squares(u)) {
                        p.max(P_GAVE_CHECK, to, fresh(last_mn));
                        exposed[1].push((to, last_mn));
                    }
                    gave_check_last = true;
                    gave_ever = true;
                    since_gave = 0;
                    free_gave = 0;
                }
            }
            // 相手のまだ閉じていない手番の反則（手番側の観測を書くときは無い）は数えない
            Observation::OpponentFoul { .. } => opp_fouls_pending += 1,
        }
        if v11 {
            foul_memo.observe(event, &model, color, now);
        }
        model.apply(event);
        // 取られた自駒の駒種は、取られる前の自駒の配置（model）から決まる。model が追えていれば、いま
        // `lost_pieces` に1件足されている（成りは戻す = 相手の持ち駒に入る駒種）
        if let (true, Observation::OpponentMoved { move_number, .. }, Some(&(c, role))) =
            (v5, event, model.lost_pieces().get(lost_before))
        {
            if let Some(i) = hand_index(unpromote_role(role)) {
                p.add(E_LOST_ROLE + i, c, COUNT_STEP);
                lost_mn[i] = Some(*move_number);
            }
        }
        if let Observation::OpponentMoved { captured_my_piece_at, .. } = event {
            match model.lost_pieces().get(lost_before) {
                Some(&(_, role)) => {
                    if let Some(i) = hand_index(unpromote_role(role)) {
                        hand_lo[i] += 1;
                        hand_total_lo += 1;
                    }
                }
                // 駒を取らない手は打ちだったかもしれない（どの駒種でも）。取ったのに model が追えなかった手は
                // 履歴の食い違いとして下で 0 へ戻す
                None if captured_my_piece_at.is_none() => {
                    for n in &mut hand_lo {
                        *n = n.saturating_sub(1);
                    }
                    hand_total_lo = hand_total_lo.saturating_sub(1);
                }
                None => {}
            }
        }
    }
    for v in &mut p.buf[P_LOST_COUNT * 81..(P_LOST_COUNT + 1) * 81] {
        *v = v.min(1.0);
    }
    if v5 {
        for v in &mut p.buf[E_LOST_ROLE * 81..NUM_PLANES_V5 * 81] {
            *v = v.min(1.0);
        }
        for (i, mn) in lost_mn.iter().enumerate() {
            if let Some(mn) = *mn {
                p.fill(E_LOST_FRESH + i, fresh(mn));
            }
        }
    }

    // 自分の着手履歴（新しい順）
    for (k, usi) in my_moves.iter().rev().take(HISTORY_MOVES).enumerate() {
        if let Some((from, to)) = move_squares(usi) {
            if let Some(from) = from {
                p.set(P_HIST + 2 * k, from, 1.0);
            }
            p.set(P_HIST + 2 * k + 1, to, 1.0);
        }
    }

    // 今の手番の反則試行
    for usi in foul_tried {
        put_foul(&mut p, P_FOUL, v8.then_some(E_DROP_FOUL + DF_NOW), usi, 1.0);
    }

    // 初期配置から動いていない自駒（今もそこに自駒がいるものだけ）
    for piece in &view.your_pieces {
        if let Some(c) = parse_usi_square(&piece.square) {
            if unmoved.contains(&c) {
                p.set(P_UNMOVED, c, 1.0);
            }
        }
    }

    // 持ち駒と相手の保有数（総数 − 自駒 − 自分の持ち駒）。平手では駒の総数が一定なので
    // 視界だけから確定し、履歴が欠けていても正しい
    let mut mine = [0u32; 7];
    for piece in &view.your_pieces {
        if let Some(i) = hand_index(unpromote_role(piece.role)) {
            mine[i] += 1;
        }
    }
    let mut hold = [0u32; 7];
    for (i, role) in HAND_ROLES.iter().enumerate() {
        let n = view.your_hand.get(role).copied().unwrap_or(0);
        let total = ROLE_TOTAL[i] as f32;
        p.fill(P_HAND + i, n as f32 / total);
        hold[i] = ROLE_TOTAL[i].saturating_sub(mine[i] + n);
        p.fill(P_OPP_HOLD + i, hold[i] as f32 / total);
    }
    let history_broken = !history_consistent(&model, view);
    let max_fouls = MAX_FOULS as f32;

    if v3 {
        // 相手の持ち駒の上界。相手の持ち駒は取った自駒からしか増えないので、取られた自駒の駒種別の数
        // （成りは戻す）が上界になる。相手の打ちは見えないので取った数からは減らせない。
        // 相手の保有数（盤上＋持ち駒）でも抑える（こちらが相手の駒を取れば下がる）。着手履歴が欠けているときは
        // 取られた駒を数え漏らしうるので、保有数だけを使う（これも上界）。
        // 欠けの判定は自駒の配置の照合（`history_broken`）だけでは足りない: 取られた自駒を取り返して打ち直すと、
        // 欠けた区間の後でも自駒の配置と持ち駒が視界と一致する（再起動後の空ログで、相手は歩を1枚持つのに
        // 上界が0になる）。受理手の手数が欠けずに今の手数まで並んでいることも確かめる
        let lost_counted = !history_broken && moves_contiguous(log, now);
        let mut lost = [0u32; 7];
        let mut sum_bound = 0u32;
        for &(_, role) in model.lost_pieces() {
            if let Some(i) = hand_index(unpromote_role(role)) {
                lost[i] += 1;
            }
        }
        for i in 0..7 {
            let bound = if lost_counted { lost[i].min(hold[i]) } else { hold[i] };
            p.fill(E_HAND + i, bound as f32 / ROLE_TOTAL[i] as f32);
            sum_bound += bound;
            if v8 {
                // 盤上の下界・上界（持ち駒の上界・下界の裏返し）。持ち駒の下界は上界を超えない
                let lo = if lost_counted { hand_lo[i].min(bound) } else { 0 };
                let total = ROLE_TOTAL[i] as f32;
                p.fill(E_OPP_BOARD + OB_LO + i, (hold[i] - bound) as f32 / total);
                p.fill(E_OPP_BOARD + OB_HI + i, (hold[i] - lo) as f32 / total);
            }
        }
        if v9 {
            // 持ち駒の合計の下界・上界。下界は上界を超えない。履歴が欠けたら下界 0・上界は保有数の和（= sum_bound）
            let lo = if lost_counted { hand_total_lo.min(sum_bound) } else { 0 };
            let cap = |n: u32| n.min(HAND_TOTAL_CAP) as f32 / HAND_TOTAL_CAP as f32;
            p.fill(E_HAND_TOTAL + HT_LO, cap(lo));
            p.fill(E_HAND_TOTAL + HT_HI, cap(sum_bound));
        }
        // 相手の反則の時系列（鮮度は相手の手番を閉じた `OpponentMoved` の手数で測る。P_LOST と同じ）
        p.fill(E_FOUL + EF_LAST, opp_fouls_last as f32 / max_fouls);
        p.fill(E_FOUL + EF_CHECKED, opp_fouls_checked / max_fouls);
        p.fill(E_FOUL + EF_FREE, opp_fouls_free / max_fouls);
    }
    // 着手履歴が欠けていると自玉の位置を追えないので書かない（違うマスを確定事実として載せない）
    if v4 && !history_broken {
        for &(c, mn) in &king_fouls {
            p.set(E_KING_FOUL, c, fresh(mn));
        }
    }

    if v6 {
        let clock = |n: u32| n.min(CLOCK_CAP) as f32 / CLOCK_CAP as f32;
        for (k, v) in [
            (CC_GAVE_EVER, gave_ever as u8 as f32),
            (CC_GAVE_MOVES, clock(since_gave)),
            (CC_GAVE_FREE, clock(free_gave)),
            (CC_GOT_EVER, got_ever as u8 as f32),
            (CC_GOT_MOVES, clock(since_got)),
            (CC_GOT_FREE, clock(free_got)),
        ] {
            p.fill(E_CHECK_CLOCK + k, v);
        }
        // 自駒だけを置いた盤（相手の駒は見えないので、飛び駒の利きは自駒にしか遮られない上界になる）
        let mut board = Position::empty(color);
        for piece in &view.your_pieces {
            if let Some(c) = parse_usi_square(&piece.square) {
                board.set(c, Some(Piece { color, role: piece.role }));
            }
        }
        let own: Vec<Coord> = board.pieces().map(|(c, _)| c).collect();
        // 締めた相手玉の候補は「相手のどの手で玉が動けたか」を1手ずつ絞るので、相手の手が1つでも欠けたログ
        // （再起動後の復帰対局・途中の取りこぼし）からは真の玉を落としうる。自駒の配置が追えていても、相手の
        // 駒を取らない手の欠けは分からないので、受理手の手数が欠けずに今の手数まで並んでいることも確かめる。
        // どちらかが崩れていたら上界（自駒のいないマス全部）を書く
        let tight_planes: &[usize] = if v10 {
            &[E_KING_TIGHT, E_KING_TIGHT4, E_KING_TIGHT6, E_KING_TIGHT9]
        } else if v9 {
            &[E_KING_TIGHT, E_KING_TIGHT4, E_KING_TIGHT6]
        } else if v8 {
            &[E_KING_TIGHT, E_KING_TIGHT4]
        } else {
            &[E_KING_TIGHT]
        };
        if !history_broken && moves_contiguous(log, now) {
            for c in cache.tight_candidates(color, log) {
                p.set(E_KING_TIGHT, c, 1.0);
            }
            if v8 {
                for c in cache.tight4_candidates(color, log) {
                    p.set(E_KING_TIGHT4, c, 1.0);
                }
            }
            if v9 {
                for c in cache.tight6_candidates(color, log) {
                    p.set(E_KING_TIGHT6, c, 1.0);
                }
            }
            if v10 {
                for c in cache.tight9_candidates(color, log) {
                    p.set(E_KING_TIGHT9, c, 1.0);
                }
            }
        } else {
            for file in 1..=9 {
                for rank in 1..=9 {
                    let c = Coord { file, rank };
                    if board.piece_at(c).is_none() {
                        for &k in tight_planes {
                            p.set(k, c, 1.0);
                        }
                    }
                }
            }
        }
        // 初期配置の桂の居場所（v8）。相手の手の欠け・自駒の食い違い・最後の相手の手の王手の通知の欠けがあれば上界
        if v8 {
            let knights = (!history_broken
                && moves_contiguous(log, now)
                && check_notice_matches(log, color, view.you_in_check))
                .then(|| crate::rl::home_knight::home_knights(color, log))
                .flatten();
            for j in 0..2 {
                match &knights {
                    Some(ks) => {
                        for &s in &ks[j].squares {
                            p.set(E_HOME_KNIGHT + j, normalize(s, color), 1.0);
                        }
                        if ks[j].maybe_outside() {
                            p.fill(E_HOME_KNIGHT + 2 + j, 1.0);
                        }
                    }
                    None => {
                        for &s in &crate::rl::home_knight::HOME_SETS[j] {
                            let real = normalize(s, color);
                            if board.piece_at(real).is_none() {
                                p.set(E_HOME_KNIGHT + j, real, 1.0);
                            }
                        }
                        p.fill(E_HOME_KNIGHT + 2 + j, 1.0);
                    }
                }
            }
        }
        // 逃げた王手駒の候補。値は 鮮度 ÷ 王手の時点の候補数（そのマスにまだいる見込みの目安）。いま自駒がいるマスは除く。
        // 着手履歴が欠けていると王手の時点の自駒が追えないので書かない。v9 の 172番は受理手の手数の並びも確かめる
        // （玉が動いて戻る手だけが欠けると今の自駒の配置は合うが、王手の時点の玉のマスを誤って真の王手駒を落とす。
        // 131番は学習済みのネットが読んでいるので条件を変えない）
        let memo8_ok = moves_contiguous(log, now);
        for (k, plane) in [(0, E_CHECKER_MEMO), (1, E_CHECKER_MEMO8)] {
            if k == 1 && !memo8_ok {
                continue;
            }
            if let (false, Some((cands, n, mn))) = (history_broken, &checker_memo[k]) {
                for &c in cands {
                    if board.piece_at(c).is_none() {
                        p.set(plane, c, fresh(*mn) / *n as f32);
                    }
                }
            }
        }
        // 王手駒がいうるマス（v9、版 8 の推論）。88番と同じく今の視界とログから（王手中でなければ空）
        if v9 && view.you_in_check {
            let checkers = deduced_facts_version(view, log, foul_tried, CHECKER_MASK_V9).checkers;
            let v = 1.0 / checkers.len().max(1) as f32;
            for c in checkers {
                p.set(E_CHECKER8, c, v);
            }
        }
        // 自駒の利き。確実な利き = 隣接か桂の跳び（未知の駒に遮られ得ない）、遮られうる利き = 飛び駒の2マス目以降
        // （最初の自駒まで。自駒のいるマスも数える = 紐）。値は枚数 × 1/3 で 3枚以上は 1
        let mut attack = [[0u8; 81]; 2];
        let at = |c: Coord| ((c.file - 1) * 9 + (c.rank - 1)) as usize;
        for &from in &own {
            let role = board.piece_at(from).expect("自駒のマス").role;
            for &d in steps(role) {
                let (df, dr) = orient(d, color);
                let c = Coord { file: from.file + df, rank: from.rank + dr };
                if on_board(c) {
                    attack[0][at(c)] += 1;
                }
            }
            for &d in rays(role) {
                let (df, dr) = orient(d, color);
                let mut c = Coord { file: from.file + df, rank: from.rank + dr };
                let mut k = 0; // 1マス目は確実、2マス目以降は遮られうる
                while on_board(c) {
                    attack[k][at(c)] += 1;
                    k = 1;
                    if board.piece_at(c).is_some() {
                        break;
                    }
                    c = Coord { file: c.file + df, rank: c.rank + dr };
                }
            }
        }
        for file in 1..=9 {
            for rank in 1..=9 {
                let sq = Coord { file, rank };
                for (k, counts) in attack.iter().enumerate() {
                    if counts[at(sq)] > 0 {
                        p.set(E_OWN_ATTACK + k, sq, (counts[at(sq)] as f32 * COUNT_STEP).min(1.0));
                    }
                }
            }
        }
        // 自玉の筋: 8方向に最初の自駒の手前までのマス（相手の飛び駒がいれば王手になる筋）と、その最初の自駒の
        // うち先に自駒でないマスが続くもの（後ろに相手の飛び駒がいればピンされていて、筋から外す手は反則になる）
        let king = view.your_pieces.iter().find(|x| x.role == Role::King).and_then(|x| parse_usi_square(&x.square));
        if let Some(k) = king {
            for (df, dr) in LINE_DIRS {
                let next = |c: Coord| Coord { file: c.file + df, rank: c.rank + dr };
                let mut c = next(k);
                while on_board(c) && board.piece_at(c).is_none() {
                    p.set(E_KING_LINE, c, 1.0);
                    c = next(c);
                }
                if on_board(c) && on_board(next(c)) && board.piece_at(next(c)).is_none() {
                    p.set(E_KING_LINE + 1, c, 1.0);
                }
            }
        }
        // 相手の手数の合計
        for (k, &n) in opp_counts.iter().enumerate() {
            p.fill(E_OPP_COUNT + k, n.min(OPP_COUNT_CAPS[k]) as f32 / OPP_COUNT_CAPS[k] as f32);
        }
        // 相手の直近の手の種類（v10）と、相手玉がいないと最後に確かめてからの鮮度（v10）。どちらも着手履歴が欠けていると
        // 並び・時点がずれるので書かない
        // 王手宣言だけの欠け（`check_notice_matches`）と、再接続で補った相手の反則が相手の手番の外にある並び
        // （`opp_fouls_in_turn`）も、王手のフラグ・反則数・候補を作る材料がずれるので書かない
        if v10
            && !history_broken
            && moves_contiguous(log, now)
            && check_notice_matches(log, color, view.you_in_check)
            && opp_fouls_in_turn(log, color)
        {
            for (k, seq) in opp_seq.iter().rev().enumerate() {
                let base = E_OPP_SEQ + OPP_SEQ_FEATURES * k;
                p.fill(base + OS_CAPTURE, seq[OS_CAPTURE] as f32);
                p.fill(base + OS_CHECK, seq[OS_CHECK] as f32);
                p.fill(base + OS_FOULS, seq[OS_FOULS].min(OPP_SEQ_FOUL_CAP) as f32 / OPP_SEQ_FOUL_CAP as f32);
            }
            let free = cache.king_free(color, log);
            for file in 1..=9 {
                for rank in 1..=9 {
                    let c = Coord { file, rank };
                    p.set(E_KING_FREE, c, free[sq_index(c)]);
                }
            }
        }
        // 過去の移動の反則と持ち越した遮り（v11）。v10 と同じく、着手履歴・王手宣言が欠けていると駒の追跡と
        // 王手中かの区別がずれるので書かない
        if v11
            && !history_broken
            && moves_contiguous(log, now)
            && check_notice_matches(log, color, view.you_in_check)
        {
            for (&(f, group, kind), &(dist, mn)) in &foul_memo.move_fouls {
                if !own.contains(&f) {
                    continue;
                }
                let base = E_MOVE_FOUL + group * MOVE_FOUL_GROUP;
                if kind < 8 {
                    p.set(base + MF_FRESH + kind, f, fresh(mn));
                    p.set(base + MF_DIST + kind, f, dist as f32 / 8.0);
                } else {
                    p.set(base + MF_KNIGHT + kind - 8, f, fresh(mn));
                }
            }
            for (seg, mn) in &foul_memo.carried {
                let v = fresh(*mn) / seg.len() as f32;
                for &c in seg {
                    p.max(E_CARRIED_BLOCK, c, v);
                }
            }
        }
        // 空と確かめたマス・相手の駒を最後に見たマス・王手が消える見込み（v12）。欠けたログで書かない条件は v11 と同じ
        if v12
            && !history_broken
            && moves_contiguous(log, now)
            && check_notice_matches(log, color, view.you_in_check)
        {
            let facts = deduced_facts_version(view, log, foul_tried, FACTS_MASK_V12);
            let memo = cache.square_memo(view, log, &facts.occupied);
            for file in 1..=9 {
                for rank in 1..=9 {
                    let c = Coord { file, rank };
                    p.set(E_EMPTY_FRESH, c, memo[0][sq_index(c)]);
                    p.set(E_SEEN_FRESH, c, memo[1][sq_index(c)]);
                }
            }
            if let (Some(k), false) = (king, facts.checkers.is_empty()) {
                let n = facts.checkers.len() as f32;
                let mut resolve = [0u32; 81];
                let mut contact = 0u32;
                for &h in &facts.checkers {
                    resolve[sq_index(h)] += 1;
                    let mut between = 0;
                    for i in 0..81 {
                        let c = Coord { file: (i % 9 + 1) as i8, rank: (i / 9 + 1) as i8 };
                        if on_path(h, k, c) {
                            resolve[i] += 1;
                            between += 1;
                        }
                    }
                    contact += (between == 0) as u32;
                }
                for (i, &m) in resolve.iter().enumerate().filter(|(_, m)| **m > 0) {
                    let c = Coord { file: (i % 9 + 1) as i8, rank: (i / 9 + 1) as i8 };
                    p.set(E_CHECK_RESOLVE + CR_SQUARE, c, m as f32 / n);
                }
                p.fill(E_CHECK_RESOLVE + CR_CONTACT, contact as f32 / n);
            }
        }
        // 相手に位置が伝わっている自駒。着手履歴が欠けていると、動いた・取られたを追えないので書かない
        if !history_broken {
            for (k, marks) in exposed.iter().enumerate() {
                for &(c, mn) in marks {
                    if board.piece_at(c).is_some() {
                        p.set(E_EXPOSED + k, c, fresh(mn));
                    }
                }
            }
        }
        // 飛び駒の線の先の確定駒（v7）。確定駒の集合は `D_OCC` と同じなので、履歴の欠けの扱いもそちらに従う
        if v7 && !occupied.is_empty() {
            for &from in &own {
                let role = board.piece_at(from).expect("自駒のマス").role;
                for &d in rays(role) {
                    let (df, dr) = orient(d, color);
                    let mut c = Coord { file: from.file + df, rank: from.rank + dr };
                    let mut dist = 1;
                    while on_board(c) && board.piece_at(c).is_none() {
                        if occupied.contains(&c) {
                            p.set(E_RAY_HIT + ray_dir_index(d), from, (9 - dist) as f32 / 8.0);
                            break;
                        }
                        c = Coord { file: c.file + df, rank: c.rank + dr };
                        dist += 1;
                    }
                }
            }
        }
    }

    // スカラー
    let scalars = [
        (S_MY_FOULS, view.fouls.you as f32 / max_fouls),
        (S_OPP_FOULS, view.fouls.opponent as f32 / max_fouls),
        (S_MY_LAST_FOUL, (view.fouls.you + 1 >= MAX_FOULS) as u8 as f32),
        (S_OPP_LAST_FOUL, (view.fouls.opponent + 1 >= MAX_FOULS) as u8 as f32),
        (S_FOULS_THIS_TURN, foul_tried.len() as f32 / max_fouls),
        (S_IN_CHECK, view.you_in_check as u8 as f32),
        (S_GAVE_CHECK_LAST, gave_check_last as u8 as f32),
        (S_MOVE_NUMBER, now as f32 / MAX_PLIES as f32),
        (S_HISTORY_BROKEN, history_broken as u8 as f32),
    ];
    for (s, v) in scalars {
        p.fill(P_SCALAR + s, v);
    }
}

/// v11 の途中状態: 過去の手番の盤上の駒の移動の反則と、原因が間の駒に絞れた飛び駒の反則（持ち越した遮り）。
/// ログを先頭から1件ずつ `observe` に通す（`model` はその観測を適用する前の自駒）
#[derive(Default)]
pub(crate) struct FoulMemo {
    /// (移動元, 組, 種類) → (距離, 反則した手数)。組は 0 = 王手中でない・1 = 王手中、種類は向き 0..8（`RAY_DIRS`）・桂 8..10
    pub(crate) move_fouls: HashMap<(Coord, usize, usize), (i8, u32)>,
    /// 持ち越した遮り: (間のマス, 反則した手数)
    pub(crate) carried: Vec<(Vec<Coord>, u32)>,
    /// この手番の王手中の飛び駒の反則のうち、移動先の駒が王手駒と分かれば遮りに絞れるもの:
    /// (移動先, 間のマス, 反則の時点の自玉, 手数)
    check_fouls: Vec<(Coord, Vec<Coord>, Coord, u32)>,
    in_check: bool,
}

impl FoulMemo {
    pub(crate) fn observe(&mut self, event: &Observation, model: &GameModel, color: Color, now: u32) {
        match event {
            Observation::MyMove { usi, captured, move_number } => {
                if let Some((from, to)) = move_squares(usi) {
                    // 王手中に飛び駒で T へ行こうとして反則し、同じ手番の受理手で T の駒を取った。その駒が反則の
                    // 時点の自玉に確かに利いていたなら王手駒で、反則の原因は間の駒（か両王手）
                    let opponent = color.other();
                    for (t, seg, k, mn) in self.check_fouls.drain(..) {
                        if captured.is_some_and(|r| t == to && surely_attacks(r, opponent, t, k)) {
                            self.carried.push((seg, mn));
                        }
                    }
                    // 反則した駒が動いた
                    self.move_fouls.retain(|&(f, _, _), _| Some(f) != from);
                    // 自駒が通り抜けたマス・駒を取らずに止まったマスに、そのとき相手の駒はいなかった。同じ手番の反則なら
                    // 相手はまだ指していないので、遮りは残りのマスにいる（そのマスだけ除く）。前の手番の反則なら遮りが
                    // 動いたのかもしれず、間のマスで駒を取ったなら取った駒が遮りだったかもしれないので、丸ごと消す
                    self.carried.retain_mut(|(seg, mn)| {
                        let emptied = |c: Coord| c == to || from.is_some_and(|f| on_path(f, to, c));
                        if !seg.iter().any(|&c| emptied(c)) {
                            return true;
                        }
                        if *mn + 1 != *move_number || (captured.is_some() && seg.contains(&to)) {
                            return false;
                        }
                        seg.retain(|&c| !emptied(c));
                        !seg.is_empty()
                    });
                }
                self.check_fouls.clear();
                self.in_check = false;
            }
            Observation::OpponentMoved { captured_my_piece_at, .. } => {
                if let Some(c) = captured_my_piece_at.as_deref().and_then(parse_usi_square) {
                    self.move_fouls.retain(|&(f, _, _), _| f != c);
                }
            }
            Observation::Check { in_check } => {
                if *in_check == color {
                    self.in_check = true;
                }
            }
            // 今の手番の反則は v1 の `P_FOUL` とマスクの領分
            Observation::MyFoul { move_number, usi } if *move_number != now => {
                self.record(model, color, usi, *move_number);
            }
            _ => {}
        }
    }

    /// 過去の手番の盤上の駒の移動の反則 `usi` を、移動元・組・向きごとの表と、原因が間の駒に絞れる飛び駒の反則
    /// （王手中でなければ `carried` へ、王手中なら同じ手番の受理手を待つ `check_fouls` へ）に積む
    fn record(&mut self, model: &GameModel, color: Color, usi: &str, move_number: u32) {
        let in_check = self.in_check;
        let Some(ShogiMove::Board { from, to, promote }) = parse_usi(usi) else { return };
        let (nf, nt) = (normalize(from, color), normalize(to, color));
        let (df, dr) = (nt.file - nf.file, nt.rank - nf.rank);
        let kind_dist = if let Some(j) = [(1, -2), (-1, -2)].iter().position(|&d| d == (df, dr)) {
            Some((8 + j, 1))
        } else if (df != 0 || dr != 0) && (df == 0 || dr == 0 || df.abs() == dr.abs()) {
            Some((ray_dir_index((df.signum(), dr.signum())), df.abs().max(dr.abs())))
        } else {
            None
        };
        let group = in_check as usize;
        if let Some((kind, dist)) = kind_dist {
            let e = self.move_fouls.entry((from, group, kind)).or_insert((dist, move_number));
            if dist < e.0 || (dist == e.0 && move_number > e.1) {
                *e = (dist, move_number);
            }
        }

        // 原因が間の駒に絞れるか: 自駒視点の候補手（その向きに利く飛び駒・間と移動先に自駒がいない・成りの指定が正しい）で、
        // 2マス以上の直線の移動で、移動元の駒がピンされえない（マスク v2 の `blocked_beyond` と同じ条件）
        let pieces: HashMap<Coord, Role> = model
            .my_pieces()
            .iter()
            .filter_map(|v| Some((parse_usi_square(&v.square)?, v.role)))
            .collect();
        let Some(&role) = pieces.get(&from) else { return };
        let Some(king) = pieces.iter().find(|(_, r)| **r == Role::King).map(|(c, _)| *c) else { return };
        let (af, ar) = (to.file - from.file, to.rank - from.rank);
        let dist = af.abs().max(ar.abs());
        if dist < 2 || !(af == 0 || ar == 0 || af.abs() == ar.abs()) {
            return;
        }
        let unit = (af.signum(), ar.signum());
        if !rays(role).iter().any(|&d| orient(d, color) == unit) {
            return;
        }
        let seg: Vec<Coord> = (1..dist)
            .map(|k| Coord { file: from.file + unit.0 * k, rank: from.rank + unit.1 * k })
            .collect();
        if pieces.contains_key(&to) || seg.iter().any(|c| pieces.contains_key(c)) {
            return;
        }
        let promotion_ok = match promotion_choice(role, from, to, color) {
            Promotion::None => !promote,
            Promotion::Forced => promote,
            Promotion::Optional => true,
        };
        if !promotion_ok {
            return;
        }
        // from が玉の筋で最初の自駒で、その筋が移動の向きと平行でなければピンされうる
        let pinnable = LINE_DIRS.iter().any(|&d| {
            let mut c = Coord { file: king.file + d.0, rank: king.rank + d.1 };
            while on_board(c) && !pieces.contains_key(&c) {
                c = Coord { file: c.file + d.0, rank: c.rank + d.1 };
            }
            c == from && d != unit && d != (-unit.0, -unit.1)
        });
        if pinnable {
            return;
        }
        if in_check {
            self.check_fouls.push((to, seg, king, move_number));
        } else {
            self.carried.push((seg, move_number));
        }
    }
}

/// `color` の駒が `from` から `to` へ確かに利くか（取って分かった駒種 `role` は成りを戻したものなので、成っていても
/// いなくても利く場合だけ）。隣のマスと桂の跳び先だけを見る（2マス以上の飛び駒の利きは間の駒が分からない）
fn surely_attacks(role: Role, color: Color, from: Coord, to: Coord) -> bool {
    let d = (to.file - from.file, to.rank - from.rank);
    let attacks = |r: Role| {
        steps(r).iter().any(|&s| orient(s, color) == d)
            || (d.0.abs() <= 1 && d.1.abs() <= 1 && rays(r).iter().any(|&s| orient(s, color) == d))
    };
    attacks(role) && promote_role(role).is_none_or(attacks)
}

/// 先手向きの方向（`board::rays` の向き = 正規化後の方向）→ v7 のプレーンの番号（`action` の行動の方向と同じ並び）
fn ray_dir_index(d: (i8, i8)) -> usize {
    RAY_DIRS.iter().position(|&x| x == d).expect("8方向のどれか")
}
/// 正規化後の8方向（`action::DIRS` と同じ並び: 前・左前・左・左後ろ・後ろ・右後ろ・右・右前。段が減るのが前、筋が増えるのが左）
pub(crate) const RAY_DIRS: [(i8, i8); 8] = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)];

/// 確定事実のプレーン（v2 の後ろ5枚）を書く。`out` は 0 で埋めてあること。相手の駒がいると確定したマス
/// （`D_OCC` に書いたもの）を返す（v7 が使う）
fn encode_deduced(
    view: &PlayerView,
    log: &ObservationLog,
    foul_tried: &HashSet<String>,
    out: &mut [f32],
    cache: &mut DeducedCache,
) -> Vec<Coord> {
    let color = view.your_color;
    let facts = deduced_facts(view, log, foul_tried);
    let mut p = Planes { buf: out, color };
    for &c in &facts.occupied {
        p.set(D_OCC, c, 1.0);
    }
    for seg in &facts.blocked {
        let v = 1.0 / seg.len() as f32;
        for &c in seg {
            p.max(D_BLOCK, c, v);
        }
    }
    if !facts.checkers.is_empty() {
        let v = 1.0 / facts.checkers.len() as f32;
        for &c in &facts.checkers {
            p.set(D_CHECKER, c, v);
        }
    }
    // deduce::opp_king_candidates / immobile_opponent_pawns と同じ（途中状態を使い回すだけ）
    let (king, pawns) = cache.advance(color, log);
    let locked = pawns.result();
    for c in king.candidates(log, &locked) {
        p.set(D_KING, c, 1.0);
    }
    for c in locked {
        p.set(D_PAWN, c, 1.0);
    }
    facts.occupied
}

/// v1 の観測（長さ `OBS_LEN`）
pub fn encode(view: &PlayerView, log: &ObservationLog, foul_tried: &HashSet<String>) -> Vec<f32> {
    encode_planes(NUM_PLANES, view, log, foul_tried)
}

/// プレーン数 `planes`（`NUM_PLANES` / `NUM_PLANES_DEDUCED` / `NUM_PLANES_V3` / `NUM_PLANES_V4` / `NUM_PLANES_V5` /
/// `NUM_PLANES_V6` / `NUM_PLANES_V7` / `NUM_PLANES_V8`）の観測。
/// 重みのヘッダのプレーン数を渡す
pub fn encode_planes(
    planes: usize,
    view: &PlayerView,
    log: &ObservationLog,
    foul_tried: &HashSet<String>,
) -> Vec<f32> {
    let len = obs_len(planes).unwrap_or_else(|| panic!("プレーン数 {planes} に対応するエンコーダが無い"));
    let mut out = vec![0.0; len];
    encode_into(view, log, foul_tried, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deduce::immobile_opponent_pawns;
    use crate::referee::{Referee, StepResult};
    use crate::rl::action::{NUM_ACTIONS, decode_usi, index_square, legal_mask};
    use rand::{Rng, SeedableRng, rngs::StdRng};

    fn plane(obs: &[f32], k: usize) -> &[f32] {
        &obs[k * 81..(k + 1) * 81]
    }

    #[test]
    fn 初期局面は先後で同じテンソルになる() {
        let referee = Referee::new();
        let s = encode(
            &referee.view(Color::Sente, [0, 0], 0),
            referee.log(Color::Sente),
            referee.foul_tried(Color::Sente),
        );
        let g = encode(
            &referee.view(Color::Gote, [0, 0], 0),
            referee.log(Color::Gote),
            referee.foul_tried(Color::Gote),
        );
        // 手数スカラー以外は完全に一致（正規化で後手も「下から攻める」形になる）
        for k in 0..NUM_PLANES {
            if k == P_SCALAR + S_MOVE_NUMBER {
                continue;
            }
            assert_eq!(plane(&s, k), plane(&g, k), "plane {k}");
        }
        // 玉は正規化後の 5九（段9・筋5）
        let king = ROLES.iter().position(|&r| r == Role::King).unwrap();
        let sq = plane(&s, P_OWN + king).iter().position(|&v| v == 1.0).unwrap();
        assert_eq!(index_square(sq), Coord { file: 5, rank: 9 });
        // 相手の保有数は初期枚数
        assert!((plane(&s, P_OPP_HOLD)[0] - 9.0 / 18.0).abs() < 1e-6);
    }

    #[test]
    fn 反則と取られたマスと保有数が載る() {
        let mut referee = Referee::new();
        // 先手 7六歩、後手 3四歩、先手 2二角成（角交換）、後手 同銀
        for usi in ["7g7f", "3c3d", "8h2b+", "3a2b"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted));
        }
        // 先手が反則（1九香→1一 は擬似合法ですらない）
        assert!(matches!(referee.step("1i1a", 0), StepResult::Foul));
        let side = Color::Sente;
        let obs = encode(
            &referee.view(side, [0, 0], 0),
            referee.log(side),
            referee.foul_tried(side),
        );
        // 取ったマス（2二）と、取られたマス（2二で成った角を取られた）
        let sq22 = square_index(Coord { file: 2, rank: 2 });
        assert!(plane(&obs, P_CAP)[sq22] > 0.0);
        assert!(plane(&obs, P_LOST)[sq22] > 0.0);
        // 今の手番の反則
        let sq11 = square_index(Coord { file: 1, rank: 1 });
        assert_eq!(plane(&obs, P_FOUL + F_TO)[sq11], 1.0);
        assert_eq!(plane(&obs, P_PAST_FOUL + F_TO)[sq11], 0.0, "今の手番の反則は過去に載らない");
        assert!((plane(&obs, P_SCALAR + S_FOULS_THIS_TURN)[0] - 0.1).abs() < 1e-6);
        // 相手の角の保有数: 初期1 + 取られた1 − 取った1 = 1
        assert!((plane(&obs, P_OPP_HOLD + 5)[0] - 0.5).abs() < 1e-6);
        // 持ち駒: 角1枚
        assert!((plane(&obs, P_HAND + 5)[0] - 0.5).abs() < 1e-6);
    }

    fn encode_side(referee: &Referee, side: Color) -> Vec<f32> {
        encode(
            &referee.view(side, [0, 0], 0),
            referee.log(side),
            referee.foul_tried(side),
        )
    }

    #[test]
    fn 王手の履歴が両者に載る() {
        let mut referee = Referee::new();
        // 7六歩・3四歩のあと 3三角（不成）で 4二 を通して後手玉 5一 に王手
        for usi in ["7g7f", "3c3d", "8h3c"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted));
        }
        let gote = encode_side(&referee, Color::Gote);
        assert_eq!(plane(&gote, P_SCALAR + S_IN_CHECK)[0], 1.0);
        // 後手の自玉 5一 は正規化で 5九
        let king_sq = square_index(Coord { file: 5, rank: 9 });
        assert!(plane(&gote, P_CHECKED_KING)[king_sq] > 0.9);
        assert_eq!(plane(&gote, P_CHECKED_KING).iter().filter(|&&v| v > 0.0).count(), 1);

        let sente = encode_side(&referee, Color::Sente);
        let sq33 = square_index(Coord { file: 3, rank: 3 });
        assert!(plane(&sente, P_GAVE_CHECK)[sq33] > 0.9);
        assert_eq!(plane(&sente, P_SCALAR + S_GAVE_CHECK_LAST)[0], 1.0);
        assert_eq!(plane(&sente, P_SCALAR + S_HISTORY_BROKEN)[0], 0.0);
    }

    #[test]
    fn 手番が変わると反則は過去の反則へ移り打ちの駒種と成りが残る() {
        let mut referee = Referee::new();
        for usi in ["7g7f", "3c3d", "8h2b+", "3a2b"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted));
        }
        // 先手: 盤上の反則（1九香→1一）・打ちの反則（角を後手の金 4一 へ）・成りの反則
        // （2八飛→2三成 は 2七歩が塞ぐので反則）
        for usi in ["1i1a", "B*4a", "2h2c+"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Foul), "{usi}");
        }
        let now = encode_side(&referee, Color::Sente);
        let sq41 = square_index(Coord { file: 4, rank: 1 });
        let sq23 = square_index(Coord { file: 2, rank: 3 });
        assert_eq!(plane(&now, P_FOUL + F_DROP + 5)[sq41], 1.0, "角の打ち反則");
        assert_eq!(plane(&now, P_FOUL + F_PROMO_TO)[sq23], 1.0, "成りの反則");
        assert_eq!(plane(&now, P_PAST_FOUL + F_DROP + 5)[sq41], 0.0);
        let v8_of = |r: &Referee| {
            encode_planes(NUM_PLANES_V8, &r.view(Color::Sente, [0, 0], 0), r.log(Color::Sente), r.foul_tried(Color::Sente))
        };
        let now8 = v8_of(&referee);
        assert_eq!(plane(&now8, E_DROP_FOUL + DF_NOW)[sq41], 1.0, "まとめた打ちの反則（今の手番）");
        assert_eq!(
            plane(&now8, E_DROP_FOUL + DF_NOW).iter().filter(|&&v| v > 0.0).count(),
            1,
            "成り・盤上の反則は載らない"
        );

        assert!(matches!(referee.step("6i7h", 0), StepResult::Accepted));
        assert!(matches!(referee.step("4a4b", 0), StepResult::Accepted));
        let later = encode_side(&referee, Color::Sente);
        assert_eq!(plane(&later, P_FOUL + F_DROP + 5)[sq41], 0.0);
        assert!(plane(&later, P_PAST_FOUL + F_DROP + 5)[sq41] > 0.8, "打ちの駒種が残る");
        assert!(plane(&later, P_PAST_FOUL + F_PROMO_TO)[sq23] > 0.8, "成りが残る");
        let sq11 = square_index(Coord { file: 1, rank: 1 });
        assert!(plane(&later, P_PAST_FOUL + F_TO)[sq11] > 0.8);
        assert_eq!(
            plane(&later, P_PAST_FOUL + F_DROP)[sq41],
            0.0,
            "歩の打ち反則とは区別される"
        );
        let later8 = v8_of(&referee);
        assert!(plane(&later8, E_DROP_FOUL + DF_PAST)[sq41] > 0.8, "まとめた打ちの反則が過去へ移る");
        assert_eq!(plane(&later8, E_DROP_FOUL + DF_PAST).iter().filter(|&&v| v > 0.0).count(), 1);
        assert!(plane(&later8, E_DROP_FOUL + DF_NOW).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn 履歴が視界と食い違えば印が立ち保有数は視界から正しく出る() {
        use crate::board::parse_usi_square;
        use crate::selfplay::StartState;
        use crate::shogi::Piece;
        let sq = |s: &str| parse_usi_square(s).unwrap();
        // 履歴なし（空ログ）で途中局面から始める = 再起動で履歴を失った状態
        let mut pos = Position::empty(Color::Sente);
        pos.set(sq("5i"), Some(Piece { color: Color::Sente, role: Role::King }));
        pos.set(sq("5a"), Some(Piece { color: Color::Gote, role: Role::King }));
        pos.set(sq("2b"), Some(Piece { color: Color::Sente, role: Role::Horse }));
        pos.set_hand(Color::Sente, Role::Bishop, 1);
        let referee = Referee::from_start(StartState {
            pos,
            logs: [ObservationLog::default(), ObservationLog::default()],
            fouls: [0, 0],
            plies: 60,
        });
        let obs = encode_side(&referee, Color::Sente);
        assert_eq!(plane(&obs, P_SCALAR + S_HISTORY_BROKEN)[0], 1.0);
        // 角: 総数2 − 盤上の馬1 − 持ち駒1 = 0、歩: 18 − 0 − 0 = 18
        assert_eq!(plane(&obs, P_OPP_HOLD + 5)[0], 0.0);
        assert_eq!(plane(&obs, P_OPP_HOLD)[0], 1.0);

        // 履歴が欠けていると自玉の位置を追えないので、玉の移動で反則したマス（v4）は書かない。
        // ログには初期位置の玉（5九）の反則が残っているが、本当の自玉がそこにいたとは限らない
        let mut log = ObservationLog::default();
        log.record(Observation::MyFoul { move_number: 59, usi: "5i5h".into() });
        let view = referee.view(Color::Sente, [0, 0], 0);
        let v4 = encode_planes(NUM_PLANES_V4, &view, &log, &HashSet::new());
        assert_eq!(plane(&v4, P_SCALAR + S_HISTORY_BROKEN)[0], 1.0);
        assert!(plane(&v4, E_KING_FOUL).iter().all(|&v| v == 0.0), "履歴が欠けた局で玉の反則マスを書いた");
        // 同じ反則でも履歴が揃っていれば書く（初期局面から玉が 5八 へ行こうとして反則）
        let fresh_ref = Referee::new();
        let view = fresh_ref.view(Color::Sente, [0, 0], 0);
        let mut log = ObservationLog::default();
        log.record(Observation::MyFoul { move_number: 1, usi: "5i5h".into() });
        let v4 = encode_planes(NUM_PLANES_V4, &view, &log, &HashSet::new());
        assert_eq!(plane(&v4, P_SCALAR + S_HISTORY_BROKEN)[0], 0.0);
        assert_eq!(plane(&v4, E_KING_FOUL)[square_index(normalize(sq("5h"), Color::Sente))], 1.0);
    }

    /// 確定事実の途中状態を使い回しても（`encode_into_cached`）、毎回たどり直すのと同じ観測になる。
    /// 両方の側を毎手番書く（手番でない側のログは自分の手で終わる = 王手宣言を待って保留する末尾の
    /// 自分の手も通る）。1つの途中状態を次の局へ持ち越すと、ログが短くなるので作り直される
    #[test]
    fn 確定事実の途中状態を使い回しても同じ観測になる() {
        let mut rng = StdRng::seed_from_u64(12);
        let mut caches = [DeducedCache::default(), DeducedCache::default()];
        // v6 は v2〜v5 を含むので、確定事実の途中状態（締めた相手玉の候補も）と v3〜v6 の足したプレーンをまとめて検査する
        let mut fresh = vec![0.0; NUM_PLANES_V6 * 81];
        let mut cached = vec![0.0; NUM_PLANES_V6 * 81];
        let mut n = 0;
        // 毎回たどり直す側は手数の2乗で重い（v6 は締めた相手玉の候補も最初からたどる）ので、局数は少なめ
        for game in 0..5 {
            let mut referee = Referee::new();
            loop {
                let side = referee.to_move();
                for (i, s) in [Color::Sente, Color::Gote].into_iter().enumerate() {
                    let view = referee.view(s, [0, 0], game);
                    let (log, tried) = (referee.log(s), referee.foul_tried(s));
                    encode_into(&view, log, tried, &mut fresh);
                    encode_into_cached(&view, log, tried, &mut cached, &mut caches[i]);
                    assert_eq!(fresh, cached, "game {game} {s:?} ログ長 {}", log.events().len());
                    n += 1;
                }
                let view = referee.view(side, [0, 0], game);
                let mask = legal_mask(&view, referee.log(side), referee.foul_tried(side));
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                if let StepResult::Ended { .. } = referee.step(&usi, 0) {
                    break;
                }
            }
        }
        println!("{n} 観測");
        assert!(n > 1000, "局面が少なすぎる: {n}");
    }

    /// 1決定点あたりのエンコード＋マスクの所要時間（自己対局の速度の上限を決める）。
    /// `cargo test --release --lib エンコードの速度 -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn エンコードの速度() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut n = 0u32;
        let mut elapsed = std::time::Duration::ZERO;
        let mut elapsed_v2 = std::time::Duration::ZERO;
        let mut elapsed_v2_cached = std::time::Duration::ZERO;
        let mut elapsed_v5_cached = std::time::Duration::ZERO;
        let mut elapsed_v6_cached = std::time::Duration::ZERO;
        let mut elapsed_v7_cached = std::time::Duration::ZERO;
        let mut elapsed_v8_cached = std::time::Duration::ZERO;
        let mut elapsed_v9_cached = std::time::Duration::ZERO;
        let mut elapsed_v10_cached = std::time::Duration::ZERO;
        let mut elapsed_v11_cached = std::time::Duration::ZERO;
        let mut elapsed_v12_cached = std::time::Duration::ZERO;
        // 使い回さない経路（`encode_planes`。`policy.rs`・`rl_search`・`review` が通る）
        let (mut elapsed_v9_fresh, mut elapsed_v10_fresh) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let mut buf = vec![0.0; OBS_LEN];
        let mut buf_v2 = vec![0.0; NUM_PLANES_DEDUCED * 81];
        let mut buf_v5 = vec![0.0; NUM_PLANES_V5 * 81];
        let mut buf_v6 = vec![0.0; NUM_PLANES_V6 * 81];
        let mut buf_v7 = vec![0.0; NUM_PLANES_V7 * 81];
        let mut buf_v8 = vec![0.0; NUM_PLANES_V8 * 81];
        let mut buf_v9 = vec![0.0; NUM_PLANES_V9 * 81];
        let mut buf_v10 = vec![0.0; NUM_PLANES_V10 * 81];
        let mut buf_v11 = vec![0.0; NUM_PLANES_V11 * 81];
        let mut buf_v12 = vec![0.0; NUM_PLANES_V12 * 81];
        for game in 0..20 {
            let mut referee = Referee::new();
            let mut caches = [DeducedCache::default(), DeducedCache::default()];
            let mut caches_v4 = [DeducedCache::default(), DeducedCache::default()];
            let mut caches_v6 = [DeducedCache::default(), DeducedCache::default()];
            let mut caches_v7 = [DeducedCache::default(), DeducedCache::default()];
            let mut caches_v8 = [DeducedCache::default(), DeducedCache::default()];
            let mut caches_v9 = [DeducedCache::default(), DeducedCache::default()];
            let mut caches_v10 = [DeducedCache::default(), DeducedCache::default()];
            let mut caches_v11 = [DeducedCache::default(), DeducedCache::default()];
            let mut caches_v12 = [DeducedCache::default(), DeducedCache::default()];
            loop {
                let side = referee.to_move();
                let view = referee.view(side, [0, 0], game);
                let t = std::time::Instant::now();
                encode_into(&view, referee.log(side), referee.foul_tried(side), &mut buf);
                let mask = legal_mask(&view, referee.log(side), referee.foul_tried(side));
                elapsed += t.elapsed();
                let t = std::time::Instant::now();
                encode_into(&view, referee.log(side), referee.foul_tried(side), &mut buf_v2);
                elapsed_v2 += t.elapsed();
                let cache = &mut caches[(side == Color::Gote) as usize];
                let t = std::time::Instant::now();
                encode_into_cached(&view, referee.log(side), referee.foul_tried(side), &mut buf_v2, cache);
                elapsed_v2_cached += t.elapsed();
                let cache = &mut caches_v4[(side == Color::Gote) as usize];
                let t = std::time::Instant::now();
                encode_into_cached(&view, referee.log(side), referee.foul_tried(side), &mut buf_v5, cache);
                elapsed_v5_cached += t.elapsed();
                let cache = &mut caches_v6[(side == Color::Gote) as usize];
                let t = std::time::Instant::now();
                encode_into_cached(&view, referee.log(side), referee.foul_tried(side), &mut buf_v6, cache);
                elapsed_v6_cached += t.elapsed();
                let cache = &mut caches_v7[(side == Color::Gote) as usize];
                let t = std::time::Instant::now();
                encode_into_cached(&view, referee.log(side), referee.foul_tried(side), &mut buf_v7, cache);
                elapsed_v7_cached += t.elapsed();
                let cache = &mut caches_v8[(side == Color::Gote) as usize];
                let t = std::time::Instant::now();
                encode_into_cached(&view, referee.log(side), referee.foul_tried(side), &mut buf_v8, cache);
                elapsed_v8_cached += t.elapsed();
                let cache = &mut caches_v9[(side == Color::Gote) as usize];
                let t = std::time::Instant::now();
                encode_into_cached(&view, referee.log(side), referee.foul_tried(side), &mut buf_v9, cache);
                elapsed_v9_cached += t.elapsed();
                let cache = &mut caches_v10[(side == Color::Gote) as usize];
                let t = std::time::Instant::now();
                encode_into_cached(&view, referee.log(side), referee.foul_tried(side), &mut buf_v10, cache);
                elapsed_v10_cached += t.elapsed();
                let cache = &mut caches_v11[(side == Color::Gote) as usize];
                let t = std::time::Instant::now();
                encode_into_cached(&view, referee.log(side), referee.foul_tried(side), &mut buf_v11, cache);
                elapsed_v11_cached += t.elapsed();
                let cache = &mut caches_v12[(side == Color::Gote) as usize];
                let t = std::time::Instant::now();
                encode_into_cached(&view, referee.log(side), referee.foul_tried(side), &mut buf_v12, cache);
                elapsed_v12_cached += t.elapsed();
                let t = std::time::Instant::now();
                std::hint::black_box(encode_planes(NUM_PLANES_V9, &view, referee.log(side), referee.foul_tried(side)));
                elapsed_v9_fresh += t.elapsed();
                let t = std::time::Instant::now();
                std::hint::black_box(encode_planes(NUM_PLANES_V10, &view, referee.log(side), referee.foul_tried(side)));
                elapsed_v10_fresh += t.elapsed();
                n += 1;
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                if let StepResult::Ended { .. } = referee.step(&usi, 0) {
                    break;
                }
            }
        }
        println!(
            "{n} 決定点、v1 のエンコード＋マスク 平均 {:.1}µs/決定点、v2 のエンコード 平均 {:.1}µs/決定点\
             （途中状態を使い回すと {:.1}µs/決定点。v5 は使い回して {:.1}µs/決定点、v6 は {:.1}µs/決定点、v7 は {:.1}µs/決定点、\
             v8 は {:.1}µs/決定点、v9 は {:.1}µs/決定点、v10 は {:.1}µs/決定点、v11 は {:.1}µs/決定点、v12 は {:.1}µs/決定点。使い回さないと v9 {:.1}µs・v10 {:.1}µs）",
            elapsed.as_secs_f64() * 1e6 / n as f64,
            elapsed_v2.as_secs_f64() * 1e6 / n as f64,
            elapsed_v2_cached.as_secs_f64() * 1e6 / n as f64,
            elapsed_v5_cached.as_secs_f64() * 1e6 / n as f64,
            elapsed_v6_cached.as_secs_f64() * 1e6 / n as f64,
            elapsed_v7_cached.as_secs_f64() * 1e6 / n as f64,
            elapsed_v8_cached.as_secs_f64() * 1e6 / n as f64,
            elapsed_v9_cached.as_secs_f64() * 1e6 / n as f64,
            elapsed_v10_cached.as_secs_f64() * 1e6 / n as f64,
            elapsed_v11_cached.as_secs_f64() * 1e6 / n as f64,
            elapsed_v12_cached.as_secs_f64() * 1e6 / n as f64,
            elapsed_v9_fresh.as_secs_f64() * 1e6 / n as f64,
            elapsed_v10_fresh.as_secs_f64() * 1e6 / n as f64
        );
    }

    /// エンコーダ v2 の前半は v1 と同じで、確定事実のプレーンは真の盤面と矛盾しない
    /// （相手の駒がいると確定したマスには相手の駒がいる・飛び越え反則の間のどれかに相手の駒がいる・
    /// 王手駒の候補に本当の王手駒が入る・相手玉の候補に本当の相手玉が入る・動けない歩は本当に相手の歩）
    #[test]
    fn 確定事実のプレーンは真の盤面と矛盾しない() {
        let mut rng = StdRng::seed_from_u64(11);
        let (mut n, mut n_occ, mut n_block, mut n_check, mut n_pawn) = (0, 0, 0, 0, 0);
        for game in 0..30 {
            let mut referee = Referee::new();
            loop {
                let side = referee.to_move();
                let view = referee.view(side, [0, 0], game);
                let (log, tried) = (referee.log(side), referee.foul_tried(side));
                let v1 = encode(&view, log, tried);
                let v2 = encode_planes(NUM_PLANES_DEDUCED, &view, log, tried);
                assert_eq!(&v2[..OBS_LEN], &v1[..], "v2 の前半は v1 と同じ");
                assert!(v2.iter().all(|v| v.is_finite() && (0.0..=3.0).contains(v)));
                let pos = referee.position();
                let opp = |c: Coord| pos.piece_at(c).filter(|p| p.color != side);
                let at = |k: usize, c: Coord| v2[k * 81 + square_index(normalize(c, side))];
                let facts = deduced_facts(&view, log, tried);
                for &c in &facts.occupied {
                    assert!(opp(c).is_some(), "game {game}: 確定した占有 {c:?} に相手の駒がいない");
                    assert_eq!(at(D_OCC, c), 1.0);
                    n_occ += 1;
                }
                for seg in &facts.blocked {
                    assert!(seg.iter().any(|&c| opp(c).is_some()), "game {game}: 遮りの間 {seg:?} が空");
                    n_block += 1;
                }
                if view.you_in_check && !facts.checkers.is_empty() {
                    let king = pos.king_square(side).unwrap();
                    let real: Vec<Coord> = pos
                        .pieces()
                        .filter(|(c, p)| p.color != side && pos.attacks(*c, king))
                        .map(|(c, _)| c)
                        .collect();
                    assert!(
                        real.iter().any(|c| facts.checkers.contains(c)),
                        "game {game}: 王手駒 {real:?} が候補 {:?} に無い",
                        facts.checkers
                    );
                    assert!(real.iter().any(|&c| at(D_CHECKER, c) > 0.0));
                    n_check += 1;
                }
                let opp_king = pos.king_square(side.other()).unwrap();
                assert_eq!(at(D_KING, opp_king), 1.0, "game {game}: 相手玉のマスが候補に無い");
                for c in immobile_opponent_pawns(side, log) {
                    assert_eq!(opp(c).map(|p| p.role), Some(Role::Pawn), "game {game}: 動けない歩 {c:?}");
                    assert_eq!(at(D_PAWN, c), 1.0);
                    n_pawn += 1;
                }
                n += 1;
                let mask = legal_mask(&view, log, tried);
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                if let StepResult::Ended { .. } = referee.step(&usi, 0) {
                    break;
                }
            }
        }
        println!("{n} 決定点: 占有 {n_occ} / 遮り {n_block} / 王手 {n_check} / 動けない歩 {n_pawn}");
        assert!(n_occ > 0 && n_block > 0 && n_check > 0, "検査が空振りしている");
    }

    /// エンコーダ v6 の前半は v5 と同じで、足した7組は審判の真実と矛盾しない:
    /// - 締めた相手玉の候補は真の相手玉を含み、元の候補（`D_KING`）の中に収まる
    /// - 王手からの手数は、審判の盤で数え直した値（王手・駒取り・王手への応手の別）と一致する
    /// - 逃げた王手駒の候補: 王手を解消した直後（相手が指す前）、取っていない真の王手駒のマスの値は
    ///   鮮度 ÷ 王手の時点の候補数（候補数は真の盤から数える）。合計は 1 以下
    /// - 自駒の利き: 確実な利きのあるマスは真の盤でも自駒が利いていて、真の盤で自駒が利いているマスは
    ///   どちらかのプレーンに値がある。値は自駒だけを置いた盤で数え直した枚数 × 1/3（上限 1）と一致する
    /// - 自玉の筋: 筋の上に自駒はおらず、王手中の真の王手駒（桂以外）は筋の上にいる。ピンされうる自駒のマスには自駒がいる
    /// - 相手の手数の合計は、審判の盤で数え直した値（王手・駒取り・王手かつ駒取り・指した手）と一致する
    /// - 相手に位置が伝わっている自駒は、審判の盤で追った「駒を取ったまま／王手をかけた手で動かしたまま、動いても
    ///   取られてもいない自駒」のマスと一致し、値は印を付けた手の手数（審判の手数）からの鮮度
    /// - 審判のログは受理手の手数が欠けない（= 締めた相手玉の候補は上界へ戻らない）
    #[test]
    fn v6の足したプレーンは真の盤面と矛盾しない() {
        let mut rng = StdRng::seed_from_u64(16);
        let idx = |c: Color| (c == Color::Gote) as usize;
        let clock = |n: u32| n.min(CLOCK_CAP) as f32 / CLOCK_CAP as f32;
        let (mut n, mut n_tight, mut n_memo, mut n_checks, mut n_free, mut n_pin, mut n_both) = (0, 0, 0, 0, 0, 0, 0);
        let mut n_exposed = [0u32; 2];
        // 自駒の利きの枚数（0, 1, 2, 3以上）ごとのマス数（[確実, 遮られうる]）
        let mut n_attack = [[0u32; 4]; 2];
        let (mut v5, mut v6) = (vec![0.0; NUM_PLANES_V5 * 81], vec![0.0; NUM_PLANES_V6 * 81]);
        for game in 0..24 {
            let mut referee = Referee::new();
            // 側ごとの数え直し: ever = [かけたことがある, 受けたことがある]、cnt = [かけてから, その自由, 受けてから, その自由]
            let mut ever = [[false; 2]; 2];
            let mut cnt = [[0u32; 4]; 2];
            // 相手の手数の合計の数え直し（側ごと。並びは `OC_*`）
            let mut total = [[0u32; 4]; 2];
            // 相手に位置が伝わっている自駒の数え直し（側ごとの [駒を取った, 王手をかけた手で動かした] のマス）
            // （マス → 印を付けた手の手数）
            let mut marks: [[std::collections::HashMap<Coord, u32>; 2]; 2] = Default::default();
            // 途中状態を使い回して書く（毎回たどり直すのと同じ観測になることは上のテストが見ている）
            let mut caches: [[DeducedCache; 2]; 2] = Default::default();
            loop {
                let side = referee.to_move();
                let pos = referee.position().clone();
                let attackers = |target: Coord, by: Color| -> Vec<Coord> {
                    pos.pieces().filter(|(c, p)| p.color == by && pos.attacks(*c, target)).map(|(c, _)| c).collect()
                };
                for s in [Color::Sente, Color::Gote] {
                    let view = referee.view(s, [0, 0], game);
                    let (log, tried) = (referee.log(s), referee.foul_tried(s));
                    let [c5, c6] = &mut caches[idx(s)];
                    encode_into_cached(&view, log, tried, &mut v5, c5);
                    encode_into_cached(&view, log, tried, &mut v6, c6);
                    assert_eq!(&v6[..NUM_PLANES_V5 * 81], &v5[..], "v6 の前半は v5 と同じ");
                    assert!(v6[NUM_PLANES_V5 * 81..].iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
                    let at = |k: usize, c: Coord| v6[k * 81 + square_index(normalize(c, s))];
                    let squares = || (1..=9).flat_map(|file| (1..=9).map(move |rank| Coord { file, rank }));
                    // 締めた相手玉の候補
                    let opp_king = pos.king_square(s.other()).unwrap();
                    assert_eq!(at(E_KING_TIGHT, opp_king), 1.0, "game {game} {s:?}: 締めた候補に相手玉が無い");
                    assert!(squares().all(|c| at(E_KING_TIGHT, c) <= at(D_KING, c)), "締めた候補が元の候補の外にある");
                    n_tight += squares().any(|c| at(E_KING_TIGHT, c) < at(D_KING, c)) as u32;
                    // 王手からの手数
                    let (e, c4) = (ever[idx(s)], cnt[idx(s)]);
                    let want = [e[0] as u8 as f32, clock(c4[0]), clock(c4[1]), e[1] as u8 as f32, clock(c4[2]), clock(c4[3])];
                    for (k, w) in want.into_iter().enumerate() {
                        let got = plane(&v6, E_CHECK_CLOCK + k);
                        assert!(got.iter().all(|v| *v == w), "game {game} {s:?}: 手数の {k}番 {} ≠ {w}", got[0]);
                    }
                    // 逃げた王手駒の候補
                    assert!(plane(&v6, E_CHECKER_MEMO).iter().sum::<f32>() <= 1.0 + 1e-4);
                    // 相手に位置が伝わっている自駒（値は印を付けた手の手数から数えた鮮度。エンコーダの P_CAP / P_GAVE_CHECK
                    // からではなく、審判の手数から直接計算する）
                    let mine = |c: Coord| pos.piece_at(c).is_some_and(|pc| pc.color == s);
                    assert!(moves_contiguous(log, view.move_number), "審判のログは手数が欠けない");
                    for k in 0..2 {
                        for c in squares() {
                            let want = match marks[idx(s)][k].get(&c) {
                                Some(&mn) => DECAY.powi((view.move_number - mn) as i32),
                                None => 0.0,
                            };
                            assert!(
                                (at(E_EXPOSED + k, c) - want).abs() < 1e-6,
                                "game {game} {s:?}: 伝わっている自駒 {k} の {c:?} {} ≠ {want}",
                                at(E_EXPOSED + k, c)
                            );
                            assert!(want == 0.0 || mine(c), "印のマスに自駒がいない");
                            n_exposed[k] += (want > 0.0) as u32;
                        }
                    }
                    // 相手の手数の合計
                    for (k, &t) in total[idx(s)].iter().enumerate() {
                        let w = t.min(OPP_COUNT_CAPS[k]) as f32 / OPP_COUNT_CAPS[k] as f32;
                        let got = plane(&v6, E_OPP_COUNT + k);
                        assert!(got.iter().all(|v| *v == w), "game {game} {s:?}: 合計の {k}番 {} ≠ {w}", got[0]);
                    }
                    // 自駒の利き
                    for c in squares() {
                        let real = pos.pieces().any(|(f, pc)| pc.color == s && f != c && pos.attacks(f, c));
                        let (sure, maybe) = (at(E_OWN_ATTACK, c) > 0.0, at(E_OWN_ATTACK + 1, c) > 0.0);
                        assert!(!sure || real, "game {game} {s:?}: 確実な利き {c:?} が真の盤に無い");
                        assert!(!real || sure || maybe, "game {game} {s:?}: 真の利き {c:?} がどちらのプレーンにも無い");
                    }
                    // 自駒の利きの値: 自駒だけを置いた盤で数え直す。確実な利き = 隣接か桂の跳び（飛び駒の1マス目は
                    // 隣接）、遮られうる利き = それ以外（飛び駒の2マス目以降）。値は枚数 × 1/3 で 3枚以上は 1
                    let mut own_only = Position::empty(s);
                    for (f, pc) in pos.pieces().filter(|(_, pc)| pc.color == s) {
                        own_only.set(f, Some(pc));
                    }
                    for c in squares() {
                        let mut count = [0u32; 2];
                        for (f, _) in own_only.pieces() {
                            if f != c && own_only.attacks(f, c) {
                                let (df, dr) = ((f.file - c.file).abs(), (f.rank - c.rank).abs());
                                let sure = (df <= 1 && dr <= 1) || (df == 1 && dr == 2);
                                count[!sure as usize] += 1;
                            }
                        }
                        for k in 0..2 {
                            let want = (count[k] as f32 * COUNT_STEP).min(1.0);
                            assert!(
                                (at(E_OWN_ATTACK + k, c) - want).abs() < 1e-6,
                                "game {game} {s:?}: 利き {k} の {c:?} {} ≠ {want}（{} 枚）",
                                at(E_OWN_ATTACK + k, c),
                                count[k]
                            );
                            n_attack[k][count[k].min(3) as usize] += 1;
                        }
                    }
                    // 自玉の筋
                    for c in squares() {
                        assert!(at(E_KING_LINE, c) == 0.0 || !mine(c), "筋の上に自駒がいる");
                        if at(E_KING_LINE + 1, c) > 0.0 {
                            assert!(mine(c), "ピンされうる自駒のマスに自駒がいない");
                            n_pin += 1;
                        }
                    }
                    if view.you_in_check {
                        let king = pos.king_square(s).unwrap();
                        for c in attackers(king, s.other()) {
                            if pos.piece_at(c).unwrap().role != Role::Knight {
                                assert_eq!(at(E_KING_LINE, c), 1.0, "game {game} {s:?}: 王手駒 {c:?} が筋の上に無い");
                            }
                        }
                    }
                    n += 1;
                }
                let view = referee.view(side, [0, 0], game);
                let in_check = view.you_in_check;
                let checkers = if in_check { attackers(pos.king_square(side).unwrap(), side.other()) } else { vec![] };
                // 王手を受けた時点の候補数（真の盤の自駒と自玉・直前に取られたマスから。エンコーダは GameModel から作る）
                let n_cands = in_check.then(|| {
                    let own: HashSet<Coord> = pos.pieces().filter(|(_, pc)| pc.color == side).map(|(c, _)| c).collect();
                    let cap = referee.log(side).events().iter().rev().find_map(|e| match e {
                        Observation::OpponentMoved { captured_my_piece_at, .. } => {
                            Some(captured_my_piece_at.as_deref().and_then(parse_usi_square))
                        }
                        _ => None,
                    });
                    crate::rl::action::checker_squares_at(&own, pos.king_square(side).unwrap(), side, cap.flatten())
                        .len()
                });
                let check_mn = pos.move_number();
                // 入力の検査に使う局面列は、現行マスクの更新で変わらないよう v3 で作る。
                let mask = crate::rl::action::legal_mask_with_version(
                    &view, referee.log(side), referee.foul_tried(side), 3,
                );
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                match referee.step(&usi, 0) {
                    StepResult::Ended { .. } => break,
                    StepResult::Accepted => {}
                    _ => continue, // 反則は手番も数え直しも変えない
                }
                let other = side.other();
                let after = referee.position();
                let count = |q: &Position, c: Color| q.pieces().filter(|(_, pc)| pc.color == c).count();
                let captured = count(after, other) < count(&pos, other);
                let gives_check = referee.view(other, [0, 0], game).you_in_check;
                let (i, j) = (idx(side), idx(other));
                let (from, to) = match parse_usi(&usi) {
                    Some(ShogiMove::Board { from, to, .. }) => (Some(from), to),
                    Some(ShogiMove::Drop { to, .. }) => (None, to),
                    None => unreachable!("受理された手は読める"),
                };
                // 動いた駒・取られた駒の印を外し、駒を取った駒・王手をかけた手で動かした駒に印を付ける
                for k in 0..2 {
                    marks[j][k].remove(&to);
                    marks[i][k].remove(&to);
                    if let Some(f) = from {
                        marks[i][k].remove(&f);
                    }
                }
                let mn = after.move_number();
                if captured {
                    marks[i][0].insert(to, mn);
                }
                if gives_check {
                    marks[i][1].insert(to, mn);
                }
                total[j][OC_MOVES] += 1;
                total[j][OC_CAPTURES] += captured as u32;
                total[j][OC_CHECKS] += gives_check as u32;
                total[j][OC_BOTH] += (captured && gives_check) as u32;
                n_both += (captured && gives_check) as u32;
                cnt[j][0] += 1;
                cnt[j][2] += 1;
                if !in_check && !captured && !gives_check {
                    cnt[j][1] += 1;
                    cnt[j][3] += 1;
                    n_free += 1;
                }
                if gives_check {
                    (ever[i][0], ever[j][1]) = (true, true);
                    (cnt[i][0], cnt[i][1], cnt[j][2], cnt[j][3]) = (0, 0, 0, 0);
                    n_checks += 1;
                }
                // 王手を解消した直後: 取っていない真の王手駒のマスに、逃げた王手駒の候補の値がある
                if in_check {
                    let view = referee.view(side, [0, 0], game);
                    let v6 = encode_planes(NUM_PLANES_V6, &view, referee.log(side), referee.foul_tried(side));
                    // 値 = 王手の手数からの鮮度 ÷ 王手の時点の候補数（取っていない王手駒のマスには自駒が着地も通過もできない）
                    let want = DECAY.powi((view.move_number - check_mn) as i32) / n_cands.unwrap() as f32;
                    for &c in &checkers {
                        if after.piece_at(c).is_some_and(|pc| pc.color == other) {
                            let v = v6[E_CHECKER_MEMO * 81 + square_index(normalize(c, side))];
                            assert!(
                                (v - want).abs() < 1e-6,
                                "game {game} {side:?}: 逃げた王手駒 {c:?} の値 {v} ≠ {want}（候補 {:?} 個）",
                                n_cands
                            );
                            n_memo += 1;
                        }
                    }
                    // v9 の 172番（版 8 の推論の候補）も、取っていない真の王手駒を落とさない。候補数は 131番以下なので
                    // 値は 131番以上（131番の部分集合であることは `v9の足したプレーンは…` が見る）
                    let v9 = encode_planes(NUM_PLANES_V9, &view, referee.log(side), referee.foul_tried(side));
                    for c in checkers {
                        if after.piece_at(c).is_some_and(|pc| pc.color == other) {
                            let v = v9[E_CHECKER_MEMO8 * 81 + square_index(normalize(c, side))];
                            assert!(
                                v >= want - 1e-6,
                                "game {game} {side:?}: 172番が逃げた王手駒 {c:?} を落とした（値 {v} < {want}）"
                            );
                        }
                    }
                }
            }
        }
        println!(
            "{n} 観測: 締めた候補が元より狭い {n_tight} / 王手 {n_checks}（うち駒取り {n_both}）/ 自由な手 {n_free} / \
             逃げた王手駒 {n_memo} / ピンされうる自駒 {n_pin} / 伝わっている自駒 {n_exposed:?}"
        );
        assert!(
            n_tight > 0 && n_checks > 0 && n_both > 0 && n_free > 0 && n_memo > 0 && n_pin > 0,
            "v6 の検査が空振りしている"
        );
        assert!(n_exposed.iter().all(|&x| x > 0), "伝わっている自駒の検査が空振りしている");
        println!("自駒の利きの枚数ごとのマス数（0, 1, 2, 3以上）: 確実 {:?} / 遮られうる {:?}", n_attack[0], n_attack[1]);
        assert!(n_attack.iter().all(|k| k.iter().all(|&x| x > 0)), "利きの枚数の検査が空振りしている");
    }

    /// v7: 飛び駒の線の先の確定駒。v7 の前半は v6 と同じで、足した 8枚は「自駒だけの盤で、自分の飛び駒から各方向へ
    /// 自駒の手前まで辿って最初に当たる `D_OCC` のマスまでの距離」を移動元のマスに (9 − 距離) / 8 で持つ
    /// （v7 の値を `D_OCC` のプレーンと真の盤から数え直す）。値のあるマスでは、真の盤でもその先に相手の駒がいる
    #[test]
    fn v7の飛び駒の線の先の確定駒は移動元に距離が載る() {
        let mut rng = StdRng::seed_from_u64(17);
        let (mut v6, mut v7) = (vec![0.0; NUM_PLANES_V6 * 81], vec![0.0; NUM_PLANES_V7 * 81]);
        // 距離ごとの印の数・そのうち真の盤で取る手が合法だった数
        let (mut hits, mut legal) = ([0u32; 9], [0u32; 9]);
        let mut n = 0u32;
        for game in 0..40 {
            let mut referee = Referee::new();
            // 途中状態は席 × 版ごとに使い回す（毎回ログを先頭からたどると debug の CI で10分かかる。
            // 使い回しても同じ観測になることは `確定事実の途中状態を使い回しても同じ観測になる` が見る）
            let mut caches: [[DeducedCache; 2]; 2] = Default::default();
            loop {
                let side = referee.to_move();
                let pos = referee.position().clone();
                for s in [Color::Sente, Color::Gote] {
                    let view = referee.view(s, [0, 0], game);
                    let (log, tried) = (referee.log(s), referee.foul_tried(s));
                    let [c6, c7] = &mut caches[(s == Color::Gote) as usize];
                    encode_into_cached(&view, log, tried, &mut v6, c6);
                    encode_into_cached(&view, log, tried, &mut v7, c7);
                    assert_eq!(&v7[..NUM_PLANES_V6 * 81], &v6[..], "v7 の前半は v6 と同じ");
                    let at = |k: usize, c: Coord| v7[k * 81 + square_index(normalize(c, s))];
                    let mine = |c: Coord| pos.piece_at(c).is_some_and(|pc| pc.color == s);
                    let mut want = vec![0.0f32; 8 * 81];
                    for (from, pc) in pos.pieces().filter(|(_, pc)| pc.color == s) {
                        for &d in rays(pc.role) {
                            let (df, dr) = orient(d, s);
                            let k = RAY_DIRS.iter().position(|&x| x == d).unwrap();
                            for dist in 1..=8i8 {
                                let c = Coord { file: from.file + df * dist, rank: from.rank + dr * dist };
                                if !on_board(c) || mine(c) {
                                    break;
                                }
                                if at(D_OCC, c) == 1.0 {
                                    want[k * 81 + square_index(normalize(from, s))] = (9 - dist) as f32 / 8.0;
                                    assert!(
                                        pos.piece_at(c).is_some_and(|pc| pc.color != s),
                                        "game {game} {s:?}: 確定駒 {c:?} に相手の駒がいない"
                                    );
                                    hits[dist as usize] += 1;
                                    let usi = crate::board::make_usi_move(from, c, false);
                                    // プレーンの番号と値は、その確定駒を取る手の行動番号（`action` の符号化。この表とは
                                    // 別に方向を決める）と合う: 種類 = 方向 × 8 + 距離 − 1、マス = 移動元
                                    assert_eq!(
                                        crate::rl::action::encode_usi(&usi, s),
                                        Some((k * 8 + dist as usize - 1) * 81 + square_index(normalize(from, s))),
                                        "game {game} {s:?}: {usi} の行動番号とプレーン {k}・距離 {dist}"
                                    );
                                    legal[dist as usize] += parse_usi(&usi).is_some_and(|m| pos.is_legal(&m)) as u32;
                                    break;
                                }
                            }
                        }
                    }
                    assert_eq!(&v7[E_RAY_HIT * 81..], &want[..], "game {game} {s:?}: 線の先の確定駒");
                    n += 1;
                }
                let view = referee.view(side, [0, 0], game);
                let mask = crate::rl::action::legal_mask_with_version(
                    &view, referee.log(side), referee.foul_tried(side), 3,
                );
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                if let StepResult::Ended { .. } = referee.step(&usi, 0) {
                    break;
                }
            }
        }
        println!("{n} 観測: 距離ごとの印 {:?} / うち真の盤で取れた {:?}", &hits[1..], &legal[1..]);
        assert!(hits[1] > 0 && hits[2..].iter().sum::<u32>() > 0, "v7 の検査が空振りしている");
    }

    /// v8: 歩以外の打ちの反則。v8 の前半は v7 と同じで、足した 2枚は v1 の反則の組の歩以外の打ち先 6駒種
    /// （`DROP_ROLE_PLANES`）のマスごとの最大。あわせて「駒種は要らない」の前提を真の盤で確かめる: 歩以外の駒を打って
    /// 反則になったマスには、行き所のある他の歩以外の駒種を打っても必ず反則になる（原因は打ち先の占有か、王手を防いで
    /// いないかで、どちらもマスだけで決まる）。歩は打ち歩詰めがあるので、空いたマスでも反則になりうる
    #[test]
    fn v8の歩以外の打ちの反則は駒種をまとめても情報を失わない_規則4の候補は真の玉を含む() {
        let mut rng = StdRng::seed_from_u64(23);
        let (mut v7, mut v8) = (vec![0.0; NUM_PLANES_V7 * 81], vec![0.0; NUM_PLANES_V8 * 81]);
        // 歩以外の打ちの反則の数・他の駒種でも反則と確かめた (駒種, マス) の数・歩の打ちの反則のうち空いたマスだったもの
        let (mut fouls, mut checked, mut pawn_empty) = (0u32, 0u32, 0u32);
        let mut marks = [0u32; 2];
        let mut narrower = 0u32;
        for game in 0..30 {
            let mut referee = Referee::new();
            let mut caches: [[DeducedCache; 2]; 2] = Default::default();
            loop {
                let side = referee.to_move();
                for s in [Color::Sente, Color::Gote] {
                    let view = referee.view(s, [0, 0], game);
                    let (log, tried) = (referee.log(s), referee.foul_tried(s));
                    let [c7, c8] = &mut caches[(s == Color::Gote) as usize];
                    encode_into_cached(&view, log, tried, &mut v7, c7);
                    encode_into_cached(&view, log, tried, &mut v8, c8);
                    assert_eq!(&v8[..NUM_PLANES_V7 * 81], &v7[..], "v8 の前半は v7 と同じ");
                    // 規則 4 込みの候補は、規則 1〜3 の候補（124番）の中にあり、真の相手玉を含む
                    let opp_king = referee.position().king_square(s.other()).unwrap();
                    let tight4 = |c: Coord| v8[E_KING_TIGHT4 * 81 + square_index(normalize(c, s))];
                    assert_eq!(tight4(opp_king), 1.0, "game {game} {s:?}: 規則 4 込みの候補に真の相手玉が無い");
                    for sq in 0..81 {
                        assert!(v8[E_KING_TIGHT4 * 81 + sq] <= v8[E_KING_TIGHT * 81 + sq], "game {game} {s:?}: 124番の外");
                        narrower += (v8[E_KING_TIGHT4 * 81 + sq] < v8[E_KING_TIGHT * 81 + sq]) as u32;
                    }
                    for (k, roles) in DROP_ROLE_PLANES.iter().enumerate() {
                        for sq in 0..81 {
                            let want = roles.iter().map(|&r| v8[r * 81 + sq]).fold(0.0f32, f32::max);
                            assert_eq!(v8[(E_DROP_FOUL + k) * 81 + sq], want, "game {game} {s:?}: 組 {k} のマス {sq}");
                            marks[k] += (want > 0.0) as u32;
                        }
                    }
                    // 初期配置の桂の居場所は `home_knights` をそのまま書いたもの（正規化座標のマス）
                    let ks = crate::rl::home_knight::home_knights(s, log).expect("審判のログは自駒と食い違わない");
                    for j in 0..2 {
                        let want: Vec<f32> =
                            (0..81).map(|i| ks[j].squares.contains(&index_square(i)) as u8 as f32).collect();
                        assert_eq!(plane(&v8, E_HOME_KNIGHT + j), &want[..], "game {game} {s:?}: 桂 {j}");
                        let out = ks[j].maybe_outside() as u8 as f32;
                        assert!(plane(&v8, E_HOME_KNIGHT + 2 + j).iter().all(|&v| v == out), "game {game} {s:?}: 桂 {j}");
                    }
                }
                let view = referee.view(side, [0, 0], game);
                // 局面列が現行マスクの更新で変わらないよう v3 で作る（上の v6 の検査と同じ。下の件数の assert が
                // マスクの版を上げただけで落ちないようにする）
                let mask = crate::rl::action::legal_mask_with_version(
                    &view, referee.log(side), referee.foul_tried(side), 3,
                );
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                let before = referee.position().clone();
                match referee.step(&usi, 0) {
                    StepResult::Foul => {
                        let Some(ShogiMove::Drop { role, to }) = parse_usi(&usi) else { continue };
                        if role == Role::Pawn {
                            pawn_empty += before.piece_at(to).is_none() as u32;
                            continue;
                        }
                        fouls += 1;
                        for other in HAND_ROLES.into_iter().filter(|&r| r != Role::Pawn && r != role) {
                            if crate::board::dead_end_rank(other, to.rank, side) {
                                continue;
                            }
                            let mut pos = before.clone();
                            pos.set_hand(side, other, pos.hand_count(side, other).max(1));
                            assert!(
                                !pos.is_legal(&ShogiMove::Drop { role: other, to }),
                                "game {game}: {usi} は反則なのに {other:?} なら打てる"
                            );
                            checked += 1;
                        }
                    }
                    StepResult::Ended { .. } => break,
                    _ => {}
                }
            }
        }
        println!(
            "歩以外の打ちの反則 {fouls} 回（他の駒種 {checked} 通りも反則）・歩の打ちの反則で空いたマス {pawn_empty} 回 / \
             印のあるマス 今の手番 {} ・過去 {} / 規則 4 で候補から外れたマス {narrower}",
            marks[0], marks[1]
        );
        assert!(fouls > 0 && checked > 0 && marks.iter().all(|&m| m > 0), "v8 の検査が空振りしている");
        // 規則 4 が1回も効かないと、152番の検査は 124番の写しでも通ってしまう
        assert!(narrower > 0, "規則 4 で候補が1マスも外れていない（152番の検査が空振りしている）");
    }

    /// v9: 前半は v8 と同じ。版 8 の推論の王手駒の候補は 88番の中にあって真の王手駒を含み、逃げた王手駒の候補は 131番の中、
    /// 規則 1〜6 の相手玉の候補は 152番の中にあって真の相手玉を含む。持ち駒の合計の下界・上界は真の持ち駒の合計を挟み、
    /// 下界は駒種ごとの下界の和以上。どれも1回は元の版より締まること（写しでも通る空振りを防ぐ）
    #[test]
    fn v9の足したプレーンは元の版より狭く真の盤面と矛盾しない() {
        let mut rng = StdRng::seed_from_u64(29);
        let (mut v8, mut v9) = (vec![0.0; NUM_PLANES_V8 * 81], vec![0.0; NUM_PLANES_V9 * 81]);
        // 元の版より締まったマス・決定点の数: [王手駒, 逃げた王手駒, 相手玉, 持ち駒の合計の下界]
        let mut narrower = [0u32; 4];
        let mut in_check = 0u32;
        for game in 0..30 {
            let mut referee = Referee::new();
            let mut caches: [[DeducedCache; 2]; 2] = Default::default();
            loop {
                let side = referee.to_move();
                let pos = referee.position().clone();
                for s in [Color::Sente, Color::Gote] {
                    let view = referee.view(s, [0, 0], game);
                    let (log, tried) = (referee.log(s), referee.foul_tried(s));
                    let [c8, c9] = &mut caches[(s == Color::Gote) as usize];
                    encode_into_cached(&view, log, tried, &mut v8, c8);
                    encode_into_cached(&view, log, tried, &mut v9, c9);
                    assert_eq!(&v9[..NUM_PLANES_V8 * 81], &v8[..], "v9 の前半は v8 と同じ");
                    let at = |k: usize, c: Coord| v9[k * 81 + square_index(normalize(c, s))];
                    // 王手駒の候補
                    if view.you_in_check {
                        in_check += 1;
                        let king = pos.king_square(s).unwrap();
                        for (c, pc) in pos.pieces() {
                            if pc.color != s && pos.attacks(c, king) && at(D_CHECKER, c) > 0.0 {
                                assert!(at(E_CHECKER8, c) > 0.0, "game {game} {s:?}: 真の王手駒 {c:?} を落とした");
                            }
                        }
                    }
                    for (new, old, k) in
                        [(E_CHECKER8, D_CHECKER, 0), (E_CHECKER_MEMO8, E_CHECKER_MEMO, 1), (E_KING_TIGHT6, E_KING_TIGHT4, 2)]
                    {
                        for sq in 0..81 {
                            let (a, b) = (v9[new * 81 + sq] > 0.0, v9[old * 81 + sq] > 0.0);
                            assert!(!a || b, "game {game} {s:?}: {new} 番が {old} 番の外 (マス {sq})");
                            narrower[k] += (b && !a) as u32;
                        }
                    }
                    let opp_king = pos.king_square(s.other()).unwrap();
                    assert_eq!(at(E_KING_TIGHT6, opp_king), 1.0, "game {game} {s:?}: 規則 1〜6 の候補に真の相手玉が無い");
                    // 持ち駒の合計
                    let cap = HAND_TOTAL_CAP as f32;
                    let lo = (plane(&v9, E_HAND_TOTAL + HT_LO)[0] * cap).round() as u32;
                    let hi = (plane(&v9, E_HAND_TOTAL + HT_HI)[0] * cap).round() as u32;
                    let truth: u32 = HAND_ROLES.iter().map(|&r| pos.hand_count(s.other(), r) as u32).sum();
                    assert!(lo <= truth.min(HAND_TOTAL_CAP), "game {game} {s:?}: 下界 {lo} > 真 {truth}");
                    assert!(truth.min(HAND_TOTAL_CAP) <= hi, "game {game} {s:?}: 上界 {hi} < 真 {truth}");
                    let mut sum_lo = 0u32;
                    let mut sum_hi = 0u32;
                    for i in 0..7 {
                        let total = ROLE_TOTAL[i] as f32;
                        let hold = (plane(&v9, P_OPP_HOLD + i)[0] * total).round() as u32;
                        let board_hi = (plane(&v9, E_OPP_BOARD + OB_HI + i)[0] * total).round() as u32;
                        sum_lo += hold - board_hi;
                        sum_hi += (plane(&v9, E_HAND + i)[0] * total).round() as u32;
                    }
                    assert_eq!(hi, sum_hi.min(HAND_TOTAL_CAP), "game {game} {s:?}: 上界は駒種ごとの上界の和");
                    assert!(lo >= sum_lo.min(HAND_TOTAL_CAP), "game {game} {s:?}: 下界 {lo} < 駒種ごとの和 {sum_lo}");
                    narrower[3] += (lo > sum_lo) as u32;
                }
                let view = referee.view(side, [0, 0], game);
                let mask = crate::rl::action::legal_mask_with_version(
                    &view, referee.log(side), referee.foul_tried(side), 3,
                );
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                if let StepResult::Ended { .. } = referee.step(&usi, 0) {
                    break;
                }
            }
        }
        println!("王手中 {in_check} 観測 / 元の版より締まった: 王手駒のマス {} ・逃げた王手駒のマス {} ・相手玉のマス {} ・\
                  持ち駒の合計の下界が上がった観測 {}", narrower[0], narrower[1], narrower[2], narrower[3]);
        assert!(narrower.iter().all(|&n| n > 0), "v9 の検査が空振りしている: {narrower:?}");
    }

    /// v10: 前半は v9 と同じ。相手玉がいないと確かめてからの鮮度は、値 1 のマスが今の規則 1〜9 の候補のちょうど外で、
    /// 真の相手玉のマスは 1 未満。候補の中にも 0 と 1 の間の値が入ること（空振りを防ぐ）。相手の直近の手の種類は、
    /// 審判の盤から数えた [駒を取った, 王手をかけた, その手番の反則数] と一致する。締めた相手玉の候補の規則 1〜9 は
    /// 規則 1〜9 の候補そのもので、規則 1〜6（173番）の中に収まり、真の相手玉を落とさない。173番より締まる観測があること
    #[test]
    fn v10の足したプレーンは真の盤面と矛盾しない() {
        let mut rng = StdRng::seed_from_u64(31);
        let (mut v9, mut v10) = (vec![0.0; NUM_PLANES_V9 * 81], vec![0.0; NUM_PLANES_V10 * 81]);
        let (mut graded, mut king_seen, mut narrower9) = (0u32, 0u32, 0u32);
        for game in 0..30 {
            let mut referee = Referee::new();
            let mut caches: [[DeducedCache; 2]; 2] = Default::default();
            // 指した側ごとの手の種類（審判の盤から）。今の手番の反則数は手番が閉じるまで数える
            let mut seq: [Vec<[u32; OPP_SEQ_FEATURES]>; 2] = Default::default();
            let mut fouls_now = 0u32;
            loop {
                let side = referee.to_move();
                for s in [Color::Sente, Color::Gote] {
                    let view = referee.view(s, [0, 0], game);
                    let (log, tried) = (referee.log(s), referee.foul_tried(s));
                    let [c9, c10] = &mut caches[(s == Color::Gote) as usize];
                    encode_into_cached(&view, log, tried, &mut v9, c9);
                    encode_into_cached(&view, log, tried, &mut v10, c10);
                    assert_eq!(&v10[..NUM_PLANES_V9 * 81], &v9[..], "v10 の前半は v9 と同じ");
                    // 鮮度
                    let mut kc = KingCandidatesTight::with_rules(s, RULES_V10);
                    kc.advance(log);
                    let cands = kc.candidates(log, &immobile_opponent_pawns(s, log));
                    for file in 1..=9 {
                        for rank in 1..=9 {
                            let c = Coord { file, rank };
                            let v = v10[E_KING_FREE * 81 + square_index(normalize(c, s))];
                            assert_eq!(v == 1.0, !cands.contains(&c), "game {game} {s:?} {c:?}: 値 {v}");
                            graded += (v > 0.0 && v < 1.0) as u32;
                            // 締めた相手玉の候補の規則 1〜9
                            let sq = square_index(normalize(c, s));
                            let (t9, t6) = (v10[E_KING_TIGHT9 * 81 + sq], v10[E_KING_TIGHT6 * 81 + sq]);
                            assert_eq!(t9 == 1.0, cands.contains(&c), "game {game} {s:?} {c:?}: 規則 1〜9 の候補と違う");
                            assert!(t9 <= t6, "game {game} {s:?} {c:?}: 規則 1〜9 の候補が規則 1〜6 の外");
                            narrower9 += (t6 > t9) as u32;
                        }
                    }
                    let opp_king = referee.position().king_square(s.other()).unwrap();
                    let v = v10[E_KING_FREE * 81 + square_index(normalize(opp_king, s))];
                    assert!(v < 1.0, "game {game} {s:?}: 真の相手玉のマスが今の候補の外");
                    assert_eq!(v10[E_KING_TIGHT9 * 81 + square_index(normalize(opp_king, s))], 1.0,
                               "game {game} {s:?}: 規則 1〜9 の候補に真の相手玉が無い");
                    king_seen += (v > 0.0) as u32;
                    // 相手の直近の手の種類
                    let theirs = &seq[(s.other() == Color::Gote) as usize];
                    for k in 0..OPP_SEQ_LEN {
                        let want = theirs.iter().rev().nth(k).copied().unwrap_or([0; OPP_SEQ_FEATURES]);
                        let base = E_OPP_SEQ + OPP_SEQ_FEATURES * k;
                        assert_eq!(plane(&v10, base + OS_CAPTURE)[0], want[OS_CAPTURE] as f32, "game {game} {s:?} {k}手前");
                        assert_eq!(plane(&v10, base + OS_CHECK)[0], want[OS_CHECK] as f32, "game {game} {s:?} {k}手前");
                        let fouls = want[OS_FOULS].min(OPP_SEQ_FOUL_CAP) as f32 / OPP_SEQ_FOUL_CAP as f32;
                        assert_eq!(plane(&v10, base + OS_FOULS)[0], fouls, "game {game} {s:?} {k}手前");
                    }
                }
                let view = referee.view(side, [0, 0], game);
                let mask = legal_mask(&view, referee.log(side), referee.foul_tried(side));
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                let before = referee.position().clone();
                let to = move_squares(&usi).map(|(_, to)| to);
                let result = referee.step(&usi, 0);
                let accepted = match result {
                    StepResult::Accepted => true,
                    StepResult::Foul => false,
                    StepResult::Ended { .. } => break,
                };
                if !accepted {
                    fouls_now += 1;
                    continue;
                }
                let after = referee.position();
                let captured = to.is_some_and(|c| before.piece_at(c).is_some_and(|pc| pc.color != side));
                let king = after.king_square(side.other()).unwrap();
                let check = after.pieces().any(|(c, pc)| pc.color == side && after.attacks(c, king));
                seq[(side == Color::Gote) as usize].push([captured as u32, check as u32, std::mem::take(&mut fouls_now)]);
            }
        }
        println!("候補の中で 0 と 1 の間の値が入ったマス {graded}・真の相手玉のマスが 0 でない観測 {king_seen}・\
                  規則 1〜6 より締まったマス {narrower9}");
        assert!(graded > 0 && king_seen > 0, "v10 の鮮度の検査が空振りしている");
        assert!(narrower9 > 0, "v10 の規則 1〜9 の候補の検査が空振りしている");
    }

    /// v11: 前半は v10 と同じ。過去の移動の反則は、審判の側で数えた「反則した駒がまだ移動元にいる過去の手番の盤上の反則」と
    /// 一致する（移動元・王手中かの組・向き・最も近い距離・その鮮度）。持ち越した遮りは、原因を間の駒に絞った反則の時点の
    /// 真の盤で間のマスに相手の駒がいた（王手中の反則は両王手だった場合を除く）
    /// debug では約2分かかるので外し、CI の release のステップ（test.yml）で回す
    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn v11の足したプレーンは真の盤面と矛盾しない() {
        let mut rng = StdRng::seed_from_u64(41);
        let (mut v10, mut v11) = (vec![0.0; NUM_PLANES_V10 * 81], vec![0.0; NUM_PLANES_V11 * 81]);
        let (mut entries, mut check_entries, mut free_clauses, mut check_clauses, mut double_checks) = (0, 0, 0, 0, 0);
        for game in 0..8 {
            let mut referee = Referee::new();
            // 側ごとの過去の盤上の反則: (移動元, 移動先, 王手中だったか, 手数)。駒が動いた・取られたら消す
            let mut fouls: [Vec<(Coord, Coord, bool, u32)>; 2] = Default::default();
            // 反則の時点の真実: (側, 手数) → (相手の駒がいたマス, 王手中か, 両王手か)
            let mut truth: HashMap<(Color, u32), (HashSet<Coord>, bool, bool)> = HashMap::new();
            loop {
                let side = referee.to_move();
                for s in [Color::Sente, Color::Gote] {
                    let view = referee.view(s, [0, 0], game);
                    let (log, tried) = (referee.log(s), referee.foul_tried(s));
                    encode_into(&view, log, tried, &mut v11);
                    let now = view.move_number;
                    // 前半の照合は重い（v10 をもう一度書く）ので間引く
                    if now % 8 == 0 {
                        encode_into(&view, log, tried, &mut v10);
                        assert_eq!(&v11[..NUM_PLANES_V10 * 81], &v10[..], "v11 の前半は v10 と同じ");
                    }
                    // 過去の移動の反則（審判の側の記録から作り直す）
                    let mut want: HashMap<(Coord, usize, usize), (i8, u32)> = HashMap::new();
                    for &(f, t, chk, mn) in &fouls[(s == Color::Gote) as usize] {
                        if mn == now {
                            continue;
                        }
                        let (nf, nt) = (normalize(f, s), normalize(t, s));
                        let (df, dr) = (nt.file - nf.file, nt.rank - nf.rank);
                        let (kind, dist) = match (df, dr) {
                            (1, -2) => (8, 1),
                            (-1, -2) => (9, 1),
                            _ => (ray_dir_index((df.signum(), dr.signum())), df.abs().max(dr.abs())),
                        };
                        let e = want.entry((f, chk as usize, kind)).or_insert((dist, mn));
                        if dist < e.0 || (dist == e.0 && mn > e.1) {
                            *e = (dist, mn);
                        }
                    }
                    entries += want.len();
                    check_entries += want.keys().filter(|k| k.1 == 1).count();
                    let fresh = |mn: u32| DECAY.powi((now - mn) as i32);
                    for g in 0..2 {
                        for kind in 0..10 {
                            let (fp, dp) = if kind < 8 {
                                (E_MOVE_FOUL + g * MOVE_FOUL_GROUP + MF_FRESH + kind, Some(E_MOVE_FOUL + g * MOVE_FOUL_GROUP + MF_DIST + kind))
                            } else {
                                (E_MOVE_FOUL + g * MOVE_FOUL_GROUP + MF_KNIGHT + kind - 8, None)
                            };
                            for i in 0..81 {
                                let c = normalize(index_square(i), s);
                                let w = want.get(&(c, g, kind));
                                assert_eq!(plane(&v11, fp)[i], w.map_or(0.0, |&(_, mn)| fresh(mn)), "game {game} {s:?} {c:?} 組{g} 種類{kind}: 鮮度");
                                if let Some(dp) = dp {
                                    assert_eq!(plane(&v11, dp)[i], w.map_or(0.0, |&(d, _)| d as f32 / 8.0), "game {game} {s:?} {c:?} 組{g} 種類{kind}: 距離");
                                }
                            }
                        }
                    }
                    // 持ち越した遮り: 途中状態を同じ規約で作り直し、絞った反則ごとに真実と照合する
                    let mut memo = FoulMemo::default();
                    let mut model = GameModel::new(s);
                    for e in log.events() {
                        memo.observe(e, &model, s, now);
                        model.apply(e);
                    }
                    let mut want_block = [0.0f32; 81];
                    for (seg, mn) in &memo.carried {
                        let &(ref occupied, chk, double) = truth.get(&(s, *mn)).expect("反則の記録");
                        // 同じ手番の受理手で狭めた後のマスにも、反則の時点で相手の駒がいる
                        let blocked = seg.iter().any(|c| occupied.contains(c));
                        if chk {
                            check_clauses += 1;
                            double_checks += (!blocked) as u32;
                            assert!(blocked || double, "game {game} {s:?} {mn}手目 {seg:?}: 王手中の反則の間に相手の駒が無く、両王手でもない");
                        } else {
                            free_clauses += 1;
                            assert!(blocked, "game {game} {s:?} {mn}手目 {seg:?}: 間に相手の駒が無い");
                        }
                        for &c in seg {
                            let i = square_index(normalize(c, s));
                            want_block[i] = want_block[i].max(fresh(*mn) / seg.len() as f32);
                        }
                    }
                    assert_eq!(plane(&v11, E_CARRIED_BLOCK), &want_block[..], "game {game} {s:?}: 持ち越した遮りのプレーン");
                }
                // 半分は真実を見て王手（なければ駒取り）を選ぶ（王手中の反則と王手駒の取りを増やす）。残りはマスク内から一様に
                let view = referee.view(side, [0, 0], game);
                let pos = referee.position().clone();
                let legal = pos.legal_moves();
                let forcing: Vec<&ShogiMove> = legal
                    .iter()
                    .filter(|mv| {
                        let mut p = pos.clone();
                        let captured = p.play_unchecked(mv).is_some();
                        captured || p.in_check(side.other())
                    })
                    .collect();
                let usi = if !forcing.is_empty() && rng.random_bool(0.5) {
                    forcing[rng.random_range(0..forcing.len())].to_usi()
                } else {
                    let mask = legal_mask(&view, referee.log(side), referee.foul_tried(side));
                    let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                    if actions.is_empty() {
                        break;
                    }
                    decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap()
                };
                let mn = view.move_number;
                let me = (side == Color::Gote) as usize;
                let result = referee.step(&usi, 0);
                match result {
                    StepResult::Ended { .. } => break,
                    StepResult::Foul => {
                        if let Some(ShogiMove::Board { from, to, .. }) = parse_usi(&usi) {
                            let king = pos.king_square(side).unwrap();
                            let checkers = pos.pieces().filter(|&(c, pc)| pc.color != side && pos.attacks(c, king)).count();
                            fouls[me].push((from, to, checkers > 0, mn));
                            let occupied = pos.pieces().filter(|(_, pc)| pc.color != side).map(|(c, _)| c).collect();
                            truth.insert((side, mn), (occupied, checkers > 0, checkers > 1));
                        }
                    }
                    StepResult::Accepted => {
                        if let Some((from, to)) = move_squares(&usi) {
                            fouls[me].retain(|&(f, ..)| Some(f) != from);
                            // 相手の駒を取ったなら、そこで反則した相手の駒は取られた
                            if pos.piece_at(to).is_some_and(|pc| pc.color != side) {
                                fouls[1 - me].retain(|&(f, ..)| f != to);
                            }
                        }
                    }
                }
            }
        }
        println!("過去の移動の反則 {entries}（うち王手中 {check_entries}）・持ち越した遮り: 王手中でない {free_clauses}・\
                  王手中 {check_clauses}（うち両王手 {double_checks}）");
        assert!(entries > 0 && check_entries > 0, "過去の移動の反則の検査が空振りしている");
        // 王手中の反則から絞る形（移動先の王手駒を同じ手番で取る）はランダムな対局ではほとんど出ないので、
        // `v11は王手中の反則を王手駒を取ってから絞る` で検査する
        assert!(free_clauses > 0, "持ち越した遮りの検査が空振りしている");
    }

    /// v11 の持ち越した遮り: 王手中の飛び駒の反則は、同じ手番の受理手が移動先の駒を取り、その駒が自玉に確かに利いて
    /// いたときだけ遮りに絞る（実戦の ▲2五→5五 の反則 → 5五玉で角を取った局と同じ形を、先手の 2八→5八 と 5九玉で組む）
    #[test]
    fn v11は王手中の反則を王手駒を取ってから絞る() {
        use Observation::*;
        let s = Color::Sente;
        let run = |captured: Option<Role>, take: &str| -> FoulMemo {
            let events = vec![
                MyMove { move_number: 2, usi: "7g7f".into(), captured: None },
                OpponentMoved { move_number: 3, captured_my_piece_at: None },
                Check { in_check: s },
                // 王手中に 2八→5八（間は 3八・4八）が反則
                MyFoul { move_number: 3, usi: "2h5h".into() },
                MyMove { move_number: 4, usi: take.into(), captured },
                OpponentMoved { move_number: 5, captured_my_piece_at: None },
            ];
            let mut memo = FoulMemo::default();
            let mut model = GameModel::new(s);
            for e in &events {
                memo.observe(e, &model, s, 5);
                model.apply(e);
            }
            memo
        };
        let c = |f, r| Coord { file: f, rank: r };
        // 5九玉で 5八の歩を取った: 歩（と金でも）は5九に利くので王手駒。遮りは 3八・4八
        let memo = run(Some(Role::Pawn), "5i5h");
        assert_eq!(memo.carried, vec![(vec![c(3, 8), c(4, 8)], 3)]);
        // 過去の移動の反則は王手中の組の「左」（先手から見て筋が増える向き）に距離3
        assert_eq!(memo.move_fouls.get(&(c(2, 8), 1, ray_dir_index((1, 0)))), Some(&(3, 3)));
        // 取ったのが桂（成桂なら利くが桂は隣に利かない）なら絞らない
        assert!(run(Some(Role::Knight), "5i5h").carried.is_empty());
        // 移動先と違うマスで取った・取らなかったなら絞らない
        assert!(run(Some(Role::Pawn), "5i4h").carried.is_empty());
        assert!(run(None, "5i5h").carried.is_empty());
        // 飛車が動いたら過去の移動の反則は消える
        assert!(run(None, "2h1h").move_fouls.is_empty());
    }

    /// v11 の持ち越した遮り: 自駒が間のマスを空と確かめたとき、反則と同じ手番の受理手ならそのマスだけを除いて残し、
    /// 後の手番の受理手・間のマスでの駒取り・残りのマスが無くなったときは消す
    #[test]
    fn v11の遮りは同じ手番の受理手で狭まる() {
        use Observation::*;
        let s = Color::Sente;
        let c = |f, r| Coord { file: f, rank: r };
        let run = |foul: &str, moves: &[(&str, Option<Role>)]| -> Vec<(Vec<Coord>, u32)> {
            let mut events = vec![
                MyMove { move_number: 2, usi: "7g7f".into(), captured: None },
                OpponentMoved { move_number: 3, captured_my_piece_at: None },
                MyFoul { move_number: 3, usi: foul.into() },
            ];
            let mut now = 3;
            for &(usi, captured) in moves {
                events.push(MyMove { move_number: now + 1, usi: usi.into(), captured });
                events.push(OpponentMoved { move_number: now + 2, captured_my_piece_at: None });
                now += 2;
            }
            let mut memo = FoulMemo::default();
            let mut model = GameModel::new(s);
            for e in &events {
                memo.observe(e, &model, s, now);
                model.apply(e);
            }
            memo.carried
        };
        // 8八角→2二 の反則。間は 7七・6六・5五・4四・3三
        let full = vec![c(7, 7), c(6, 6), c(5, 5), c(4, 4), c(3, 3)];
        assert_eq!(run("8h2b", &[("2g2f", None)]), vec![(full, 3)]);
        // 同じ手番に 6六 まで動けた: 7七・6六 は空なので、遮りは残りの3マス
        assert_eq!(run("8h2b", &[("8h6f", None)]), vec![(vec![c(5, 5), c(4, 4), c(3, 3)], 3)]);
        // 間のマスで駒を取った: 取った駒が遮りだったかもしれない
        assert!(run("8h2b", &[("8h5e", Some(Role::Pawn))]).is_empty());
        // 残りのマスが無い（遮りでは説明できない）
        assert!(run("8h6f", &[("8h7g", None)]).is_empty());
        // 後の手番で通り抜けた: 遮りはその前に動いたのかもしれない
        assert!(run("8h2b", &[("2g2f", None), ("8h6f", None)]).is_empty());
    }

    /// 履歴が欠けたログ（空ログ・相手の手の欠け・王手宣言だけの欠け）では、v11 の 37枚は全部 0。欠けていないログでは書く
    #[test]
    fn v11は欠けたログでは書かない() {
        let mut referee = Referee::new();
        let side = Color::Sente;
        // 先手 7六歩・後手 3四歩・先手 8八角→1一 の反則（2二の角が遮る）→ 2六歩・後手 7七角成（王手）
        for (usi, foul) in [("7g7f", false), ("3c3d", false), ("8h1a", true), ("2g2f", false), ("2b7g+", false)] {
            let result = referee.step(usi, 0);
            assert!(if foul { matches!(result, StepResult::Foul) } else { matches!(result, StepResult::Accepted) }, "{usi}");
        }
        let view = referee.view(side, [0, 0], 0);
        assert!(view.you_in_check);
        let full = referee.log(side);
        let obs = |log: &ObservationLog| encode_planes(NUM_PLANES_V11, &view, log, &HashSet::new());
        let base = obs(full);
        assert!(base[E_MOVE_FOUL * 81..E_CARRIED_BLOCK * 81].iter().any(|&v| v != 0.0), "過去の移動の反則");
        assert!(plane(&base, E_CARRIED_BLOCK).iter().any(|&v| v != 0.0), "持ち越した遮り");
        let cut = |skip: &dyn Fn(&Observation) -> bool| {
            let mut log = ObservationLog::default();
            for e in full.events().iter().filter(|e| !skip(e)) {
                log.record(e.clone());
            }
            log
        };
        for (name, log) in [
            ("空ログ", ObservationLog::default()),
            ("相手の手の欠け", cut(&|e| matches!(e, Observation::OpponentMoved { move_number: 3, .. }))),
            ("王手宣言だけの欠け", cut(&|e| matches!(e, Observation::Check { .. }))),
        ] {
            assert!(log.events().len() < full.events().len(), "{name}: 欠けさせたはず");
            assert!(obs(&log)[NUM_PLANES_V10 * 81..].iter().all(|&v| v == 0.0), "{name}");
        }
    }

    /// v12: 前半は v11 と同じで、途中状態を使い回しても（どちらの席も、手番でないときも毎回書く）使い回さなくても同じ。
    /// 真の盤と照合する: 今の相手の手番が挟まっていない「空」（値 1 のマス）に相手の駒はいない・「見た」が 1 のマスには
    /// 相手の駒がいる・同じマスが両方に載ることはない。両方の鮮度は、審判の側で手番ごとに記録し直したものと一致する。
    /// 王手が消える見込みは、王手駒の候補の集合から仮説ごとに数え直したものと一致し、王手を消す合法手の移動先では 0 にならない
    /// debug では重いので外し、CI の release のステップ（test.yml）で回す
    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn v12の足したプレーンは真の盤面と矛盾しない() {
        let mut rng = StdRng::seed_from_u64(43);
        let (mut v11, mut cached) = (vec![0.0; NUM_PLANES_V11 * 81], vec![0.0; NUM_PLANES_V12 * 81]);
        let all = || (0..81).map(|i| Coord { file: (i % 9 + 1) as i8, rank: (i / 9 + 1) as i8 });
        let (mut old_empty, mut old_seen, mut foul_seen, mut checks, mut resolving) = (0, 0, 0, 0, 0);
        for game in 0..12 {
            let mut referee = Referee::new();
            let mut caches: [DeducedCache; 2] = Default::default();
            // 側ごとの記録: 相手の手数と、マス → 最後に（空 / 相手の駒がいる）と分かった相手の手数
            let mut opp_moves = [0u32; 2];
            let mut empty: [HashMap<Coord, u32>; 2] = Default::default();
            let mut seen: [HashMap<Coord, u32>; 2] = Default::default();
            for _ in 0..160 {
                let side = referee.to_move();
                let pos = referee.position().clone();
                for s in [Color::Sente, Color::Gote] {
                    let me = (s == Color::Gote) as usize;
                    let view = referee.view(s, [0, 0], game);
                    let (log, tried) = (referee.log(s), referee.foul_tried(s));
                    encode_into_cached(&view, log, tried, &mut cached, &mut caches[me]);
                    if view.move_number % 8 == 0 {
                        encode_into(&view, log, tried, &mut v11);
                        assert_eq!(&cached[..NUM_PLANES_V11 * 81], &v11[..], "v12 の前半は v11 と同じ");
                        assert_eq!(cached, encode_planes(NUM_PLANES_V12, &view, log, tried), "途中状態の使い回し");
                    }
                    let facts = deduced_facts_version(&view, log, tried, 8);
                    let at = |pl: usize, c: Coord| cached[pl * 81 + square_index(normalize(c, s))];
                    let fresh = |t: Option<&u32>| t.map_or(0.0, |t| DECAY.powi((opp_moves[me] - t) as i32));
                    for c in all() {
                        let (e, w) = (at(E_EMPTY_FRESH, c), at(E_SEEN_FRESH, c));
                        let truth = pos.piece_at(c);
                        let (want_e, want_w) = if truth.is_some_and(|x| x.color == s) {
                            (1.0, 0.0)
                        } else if facts.occupied.contains(&c) {
                            (0.0, 1.0)
                        } else {
                            (fresh(empty[me].get(&c)), fresh(seen[me].get(&c)))
                        };
                        assert_eq!((e, w), (want_e, want_w), "game {game} {s:?} {c:?} {}手目", view.move_number);
                        assert!(e == 0.0 || w == 0.0, "{c:?}: 両方に載っている");
                        if e == 1.0 {
                            assert!(truth.is_none_or(|x| x.color == s), "{c:?}: 空のはずのマスに相手の駒");
                        }
                        if w == 1.0 {
                            assert!(truth.is_some_and(|x| x.color != s), "{c:?}: 相手の駒がいるはず");
                        }
                        old_empty += (e > 0.0 && e < 1.0) as u32;
                        old_seen += (w > 0.0 && w < 1.0) as u32;
                    }
                    // 王手が消える見込み
                    if !view.you_in_check {
                        assert!(cached[E_CHECK_RESOLVE * 81..].iter().all(|&v| v == 0.0), "王手中でなければ 0");
                        continue;
                    }
                    checks += 1;
                    let k = pos.king_square(s).unwrap();
                    let n = facts.checkers.len() as f32;
                    for c in all() {
                        let hit = facts.checkers.iter().filter(|&&h| h == c || on_path(h, k, c)).count();
                        assert_eq!(at(E_CHECK_RESOLVE + CR_SQUARE, c), hit as f32 / n, "{c:?}");
                        let near = facts.checkers.iter().filter(|&&h| !all().any(|x| on_path(h, k, x))).count();
                        assert_eq!(at(E_CHECK_RESOLVE + CR_CONTACT, c), near as f32 / n);
                    }
                    if s == side {
                        for mv in pos.legal_moves() {
                            let (from, to) = move_squares(&mv.to_usi()).unwrap();
                            if from != Some(k) {
                                resolving += 1;
                                assert!(at(E_CHECK_RESOLVE + CR_SQUARE, to) > 0.0, "{}: 王手を消す合法手の移動先が 0", mv.to_usi());
                            }
                        }
                    }
                }
                // 真実を見て選ぶ手を混ぜて、王手・駒取りを増やす
                let view = referee.view(side, [0, 0], game);
                let legal = pos.legal_moves();
                let forcing: Vec<&ShogiMove> = legal
                    .iter()
                    .filter(|mv| {
                        let mut p = pos.clone();
                        p.play_unchecked(mv).is_some() || p.in_check(side.other())
                    })
                    .collect();
                let usi = if !forcing.is_empty() && rng.random_bool(0.4) {
                    forcing[rng.random_range(0..forcing.len())].to_usi()
                } else {
                    let mask = legal_mask(&view, referee.log(side), referee.foul_tried(side));
                    let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                    if actions.is_empty() {
                        break;
                    }
                    decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap()
                };
                let facts = deduced_facts_version(&view, referee.log(side), referee.foul_tried(side), 8);
                let me = (side == Color::Gote) as usize;
                match referee.step(&usi, 0) {
                    StepResult::Ended { .. } => break,
                    StepResult::Foul => continue,
                    StepResult::Accepted => {}
                }
                let (from, to) = move_squares(&usi).unwrap();
                // 指した側: 確定占有を記録してから、自駒がいた・通った・着地したマスを空にする
                for &c in &facts.occupied {
                    foul_seen += (seen[me].get(&c) != Some(&opp_moves[me])) as u32;
                    seen[me].insert(c, opp_moves[me]);
                    empty[me].remove(&c);
                }
                for c in all() {
                    let own = pos.piece_at(c).is_some_and(|x| x.color == side);
                    if own || c == to || from.is_some_and(|f| on_path(f, to, c)) {
                        empty[me].insert(c, opp_moves[me]);
                        seen[me].remove(&c);
                    }
                }
                // 相手の側: 取られたマスに相手（指した側）の駒がいる
                let other = 1 - me;
                opp_moves[other] += 1;
                if pos.piece_at(to).is_some() {
                    seen[other].insert(to, opp_moves[other]);
                    empty[other].remove(&to);
                }
            }
        }
        println!("途中の鮮度: 空 {old_empty}・見た {old_seen}（反則から {foul_seen}）、王手中 {checks}（消す合法手 {resolving}）");
        assert!(old_empty > 0 && old_seen > 0 && foul_seen > 0 && checks > 0 && resolving > 0, "検査が空振りしている");
    }

    /// 履歴が欠けたログでは、v12 の 4枚は全部 0。欠けていないログでは書く（角が 3七の歩を取って成り、5九玉に王手）
    #[test]
    fn v12は欠けたログでは書かない() {
        let mut referee = Referee::new();
        let side = Color::Sente;
        for usi in ["7g7f", "3c3d", "2g2f", "2b5e", "1g1f", "5e3g+"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted), "{usi}");
        }
        let view = referee.view(side, [0, 0], 0);
        assert!(view.you_in_check);
        let full = referee.log(side);
        let obs = |log: &ObservationLog| encode_planes(NUM_PLANES_V12, &view, log, &HashSet::new());
        let base = obs(full);
        for k in [E_EMPTY_FRESH, E_SEEN_FRESH] {
            assert!(plane(&base, k).iter().any(|&v| v != 0.0), "{k}番");
        }
        // 王手駒は 3七と決まる: 3七で取るか 4八で合駒すれば消える。隣の候補は無い
        let on: Vec<Coord> = (0..81)
            .filter(|&i| plane(&base, E_CHECK_RESOLVE + CR_SQUARE)[i] == 1.0)
            .map(|i| normalize(index_square(i), side))
            .collect();
        assert_eq!(on.len(), 2);
        assert!(on.contains(&Coord { file: 3, rank: 7 }) && on.contains(&Coord { file: 4, rank: 8 }), "{on:?}");
        assert_eq!(plane(&base, E_CHECK_RESOLVE + CR_CONTACT)[0], 0.0);
        let cut = |skip: &dyn Fn(&Observation) -> bool| {
            let mut log = ObservationLog::default();
            for e in full.events().iter().filter(|e| !skip(e)) {
                log.record(e.clone());
            }
            log
        };
        for (name, log) in [
            ("空ログ", ObservationLog::default()),
            ("相手の手の欠け", cut(&|e| matches!(e, Observation::OpponentMoved { move_number: 3, .. }))),
            ("王手宣言だけの欠け", cut(&|e| matches!(e, Observation::Check { .. }))),
        ] {
            assert!(log.events().len() < full.events().len(), "{name}: 欠けさせたはず");
            assert!(obs(&log)[NUM_PLANES_V11 * 81..].iter().all(|&v| v == 0.0), "{name}");
        }
    }

    /// v10 の鮮度の値を、定義どおりに数え直したもの（手番の頭 = 自分の着手・反則の直前ごとに、その時点のログで規則 1〜9 の
    /// 候補を作り直す）。最後に候補の外だった時点からの相手の手数で 0.95^手数、一度も外になっていないマスは 0、今の外は 1
    fn king_free_by_definition(color: Color, log: &ObservationLog) -> [f32; 81] {
        let outside = |prefix: &ObservationLog| -> Vec<Coord> {
            let mut kc = KingCandidatesTight::with_rules(color, RULES_V10);
            kc.advance(prefix);
            let cands = kc.candidates(prefix, &immobile_opponent_pawns(color, prefix));
            (0..81)
                .map(|i| Coord { file: (i % 9 + 1) as i8, rank: (i / 9 + 1) as i8 })
                .filter(|c| !cands.contains(c))
                .collect()
        };
        let mut last: [Option<u32>; 81] = [None; 81];
        let (mut prefix, mut opp_moves) = (ObservationLog::default(), 0u32);
        for e in log.events() {
            if matches!(e, Observation::MyMove { .. } | Observation::MyFoul { .. }) {
                for c in outside(&prefix) {
                    last[sq_index(c)] = Some(opp_moves);
                }
            }
            opp_moves += matches!(e, Observation::OpponentMoved { .. }) as u32;
            prefix.record(e.clone());
        }
        let mut out = last.map(|t| t.map_or(0.0, |t| DECAY.powi((opp_moves - t) as i32)));
        for c in outside(log) {
            out[sq_index(c)] = 1.0;
        }
        out
    }

    /// v10 の鮮度は、途中状態を使い回しても使い回さなくても、定義どおりに数え直しても同じ。どちらの席も、手番でないときも
    /// 毎回キャッシュつきで書く（手番でない席から書いた回の「今」を途中状態に残すと、後で値が変わっていた。PR #213 の
    /// レビューで見つかった）
    #[test]
    fn v10の鮮度は途中状態を使い回しても同じ() {
        let mut rng = StdRng::seed_from_u64(37);
        let mut cached = vec![0.0; NUM_PLANES_V10 * 81];
        let (mut graded, mut never) = (0u32, 0u32);
        for game in 0..6 {
            let mut referee = Referee::new();
            let mut caches: [DeducedCache; 2] = Default::default();
            for _ in 0..80 {
                let side = referee.to_move();
                for s in [Color::Sente, Color::Gote] {
                    let view = referee.view(s, [0, 0], game);
                    let (log, tried) = (referee.log(s), referee.foul_tried(s));
                    encode_into_cached(&view, log, tried, &mut cached, &mut caches[(s == Color::Gote) as usize]);
                    assert_eq!(cached, encode_planes(NUM_PLANES_V10, &view, log, tried), "game {game} {s:?}");
                    let want = king_free_by_definition(s, log);
                    for (i, &w) in want.iter().enumerate() {
                        let c = Coord { file: (i % 9 + 1) as i8, rank: (i / 9 + 1) as i8 };
                        let got = cached[E_KING_FREE * 81 + square_index(normalize(c, s))];
                        assert!((got - w).abs() < 1e-6, "game {game} {s:?} {c:?}: {got} != {w}");
                        graded += (w > 0.0 && w < 1.0) as u32;
                        never += (w == 0.0) as u32;
                    }
                }
                let view = referee.view(side, [0, 0], game);
                let (log, tried) = (referee.log(side), referee.foul_tried(side));
                let mask = legal_mask(&view, log, tried);
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                if let StepResult::Ended { .. } = referee.step(&usi, 0) {
                    break;
                }
            }
        }
        assert!(graded > 0 && never > 0, "鮮度の検査が空振りしている（途中の値 {graded}・0 {never}）");
    }

    /// 履歴が欠けた・並びが崩れたログでは、v10 の `king_free` と `opp_seq` の 25枚は全部 0（受理手の欠け・空ログ・王手宣言だけの欠け・
    /// 自分の手番に置かれた相手の反則）。欠けていないログでは書く。`king_tight9` は他の玉候補と同じく上界へ戻す（`履歴が欠けると締めた相手玉の候補は上界へ戻る`）
    #[test]
    fn v10は欠けたログでは書かない() {
        let mut referee = Referee::new();
        // 先手 7六歩・後手 3四歩・先手 3三角（王手）
        for usi in ["7g7f", "3c3d", "8h3c"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted));
        }
        let side = Color::Gote;
        let view = referee.view(side, [0, 0], 0);
        assert!(view.you_in_check);
        let full = referee.log(side);
        let extra = |log: &ObservationLog| -> Vec<f32> {
            encode_planes(NUM_PLANES_V10, &view, log, &HashSet::new())[NUM_PLANES_V9 * 81..E_KING_TIGHT9 * 81].to_vec()
        };
        let base = extra(full);
        assert!(base.iter().any(|&v| v != 0.0), "欠けていないログでは書く");
        assert_eq!(plane(&encode_planes(NUM_PLANES_V10, &view, full, &HashSet::new()), E_OPP_SEQ + OS_CHECK)[0], 1.0);
        let cut = |skip: &dyn Fn(&Observation) -> bool| {
            let mut log = ObservationLog::default();
            for e in full.events() {
                if !skip(e) {
                    log.record(e.clone());
                }
            }
            log
        };
        let no_check = cut(&|e| matches!(e, Observation::Check { .. }));
        let gap = cut(&|e| matches!(e, Observation::OpponentMoved { move_number: 2, .. }));
        // 再接続で補った相手の反則（自分の手番の末尾）
        let mut late_foul = ObservationLog::default();
        for e in full.events() {
            late_foul.record(e.clone());
        }
        late_foul.record(Observation::OpponentFoul { count: 1 });
        assert!(opp_fouls_in_turn(full, side) && !opp_fouls_in_turn(&late_foul, side));
        for (name, log) in [
            ("空ログ", ObservationLog::default()),
            ("受理手の欠け", gap),
            ("王手宣言だけの欠け", no_check),
            ("自分の手番の相手の反則", late_foul),
        ] {
            assert!(extra(&log).iter().all(|&v| v == 0.0), "{name}");
        }
    }

    /// 履歴が欠けたログ（再起動後の復帰対局の空ログ・途中の相手の手の取りこぼし）では、締めた相手玉の候補は
    /// 真の相手玉を落とさない（上界 = 自駒のいないマス全部へ戻る）。自駒の配置が追えていても相手の駒を取らない手の
    /// 欠けは分からないので、受理手の手数の並びで見つける
    #[test]
    fn 履歴が欠けると締めた相手玉の候補は上界へ戻る() {
        let mut referee = Referee::new();
        // 先手 7六歩・後手 3四歩・先手 4八玉・後手 8四歩・先手 3八玉（先手玉は 5九 → 3八 と2手で動いた）
        for usi in ["7g7f", "3c3d", "5i4h", "8c8d", "4h3h"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted));
        }
        let side = Color::Gote;
        let view = referee.view(side, [0, 0], 0);
        let opp_king = referee.position().king_square(Color::Sente).unwrap();
        let full = referee.log(side);
        let tight_of = |log: &ObservationLog| -> Vec<f32> {
            plane(&encode_planes(NUM_PLANES_V6, &view, log, &HashSet::new()), E_KING_TIGHT).to_vec()
        };
        let upper: Vec<f32> = (0..81)
            .map(|i| {
                let c = normalize(index_square(i), side);
                view.your_pieces.iter().all(|v| parse_usi_square(&v.square) != Some(c)) as u8 as f32
            })
            .collect();
        let at_king = |t: &[f32]| t[square_index(normalize(opp_king, side))];
        // 欠けていないログ: 締めた候補を使う（上界より狭い）
        assert!(moves_contiguous(full, view.move_number));
        let t = tight_of(full);
        assert_eq!(at_king(&t), 1.0);
        assert!(t.iter().sum::<f32>() < upper.iter().sum::<f32>(), "欠けていないログは締めた候補を使う");
        // 途中の相手の手（先手 4八玉）が欠けたログ / 再起動後の空ログ
        let mut gap = ObservationLog::default();
        let mut skipped = false;
        for e in full.events() {
            if !skipped && matches!(e, Observation::OpponentMoved { move_number: 4, .. }) {
                skipped = true;
                continue;
            }
            gap.record(e.clone());
        }
        assert!(skipped);
        for (name, log) in [("途中の欠け", gap), ("空ログ", ObservationLog::default())] {
            assert!(!moves_contiguous(&log, view.move_number), "{name}");
            let t = tight_of(&log);
            assert_eq!(at_king(&t), 1.0, "{name}: 真の相手玉が候補に無い");
            assert_eq!(t, upper, "{name}: 上界へ戻る");
            let v8 = encode_planes(NUM_PLANES_V8, &view, &log, &HashSet::new());
            assert_eq!(plane(&v8, E_KING_TIGHT4), &upper[..], "{name}: 規則 4 込みの候補も上界へ戻る");
            let v9 = encode_planes(NUM_PLANES_V9, &view, &log, &HashSet::new());
            assert_eq!(plane(&v9, E_KING_TIGHT6), &upper[..], "{name}: 規則 1〜6 の候補も上界へ戻る");
            let v10 = encode_planes(NUM_PLANES_V10, &view, &log, &HashSet::new());
            assert_eq!(plane(&v10, E_KING_TIGHT9), &upper[..], "{name}: 規則 1〜9 の候補も上界へ戻る");
            // 初期配置の桂の居場所も上界（枠の中の自駒のいないマス・枠の外かもしれない）へ戻る
            for j in 0..2 {
                let want: Vec<f32> = (0..81)
                    .map(|i| (crate::rl::home_knight::HOME_SETS[j].contains(&index_square(i)) && upper[i] > 0.0) as u8 as f32)
                    .collect();
                assert_eq!(plane(&v8, E_HOME_KNIGHT + j), &want[..], "{name}: 桂 {j} の枠が上界へ戻る");
                assert!(plane(&v8, E_HOME_KNIGHT + 2 + j).iter().all(|&v| v == 1.0), "{name}: 桂 {j} は枠の外かもしれない");
            }
        }
        // 受理手の手数を適用前の値（初手が 1。〜2026-11-24 の webhook のセッションの規約）で付けたログは、欠けていない:
        // 締めた候補は審判の規約のログと同じ。途中が欠ければ、この規約でも上界へ戻る
        let renumber = |log: &ObservationLog| -> ObservationLog {
            let mut out = ObservationLog::default();
            for e in log.events() {
                out.record(match e.clone() {
                    Observation::MyMove { move_number, usi, captured } => {
                        Observation::MyMove { move_number: move_number - 1, usi, captured }
                    }
                    Observation::OpponentMoved { move_number, captured_my_piece_at } => {
                        Observation::OpponentMoved { move_number: move_number - 1, captured_my_piece_at }
                    }
                    other => other,
                });
            }
            out
        };
        let before = renumber(full);
        assert!(moves_contiguous(&before, view.move_number));
        assert_eq!(tight_of(&before), tight_of(full), "適用前の規約のログでも締めた候補を使う");
        let mut before_gap = ObservationLog::default();
        for e in before.events() {
            if !matches!(e, Observation::OpponentMoved { move_number: 3, .. }) {
                before_gap.record(e.clone());
            }
        }
        assert!(!moves_contiguous(&before_gap, view.move_number));
        assert_eq!(tight_of(&before_gap), upper, "適用前の規約でも、欠ければ上界へ戻る");
        // 最後の受理手だけが欠けたログ・先頭だけが欠けたログ（どちらの規約でも数が合わない）
        for log in [full, &before] {
            let events = log.events();
            let accepted = |e: &Observation| matches!(e, Observation::MyMove { .. } | Observation::OpponentMoved { .. });
            let (first, last) = (
                events.iter().position(accepted).unwrap(),
                events.iter().rposition(accepted).unwrap(),
            );
            for skip in [first, last] {
                let mut cut = ObservationLog::default();
                for (i, e) in events.iter().enumerate() {
                    if i != skip {
                        cut.record(e.clone());
                    }
                }
                assert!(!moves_contiguous(&cut, view.move_number), "受理手 {skip} が欠けたログ");
            }
        }
    }

    /// 履歴が欠けたログでは、相手の持ち駒の上界は取られた自駒の数を使わず保有数へ戻る。自駒の配置と持ち駒が
    /// 視界と一致していても（取られた自駒を取り返して打ち直すと、欠けた区間の後でも一致する）欠けは欠け
    #[test]
    fn 履歴が欠けると相手の持ち駒の上界は保有数へ戻る() {
        let mut referee = Referee::new();
        // 後手が先手の歩を2五で取り、先手が飛で取り返して飛を戻し、歩を2七へ打ち直す。先手の盤上と持ち駒は
        // 初期局面と同じだが、後手は歩を1枚持っている
        for usi in ["2g2f", "2c2d", "2f2e", "2d2e", "2h2e", "5a5b", "2e2h", "5b5a", "P*2g", "5a5b"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted), "{usi}");
        }
        let side = Color::Sente;
        let view = referee.view(side, [0, 0], 0);
        let pawn = hand_index(Role::Pawn).unwrap();
        assert_eq!(referee.position().hand_count(Color::Gote, Role::Pawn), 1);
        let full = referee.log(side);
        let bound_of = |log: &ObservationLog, planes: usize| -> (f32, f32) {
            let obs = encode_planes(planes, &view, log, &HashSet::new());
            (plane(&obs, E_HAND + pawn)[0], plane(&obs, P_SCALAR + S_HISTORY_BROKEN)[0])
        };
        let total = ROLE_TOTAL[pawn] as f32;
        let hold = 9.0 / total; // 歩の総数 18 − 先手の盤上 9 − 先手の持ち駒 0
        // 欠けていないログ: 取られた歩の数（1枚）が上界で、本当の持ち駒と一致する
        assert!(moves_contiguous(full, view.move_number));
        for planes in [NUM_PLANES_V3, NUM_PLANES_V6] {
            assert_eq!(bound_of(full, planes), (1.0 / total, 0.0));
        }

        // 再起動後の空ログ: 自駒の配置は初期局面から作ったモデルと一致する（欠けの印は立たない）が、上界は保有数
        let empty = ObservationLog::default();
        assert!(!moves_contiguous(&empty, view.move_number));
        let (bound, broken) = bound_of(&empty, NUM_PLANES_V3);
        assert_eq!(broken, 0.0, "自駒の配置の照合だけでは欠けが分からない例になっている");
        assert_eq!(bound, hold, "空ログで上界が本当の持ち駒（1枚）を下回った");
        // v9 の持ち駒の合計: 欠けていないログは上界 1枚（下界は、取った後に相手が駒を取らない手を3手指したので 0）、
        // 空ログは下界 0・上界は保有数の和（歩 9・香桂銀金 各2・角飛 各1 = 19）
        let total_of = |log: &ObservationLog| -> (f32, f32) {
            let obs = encode_planes(NUM_PLANES_V9, &view, log, &HashSet::new());
            (plane(&obs, E_HAND_TOTAL + HT_LO)[0], plane(&obs, E_HAND_TOTAL + HT_HI)[0])
        };
        let cap = HAND_TOTAL_CAP as f32;
        assert_eq!(total_of(full), (0.0, 1.0 / cap));
        assert_eq!(total_of(&empty), (0.0, 19.0 / cap), "空ログは下界 0・上界は保有数の和");

        // v9 の逃げた王手駒の候補（172番）: 玉が動いて戻る手（5i4h・4h5i）だけが欠けたログ。今の自駒の配置は合うので
        // 欠けの印は立たないが、王手（2b6f）を受けた時点の玉を 5九と誤るので、候補から真の王手駒の 6六が落ちる。
        // 受理手の手数の並びで見つけて書かない
        {
        let mut referee = Referee::new();
        for usi in ["5i4h", "3c3d", "5g5f", "2b6f", "4h5i", "4c4d", "9g9f", "9c9d"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted), "{usi}");
        }
        let view = referee.view(side, [0, 0], 0);
        let full = referee.log(side);
        let checker = parse_usi_square("6f").unwrap();
        let memo8 = |log: &ObservationLog| -> Vec<f32> {
            plane(&encode_planes(NUM_PLANES_V9, &view, log, &HashSet::new()), E_CHECKER_MEMO8).to_vec()
        };
        assert!(memo8(full)[square_index(normalize(checker, side))] > 0.0, "欠けていないログでは 6六が候補に残る");
        let mut gap = ObservationLog::default();
        for e in full.events() {
            if !matches!(e, Observation::MyMove { usi, .. } if usi == "5i4h" || usi == "4h5i") {
                gap.record(e.clone());
            }
        }
        assert!(!moves_contiguous(&gap, view.move_number));
        let obs = encode_planes(NUM_PLANES_V9, &view, &gap, &HashSet::new());
        assert_eq!(plane(&obs, P_SCALAR + S_HISTORY_BROKEN)[0], 0.0, "自駒の配置の照合だけでは欠けが分からない例になっている");
        assert!(memo8(&gap).iter().all(|&v| v == 0.0), "受理手が欠けたログで 172番を書いた");
        }

        // 途中の欠け: 後手が歩を取った手（2d2e）だけを取りこぼしたログ。両方の手数の規約で保有数へ戻る
        let renumber = |log: &ObservationLog, shift: u32| -> ObservationLog {
            let mut out = ObservationLog::default();
            for e in log.events() {
                out.record(match e.clone() {
                    Observation::MyMove { move_number, usi, captured } => {
                        Observation::MyMove { move_number: move_number - shift, usi, captured }
                    }
                    Observation::OpponentMoved { move_number, captured_my_piece_at } => {
                        Observation::OpponentMoved { move_number: move_number - shift, captured_my_piece_at }
                    }
                    other => other,
                });
            }
            out
        };
        for shift in [0, 1] {
            let log = renumber(full, shift);
            assert!(moves_contiguous(&log, view.move_number), "shift {shift}");
            assert_eq!(bound_of(&log, NUM_PLANES_V3).0, 1.0 / total, "shift {shift}: 欠けていない");
            let mut gap = ObservationLog::default();
            let mut skipped = false;
            for e in log.events() {
                if !skipped && matches!(e, Observation::OpponentMoved { captured_my_piece_at: Some(_), .. }) {
                    skipped = true;
                    continue;
                }
                gap.record(e.clone());
            }
            assert!(skipped);
            assert!(!moves_contiguous(&gap, view.move_number), "shift {shift}");
            assert_eq!(bound_of(&gap, NUM_PLANES_V3).0, hold, "shift {shift}: 途中の欠けで上界が保有数へ戻らない");
        }

        // 反則は受理手に数えない: 欠けていないログに今の手番の反則が付いても、取られた歩の数を使う
        let mut with_foul = renumber(full, 0);
        with_foul.record(Observation::MyFoul { move_number: view.move_number, usi: "2g2e".into() });
        assert!(moves_contiguous(&with_foul, view.move_number));
        assert_eq!(bound_of(&with_foul, NUM_PLANES_V3).0, 1.0 / total);
    }

    /// v8 の相手の盤上の駒数: 下界 = 保有数 − 持ち駒の上界、上界 = 保有数 − 持ち駒の下界。持ち駒の下界は、取った直後
    /// （相手がまだ打てていない）には取った数で、相手が駒を取らない手を指すたびに1ずつ減る。履歴が欠けたら下界 0・上界は保有数
    #[test]
    fn v8の相手の盤上の駒数は取った後に打てた手数で上界が締まる() {
        let pawn = hand_index(Role::Pawn).unwrap();
        let total = ROLE_TOTAL[pawn] as f32;
        let board_of = |referee: &Referee, log: &ObservationLog| -> (f32, f32) {
            let view = referee.view(Color::Sente, [0, 0], 0);
            let obs = encode_planes(NUM_PLANES_V8, &view, log, &HashSet::new());
            (plane(&obs, E_OPP_BOARD + OB_LO + pawn)[0] * total, plane(&obs, E_OPP_BOARD + OB_HI + pawn)[0] * total)
        };
        let mut referee = Referee::new();
        // 後手が先手の歩を2五で取った直後: 後手の歩の保有数は 9 + 1 = 10、持ち駒はちょうど 1枚（まだ打てていない）
        for usi in ["2g2f", "2c2d", "2f2e", "2d2e"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted), "{usi}");
        }
        assert_eq!(board_of(&referee, referee.log(Color::Sente)), (9.0, 9.0), "取った直後は盤上の数が確定する");
        // 空ログ（再起動後）は下界 0・上界は保有数（このとき保有数は視界から 10 と分かる）
        assert_eq!(board_of(&referee, &ObservationLog::default()), (0.0, 10.0));
        // 後手が駒を取らない手を1手指すと、その手が歩打ちだったかもしれないので上界が戻る
        for usi in ["1g1f", "5a5b"] {
            assert!(matches!(referee.step(usi, 0), StepResult::Accepted), "{usi}");
        }
        assert_eq!(board_of(&referee, referee.log(Color::Sente)), (9.0, 10.0));
    }

    /// エンコーダ v3 の前半は v2 と同じ・v4 の前半は v3 と同じで、足した組は審判の真実から数え直した値と一致する:
    /// - 相手の持ち駒の上界 = min(相手が取った自駒の数, 相手の保有数)。取った数は「相手の本当の持ち駒＋相手が打った数」
    ///   なので、上界は本当の持ち駒を下回らない
    /// - 相手の反則の時系列 = 相手の手番ごとの反則数（王手を受けていたかで分ける。鮮度は手番を閉じた手数で測る）
    /// - 玉の移動で反則したマス（v4）= 審判で反則になった自玉の手の移動先（その後に玉がそこへ移動できたものは除く）。
    ///   反則した時点で、自玉を除いた盤でそのマスに相手の利きがある
    /// - 取った駒・取られた駒の一覧（v5）= 審判の盤で取られた駒（成りは戻す）のマスごとの回数・取られた駒種の
    ///   最後の手数からの鮮度・歩を取った筋
    #[test]
    fn v3の足したプレーンは真実から数え直した値と一致する() {
        #[derive(Default)]
        struct Turn {
            in_check: bool,
            fouls: u32,
        }
        let mut rng = StdRng::seed_from_u64(13);
        let (mut n, mut n_hand, mut n_tight, mut n_fouls, mut n_checked, mut n_king) = (0, 0, 0, 0, 0, 0);
        let (mut n_cap, mut n_lost, mut n_pawn_file, mut n_twice) = (0, 0, 0, 0);
        let (mut n_board_lo, mut n_board_hi) = (0, 0);
        for game in 0..12 {
            let mut referee = Referee::new();
            // 確定事実はログを先頭からたどり直すと長い局ほど重いので、途中状態を使い回す（結果は同じ）
            let mut caches = [DeducedCache::default(), DeducedCache::default()];
            // 側ごとの閉じた手番（反則数と、手番の頭で王手を受けていたか。手番を閉じた手数つき）と、打った駒の数
            let mut turns: [Vec<(Turn, u32)>; 2] = [vec![], vec![]];
            let mut dropped = [[0u32; 7]; 2];
            // 側ごとの、相手の持ち駒の下界（v8）を審判の手から数え直したもの（相手が駒を取ったら +1、取らない手なら −1）
            let mut hand_lo = [[0u32; 7]; 2];
            // 側ごとの、自玉の移動で反則したマスと反則した手数
            let mut king_fouls: [Vec<(Coord, u32)>; 2] = [vec![], vec![]];
            // 側ごとの、取った駒（駒種の番号, マス）と取られた駒（駒種の番号, マス, 取られた手数）
            let mut caps: [Vec<(usize, Coord)>; 2] = [vec![], vec![]];
            let mut losts: [Vec<(usize, Coord, u32)>; 2] = [vec![], vec![]];
            let mut cur = Turn::default();
            loop {
                let side = referee.to_move();
                let (me, opp) = (side as usize, side.other() as usize);
                let view = referee.view(side, [0, 0], game);
                let (log, tried) = (referee.log(side), referee.foul_tried(side));
                if tried.is_empty() {
                    cur = Turn { in_check: referee.position().in_check(side), fouls: 0 };
                }
                let mut v2 = vec![0.0; NUM_PLANES_DEDUCED * 81];
                let mut v3 = vec![0.0; NUM_PLANES_V3 * 81];
                let mut v4 = vec![0.0; NUM_PLANES_V4 * 81];
                let mut v5 = vec![0.0; NUM_PLANES_V5 * 81];
                let mut v8 = vec![0.0; NUM_PLANES_V8 * 81];
                encode_into_cached(&view, log, tried, &mut v8, &mut caches[me]);
                encode_into_cached(&view, log, tried, &mut v2, &mut caches[me]);
                encode_into_cached(&view, log, tried, &mut v3, &mut caches[me]);
                encode_into_cached(&view, log, tried, &mut v4, &mut caches[me]);
                encode_into_cached(&view, log, tried, &mut v5, &mut caches[me]);
                assert_eq!(&v3[..v2.len()], &v2[..], "v3 の前半は v2 と同じ");
                assert_eq!(&v4[..v3.len()], &v3[..], "v4 の前半は v3 と同じ");
                assert_eq!(&v5[..v4.len()], &v4[..], "v5 の前半は v4 と同じ");
                assert!(v5.iter().all(|v| v.is_finite() && (0.0..=3.0).contains(v)));
                let pos = referee.position();
                let board_upper = opp_board_upper(&view, log);
                for (i, &role) in HAND_ROLES.iter().enumerate() {
                    let got = plane(&v3, E_HAND + i)[0] * ROLE_TOTAL[i] as f32;
                    assert!(plane(&v3, E_HAND + i).iter().all(|&v| v == plane(&v3, E_HAND + i)[0]), "全面に放送");
                    let hand = pos.hand_count(side.other(), role) as u32;
                    let hold = hand
                        + pos
                            .pieces()
                            .filter(|(_, p)| p.color != side && unpromote_role(p.role) == role)
                            .count() as u32;
                    let want = (hand + dropped[opp][i]).min(hold);
                    assert!(
                        (got - want as f32).abs() < 1e-4,
                        "game {game} {side:?} {role:?}: 上界 {got} / 真実から {want}（持ち駒 {hand}、打った {}）",
                        dropped[opp][i]
                    );
                    assert!(got + 1e-4 >= hand as f32, "上界が本当の持ち駒を下回る");
                    n_tight += (want == hand) as u32;
                    n_hand += 1;
                    // v8: 盤上の下界 = 保有数 − 持ち駒の上界、上界 = 保有数 − 持ち駒の下界。本当の盤上の数を挟む
                    let total = ROLE_TOTAL[i] as f32;
                    let lo = plane(&v8, E_OPP_BOARD + OB_LO + i)[0] * total;
                    let hi = plane(&v8, E_OPP_BOARD + OB_HI + i)[0] * total;
                    for k in [OB_LO, OB_HI] {
                        let pl = plane(&v8, E_OPP_BOARD + k + i);
                        assert!(pl.iter().all(|&v| v == pl[0]), "全面に放送");
                    }
                    let lo_hand = hand_lo[me][i].min(want);
                    assert!(lo_hand <= hand, "game {game} {side:?} {role:?}: 持ち駒の下界 {lo_hand} が本当の持ち駒 {hand} を超える");
                    let board = (hold - hand) as f32;
                    assert!((lo - (hold - want) as f32).abs() < 1e-4, "game {game} {side:?} {role:?}: 盤上の下界 {lo}");
                    assert!((hi - (hold - lo_hand) as f32).abs() < 1e-4, "game {game} {side:?} {role:?}: 盤上の上界 {hi}");
                    // 行動マスク v9 が使う `opp_board_upper` は、このプレーンと同じ値
                    assert!(
                        (board_upper[i] as f32 - hi).abs() < 1e-4,
                        "game {game} {side:?} {role:?}: opp_board_upper がプレーンの上界 {hi} と違う"
                    );
                    assert!(lo <= board + 1e-4 && board <= hi + 1e-4, "game {game} {side:?} {role:?}: {lo} ≤ {board} ≤ {hi}");
                    n_board_lo += (lo > 0.0) as u32;
                    n_board_hi += (lo_hand > 0) as u32;
                }
                let now = view.move_number;
                let fresh = |mn: u32| DECAY.powi(now.saturating_sub(mn) as i32);
                let last = turns[opp].last().map_or(0, |(t, _)| t.fouls);
                let sum = |checked: bool| -> f32 {
                    turns[opp]
                        .iter()
                        .filter(|(t, _)| t.in_check == checked)
                        .map(|(t, mn)| t.fouls as f32 * fresh(*mn))
                        .sum()
                };
                let foul = |k: usize| plane(&v3, E_FOUL + k)[0] * MAX_FOULS as f32;
                assert!((foul(EF_LAST) - last as f32).abs() < 1e-4, "game {game}: 直前の手番の反則");
                assert!((foul(EF_CHECKED) - sum(true)).abs() < 1e-4, "game {game}: 王手を受けていた手番の反則");
                assert!((foul(EF_FREE) - sum(false)).abs() < 1e-4, "game {game}: 王手を受けていない手番の反則");
                n_fouls += (last > 0) as u32;
                n_checked += (sum(true) > 0.0) as u32;
                let mut want = vec![0.0f32; 81];
                for &(c, mn) in &king_fouls[me] {
                    want[square_index(normalize(c, side))] = fresh(mn);
                }
                let got = plane(&v4, E_KING_FOUL);
                assert!(
                    got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6),
                    "game {game} {side:?}: 玉の反則マス {:?}",
                    king_fouls[me]
                );
                n_king += (!king_fouls[me].is_empty()) as u32;
                // v5: 取った駒・取られた駒の一覧
                let sq = |c: Coord| square_index(normalize(c, side));
                let mut want = vec![0.0f32; (NUM_PLANES_V5 - E_LOST_FRESH) * 81];
                let at = |k: usize| (k - E_LOST_FRESH) * 81;
                for &(i, c, mn) in &losts[me] {
                    want[at(E_LOST_ROLE + i) + sq(c)] += COUNT_STEP;
                    // 同じ駒種を何度も取られたら最後の手数（losts は古い順）
                    want[at(E_LOST_FRESH + i)..at(E_LOST_FRESH + i) + 81].fill(fresh(mn));
                }
                for &(i, c) in &caps[me] {
                    want[at(E_CAP_ROLE + i) + sq(c)] += COUNT_STEP;
                    if i == 0 {
                        for rank in 1..=9 {
                            want[at(E_PAWN_FILE) + sq(Coord { file: c.file, rank })] += COUNT_STEP;
                        }
                    }
                }
                for v in &mut want[at(E_LOST_ROLE)..] {
                    *v = v.min(1.0);
                }
                for k in E_LOST_FRESH..NUM_PLANES_V5 {
                    let (got, want) = (plane(&v5, k), &want[at(k)..at(k) + 81]);
                    assert!(
                        got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5),
                        "game {game} {side:?} plane {k}: 取った {:?} / 取られた {:?}",
                        caps[me],
                        losts[me]
                    );
                }
                n_cap += (!caps[me].is_empty()) as u32;
                n_lost += (!losts[me].is_empty()) as u32;
                n_pawn_file += caps[me].iter().any(|&(i, _)| i == 0) as u32;
                n_twice += caps[me].iter().enumerate().any(|(j, a)| caps[me][..j].contains(a)) as u32;
                n += 1;

                let mask = legal_mask(&view, log, tried);
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                let mn_before = referee.position().move_number();
                // この手で取る相手の駒（受理されたら一覧に足す。成りは戻した駒種）
                let victim = match parse_usi(&usi) {
                    Some(ShogiMove::Board { to, .. }) => referee
                        .position()
                        .piece_at(to)
                        .filter(|p| p.color != side)
                        .and_then(|p| hand_index(unpromote_role(p.role)))
                        .map(|i| (i, to)),
                    _ => None,
                };
                let king_to = match parse_usi(&usi) {
                    Some(ShogiMove::Board { from, to, .. })
                        if referee.position().piece_at(from).is_some_and(|p| p.role == Role::King) =>
                    {
                        Some((from, to))
                    }
                    _ => None,
                };
                match referee.step(&usi, 0) {
                    StepResult::Ended { .. } => break,
                    StepResult::Foul => {
                        cur.fouls += 1;
                        if let Some((from, to)) = king_to {
                            let mut wk = referee.position().clone();
                            wk.set(from, None);
                            assert!(wk.is_attacked(to, side.other()), "玉の反則なのに移動先に相手の利きが無い");
                            king_fouls[me].retain(|&(c, _)| c != to);
                            king_fouls[me].push((to, mn_before));
                        }
                    }
                    _ => {
                        if let Some((_, to)) = king_to {
                            king_fouls[me].retain(|&(c, _)| c != to);
                        }
                        if let Some(ShogiMove::Drop { role, .. }) = parse_usi(&usi) {
                            dropped[me][hand_index(role).unwrap()] += 1;
                        }
                        let mn = referee.position().move_number();
                        if let Some((i, to)) = victim {
                            caps[me].push((i, to));
                            losts[opp].push((i, to, mn));
                            hand_lo[opp][i] += 1;
                        } else {
                            for n in &mut hand_lo[opp] {
                                *n = n.saturating_sub(1);
                            }
                        }
                        turns[me].push((std::mem::take(&mut cur), mn));
                    }
                }
            }
        }
        println!(
            "{n} 決定点: 上界が本当の持ち駒と一致 {n_tight}/{n_hand}、直前の手番に相手の反則 {n_fouls}、\
             王手を受けた手番の反則あり {n_checked}、玉の反則マスあり {n_king}、駒を取った {n_cap}・取られた {n_lost}・\
             歩を取った筋あり {n_pawn_file}・同じマスで同じ駒種を2回取った {n_twice}"
        );
        assert!(n_fouls > 0 && n_checked > 0 && n_king > 0 && n_tight < n_hand, "検査が空振りしている");
        assert!(n_cap > 0 && n_lost > 0 && n_pawn_file > 0, "v5 の検査が空振りしている");
        println!("v8: 盤上の下界が 0 より大きい {n_board_lo}/{n_hand}・上界が保有数より小さい {n_board_hi}/{n_hand}");
        assert!(n_board_lo > 0 && n_board_hi > 0, "v8 の盤上の下界・上界の検査が空振りしている");
    }

    /// ランダム対局の全局面で値域が壊れない（NaN・無限大・負値が出ない）
    #[test]
    fn ランダム対局で値域が正常() {
        let mut rng = StdRng::seed_from_u64(7);
        for game in 0..10 {
            let mut referee = Referee::new();
            loop {
                let side = referee.to_move();
                let view = referee.view(side, [0, 0], game);
                let obs = encode(&view, referee.log(side), referee.foul_tried(side));
                assert!(obs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 3.0));
                let mask = legal_mask(&view, referee.log(side), referee.foul_tried(side));
                let actions: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                if actions.is_empty() {
                    break;
                }
                let usi = decode_usi(actions[rng.random_range(0..actions.len())], side).unwrap();
                if let StepResult::Ended { .. } = referee.step(&usi, 0) {
                    break;
                }
            }
        }
    }
}
