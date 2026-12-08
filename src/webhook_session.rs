//! webhookペイロード（`webhook_protocol::BotTurnRequest`）から観測ログ・
//! PlayerViewを組み立て、ゲームごとの戦略インスタンスをキャッシュする。
//!
//! ソケット接続常駐の client.rs と違い、webhookはHTTP呼び出しの繰り返し。
//! 2026-08 のプロトコル改訂（従量課金対策の差分化）で、初回リクエストだけが
//! 0手目からの全履歴＋`game` を含み、2回目以降は `basePly+1..=ply` の差分
//! （`game` なし）だけが届く。ここでは gameId ごとに Strategy + 観測ログを
//! メモリ上にキャッシュし、新しいplyぶんだけ増分で読み進める。
//!
//! 差分化により「キャッシュを失ったらリクエスト内の全履歴で0手目から作り直す」
//! 復旧は初回リクエスト以外では不可能になったため、`TSUITATE_WEBHOOK_SESSION_DIR`
//! を設定すると観測イベント列をディスクへ追記し、プロセス再起動・TTL掃除の後も
//! そこから復元する（戦略は復元ログからprewarmで作り直す）。復元も効かない
//! 履歴ギャップ（`basePly` > 保持済みply、差分が読めない）は、指し手の代わりに
//! `{"requestFullHistory": true}` を返して dispatcher に全履歴を送り直させる（2026-12 の仕様追加）。
//!
//! **ついたてランダム**（サーバーが序盤を自動で指す）では、初回リクエストが自動の序盤の後の手数から
//! 始まり、履歴に自分の手として自動で指された手も入る。履歴の自分の手は `lastMove` で全部開示されるので、
//! 観測ログはふつうの対局と同じく `advance` で作れる（＝内部の盤面を履歴どおりに強制的に進める）。
//! 違うのは戦略で、序盤の定跡（`TSUITATE_OPEN_BOOK` の包みと、凍結版が内蔵する定跡）は
//! 「自分が何手指したか」でラインの続きを決めるので、自分が指していない手が履歴にあると、
//! ラインと違う局面にラインの続きを指してしまう。そこで、戦略が手を選ぶ前の履歴にもう自分の手がある
//! セッションは、内蔵の定跡を外した戦略（`strategy::make_without_builtin_opening`）で作り直す
//! （包みの方は自分の手がラインと違えば自分で抜ける）。
//!
//! sfen は使わない: 各plyの `lastMove`(CSA)/`lastInfo`/`lastCapture`/
//! `wasPromotion` から直接 `Observation` イベントを組み立てられるため、
//! 既存の `GameModel::from_log` 相当の増分適用（`GameModel::apply`）だけで
//! 自分の可視局面が再構成できる（手順は `docs/tsuitate-viewer-webhook-bot.md`）。

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use crate::board::{make_usi_drop, make_usi_move, make_usi_square};
use crate::model::GameModel;
use crate::observation::{Observation, ObservationLog};
use crate::protocol::{ClockState, Color, FoulCounts, GameStatus, PlayerView};
use crate::shogi::{ShogiMove, promote_role};
use crate::strategy::{self, Strategy};
use crate::webhook_csa::{CsaMoveKind, parse_capture_letter, parse_csa_move, usi_move_to_csa};
use crate::webhook_protocol::{
    BotTurnRequest, PositionEntry, is_check_info, is_foul_info, parse_bw_color,
};

pub const SUPPORTED_GAME_TYPE: &str = "ついたて";

/// 古いゲームのセッションを掃除するまでの猶予（本番の対局時計 300秒+3秒 は
/// もちろん、アリーナ検証用の 1000秒+3秒 よりも十分長く取っておく）
const SESSION_TTL: Duration = Duration::from_secs(2 * 60 * 60);
/// コールドスタート時の逐次prewarmに使う時間上限。残りの履歴は choose 内の
/// 通常updateへ渡し、HTTP deadlineを無制限の復元処理で消費しない。
const DEFAULT_COLD_START_PREWARM_MS: u64 = 2_500;

/// セッション永続化ファイル（`<dir>/<gameId>.jsonl`）の1行。advance が
/// 観測を積むたびに、新規イベントだけをまとめて追記する
#[derive(serde::Serialize, serde::Deserialize)]
struct PersistedChunk {
    /// "b" | "w"（自分の色。ゲームID再利用の検出に使う）
    color: String,
    /// このチャンク適用後の処理済みply
    processed_ply: u32,
    events: Vec<Observation>,
}

#[derive(Debug)]
pub enum SessionError {
    UnsupportedRequestType(String),
    UnsupportedGameType(String),
    UnsupportedPlayers,
    UnknownStrategy(String),
    InvalidColor(String),
    MissingPosition(u32),
    MissingLastMove(u32),
    InvalidLastMove { ply: u32, raw: String },
    UnsupportedGameParameters,
    InconsistentHistory,
    StaleRequest,
    NoLegalMove,
    ResponseEncodingFailed,
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SessionError::UnsupportedRequestType(t) => write!(f, "unsupported_request_type: {t}"),
            SessionError::UnsupportedGameType(t) => write!(f, "unsupported_game_type: {t}"),
            SessionError::UnsupportedPlayers => write!(f, "unsupported_players"),
            SessionError::UnsupportedGameParameters => write!(f, "unsupported_game_parameters"),
            SessionError::InconsistentHistory => write!(f, "inconsistent_history"),
            SessionError::StaleRequest => write!(f, "stale_request"),
            SessionError::UnknownStrategy(name) => write!(f, "unknown_strategy: {name}"),
            SessionError::InvalidColor(c) => write!(f, "invalid_color: {c}"),
            SessionError::MissingPosition(ply) => write!(f, "missing_position: {ply}"),
            SessionError::MissingLastMove(ply) => write!(f, "missing_last_move: {ply}"),
            SessionError::InvalidLastMove { ply, raw } => {
                write!(f, "invalid_last_move: ply={ply} raw={raw}")
            }
            SessionError::NoLegalMove => write!(f, "no_legal_move"),
            SessionError::ResponseEncodingFailed => write!(f, "response_encoding_failed"),
        }
    }
}

impl SessionError {
    pub fn status_code(&self) -> u16 {
        match self {
            SessionError::UnsupportedRequestType(_)
            | SessionError::UnsupportedGameType(_)
            | SessionError::UnsupportedPlayers
            | SessionError::UnsupportedGameParameters
            | SessionError::InconsistentHistory
            | SessionError::InvalidColor(_)
            | SessionError::MissingPosition(_)
            | SessionError::MissingLastMove(_)
            | SessionError::InvalidLastMove { .. } => 400,
            SessionError::StaleRequest => 409,
            SessionError::UnknownStrategy(_) | SessionError::ResponseEncodingFailed => 500,
            SessionError::NoLegalMove => 422,
        }
    }
}

/// `your_turn` への応答
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnReply {
    /// 指し手（CSA）
    Move(String),
    /// 手元の履歴では差分を適用できないので、全履歴の再送を求める
    /// （`webhook_protocol::request_full_history_body`）
    RequestFullHistory,
}

impl TurnReply {
    #[cfg(test)]
    fn into_move(self) -> String {
        match self {
            TurnReply::Move(mv) => mv,
            TurnReply::RequestFullHistory => panic!("指し手ではなく全履歴の要求が返った"),
        }
    }
}

struct GameSession {
    my_color: Color,
    strategy: Box<dyn Strategy + Send>,
    model: GameModel,
    log: ObservationLog,
    /// 次に指される（＝いま決めようとしている）手の番号。Position::move_number()
    /// と同じ規約（初期局面で1、着手のたびに+1、反則は数えない）
    next_move_number: u32,
    /// 現在どちらかが王手されている場合、その色（直近の受理された手が
    /// 王手/詰みを宣言していれば Some、それ以外の受理手で解消済みなら None）
    check_holder: Option<Color>,
    /// このセッションが処理済みの ply（次に処理すべきは +1 から）
    processed_ply: u32,
    /// セッション永続化（`SessionStore::session_dir`）で書き出し済みの
    /// 観測イベント数（`log.events()` の先頭からの個数）
    persisted_events: usize,
    /// dispatcherの再送に対して同じ応答を返すためのrequestIdキャッシュ。
    /// 古い再送でセッションを過去へ巻き戻さないことも目的とする。
    request_cache: HashMap<String, String>,
    request_cache_order: VecDeque<String>,
    /// 戦略を履歴に合わせて選び直したか（最初の着手の前に1回だけ。
    /// 自分の手がもう履歴にあれば内蔵の定跡を外した戦略にする）
    opening_settled: bool,
}

impl GameSession {
    #[cfg(test)]
    fn new(strategy_name: &str, my_color: Color) -> Option<Self> {
        Some(Self::with_strategy(strategy::make(strategy_name)?, my_color))
    }

    fn with_strategy(strategy: Box<dyn Strategy + Send>, my_color: Color) -> Self {
        GameSession {
            my_color,
            strategy,
            model: GameModel::new(my_color),
            log: ObservationLog::default(),
            next_move_number: 1,
            check_holder: None,
            processed_ply: 0,
            persisted_events: 0,
            request_cache: HashMap::new(),
            request_cache_order: VecDeque::new(),
            opening_settled: false,
        }
    }

    /// 自分の手（受理・反則とも）がもう観測ログにあるか
    fn has_own_moves(&self) -> bool {
        self.log
            .events()
            .iter()
            .any(|e| matches!(e, Observation::MyMove { .. } | Observation::MyFoul { .. }))
    }

    /// 永続化ファイルから復元した観測イベントを1件適用する。
    /// `advance` が観測を記録するときの副作用（move_number・check_holder の
    /// 更新規約）と一致させること。
    /// 受理手の手数は適用後の値（`advance` と同じ）へ付け替える: 〜2026-11-24 の永続化ファイルは
    /// 適用前の値で書いてあり、対局の途中で更新をまたぐと1つのファイルに両方の規約が混ざる。
    /// 受理手の手数は直前までの受理手の数で決まるので、ファイルの値によらず再計算してよい
    fn replay_event(&mut self, mut event: Observation) {
        match &mut event {
            Observation::MyMove { move_number, .. } | Observation::OpponentMoved { move_number, .. } => {
                *move_number = self.next_move_number + 1;
                self.next_move_number += 1;
                self.check_holder = None;
            }
            Observation::Check { in_check } => {
                self.check_holder = Some(*in_check);
            }
            Observation::MyFoul { .. } | Observation::OpponentFoul { .. } => {}
        }
        self.log.record(event.clone());
        self.model.apply(&event);
    }
}

type SessionEntry = (Instant, Arc<Mutex<GameSession>>);

pub struct SessionStore {
    strategy_name: String,
    games: Mutex<HashMap<String, SessionEntry>>,
    /// Some なら観測イベント列を `<dir>/<gameId>.jsonl` へ追記し、キャッシュ喪失時
    /// （プロセス再起動・TTL掃除）にそこから復元する。差分プロトコルでは
    /// リクエストから全履歴を再構成できないため、これが唯一の復旧経路
    session_dir: Option<PathBuf>,
    opening_book: Option<crate::rl::forced::ForcedBook>,
}

impl SessionStore {
    pub fn new(strategy_name: String) -> Self {
        SessionStore {
            strategy_name,
            games: Mutex::new(HashMap::new()),
            session_dir: None,
            opening_book: None,
        }
    }

    pub fn with_session_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.session_dir = dir;
        self
    }

    /// 序盤の強制（`TSUITATE_OPEN_BOOK`）。予定は対局IDで決まるので、キャッシュ喪失からの
    /// 復元・作り直しでも同じラインになり、何手目まで指したかは観測ログから数え直す
    pub fn with_opening_book(mut self, book: Option<crate::rl::forced::ForcedBook>) -> Self {
        self.opening_book = book;
        self
    }

    /// 対局ごとのセッションを作る（序盤の強制があれば戦略を包む）
    fn new_session(&self, game_id: &str, my_color: Color) -> Result<GameSession, SessionError> {
        Ok(GameSession::with_strategy(
            self.new_strategy(game_id, my_color, false)?,
            my_color,
        ))
    }

    /// 対局ごとの戦略。`own_moves_in_history` は、戦略が手を選ぶ前の履歴に自分の手がもうあるか
    /// （ついたてランダムの自動の序盤・キャッシュ喪失からの作り直し）。あれば凍結版が内蔵する定跡を外す
    fn new_strategy(
        &self,
        game_id: &str,
        my_color: Color,
        own_moves_in_history: bool,
    ) -> Result<Box<dyn Strategy + Send>, SessionError> {
        let inner = if own_moves_in_history {
            strategy::make_without_builtin_opening(&self.strategy_name)
        } else {
            strategy::make(&self.strategy_name)
        }
        .ok_or_else(|| SessionError::UnknownStrategy(self.strategy_name.clone()))?;
        Ok(crate::rl::forced::wrap_for_game(
            inner,
            self.opening_book.as_ref(),
            game_id,
            my_color,
        ))
    }

    /// 戦略が最初に手を選ぶ前に1回だけ呼ぶ。履歴に自分の手がもうあれば戦略を作り直し、`true` を返す
    /// （作り直した戦略はまだ履歴を食っていないので、呼び出し側でコールドスタートとして prewarm する）
    fn settle_opening(&self, game_id: &str, session: &mut GameSession) -> Result<bool, SessionError> {
        if session.opening_settled {
            return Ok(false);
        }
        session.opening_settled = true;
        if !session.has_own_moves() {
            return Ok(false);
        }
        session.strategy = self.new_strategy(game_id, session.my_color, true)?;
        Ok(true)
    }

    /// メモリ上のセッションのキー。同じBot（や Secret を共有する派生Bot）が1局の両方の席に
    /// 座ることがあるので、対局IDだけでなく色でも分ける
    fn session_key(game_id: &str, my_color: Color) -> String {
        format!("{game_id}:{}", color_letter(my_color))
    }

    /// 永続化ファイル（`<dir>/<gameId>.<b|w>.jsonl`）
    fn session_file(&self, game_id: &str, my_color: Color) -> Option<PathBuf> {
        let dir = self.session_dir.as_ref()?;
        Some(dir.join(format!(
            "{}.{}.jsonl",
            sanitize_game_id(game_id),
            color_letter(my_color)
        )))
    }

    /// 〜2026-12-08 の永続化ファイル（`<dir>/<gameId>.jsonl`、色はファイルの中に持つ）。
    /// 更新をまたいだ対局を復元するためだけに読む
    fn legacy_session_file(&self, game_id: &str) -> Option<PathBuf> {
        let dir = self.session_dir.as_ref()?;
        Some(dir.join(format!("{}.jsonl", sanitize_game_id(game_id))))
    }

    /// 終局通知（`game_end`）を受けたら、その対局のセッションと永続化ファイルを捨てる
    /// （各Bot・各対局につき1回しか来ず再送もないので、取りこぼした分は従来どおり TTL で消える）
    pub fn finish_game(&self, game_id: &str) {
        let mut games = self.games.lock().expect("games mutex poisoned");
        for color in [Color::Sente, Color::Gote] {
            games.remove(&Self::session_key(game_id, color));
            if let Some(path) = self.session_file(game_id, color) {
                let _ = fs::remove_file(path);
            }
        }
        if let Some(path) = self.legacy_session_file(game_id) {
            let _ = fs::remove_file(path);
        }
    }

    #[cfg(test)]
    fn legacy_session_file_for_test(&self, game_id: &str) -> Option<PathBuf> {
        self.legacy_session_file(game_id)
    }
}

fn color_letter(color: Color) -> &'static str {
    match color {
        Color::Sente => "b",
        Color::Gote => "w",
    }
}

fn sanitize_game_id(game_id: &str) -> String {
    game_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

impl SessionStore {
    /// `has_full_history` は positions が0手目を含む（＝初回リクエスト相当で、
    /// セッションをゼロから作り直せる）かどうか。差分リクエストのときだけ
    /// ディスク復元を試みる（全履歴があるならリクエスト自体が真実で、古い
    /// 永続化ファイルはゲームID再利用の残骸かもしれないため使わない）
    fn session_for(
        &self,
        game_id: &str,
        my_color: Color,
        has_full_history: bool,
    ) -> Result<(Arc<Mutex<GameSession>>, bool), SessionError> {
        let mut games = self.games.lock().expect("games mutex poisoned");
        let now = Instant::now();
        games.retain(|_, (last_seen, _)| now.duration_since(*last_seen) < SESSION_TTL);
        self.prune_stale_session_files();

        let key = Self::session_key(game_id, my_color);
        if let Some((last_seen, session)) = games.get_mut(&key) {
            *last_seen = now;
            return Ok((session.clone(), false));
        }

        let session = if has_full_history {
            // 全履歴つき＝作り直せるので、古い永続化ファイルは破棄して新規
            if let Some(path) = self.session_file(game_id, my_color) {
                let _ = fs::remove_file(path);
            }
            None
        } else {
            self.restore_session(game_id, my_color)
        };
        let fresh = match session {
            Some(s) => s,
            None => self.new_session(game_id, my_color)?,
        };
        let arc = Arc::new(Mutex::new(fresh));
        games.insert(key, (now, arc.clone()));
        Ok((arc, true))
    }

    /// 永続化ファイルから観測イベント列を再生してセッションを復元する。
    /// 色不一致・破損・矛盾は None（呼び出し側が新規セッションで続行し、
    /// 差分しか無ければ advance が HistoryGap / MissingPosition で拒否する）
    fn restore_session(&self, game_id: &str, my_color: Color) -> Option<GameSession> {
        let path = self.session_file(game_id, my_color)?;
        // 新しい名前が無ければ更新前の名前で書いた対局を読む。旧名は色で分かれていないので、
        // 新しい名前への写しは色の検査を含む復元が通ってからにする（先に写すと、相手の席の
        // ファイルや壊れた中身が新しい名前に残り、続きの追記もその後ろに足されてしまう）
        let (data, from_legacy) = match fs::read_to_string(&path) {
            Ok(data) => (data, false),
            Err(_) => (fs::read_to_string(self.legacy_session_file(game_id)?).ok()?, true),
        };
        let mut session = self.new_session(game_id, my_color).ok()?;
        for line in data.lines().filter(|l| !l.trim().is_empty()) {
            let parsed: PersistedChunk = serde_json::from_str(line).ok()?;
            if parse_bw_color(&parsed.color) != Some(my_color) {
                return None;
            }
            for event in parsed.events {
                session.replay_event(event);
            }
            session.processed_ply = parsed.processed_ply;
        }
        if session.processed_ply == 0 || !session.model.consistent() {
            return None;
        }
        if from_legacy {
            // 続きは新しい名前へ追記するので、ここまでの中身を写しておく
            fs::write(&path, &data).ok()?;
        }
        session.persisted_events = session.log.events().len();
        Some(session)
    }

    /// advance で新しく積まれた観測イベントを追記する。失敗しても対局は
    /// 続行する（永続化はベストエフォート。次回また末尾から追記を試みる）
    fn persist_session(&self, game_id: &str, session: &mut GameSession) {
        let Some(path) = self.session_file(game_id, session.my_color) else {
            return;
        };
        let events = session.log.events();
        if events.len() <= session.persisted_events {
            return;
        }
        let chunk = PersistedChunk {
            color: color_letter(session.my_color).to_string(),
            processed_ply: session.processed_ply,
            events: events[session.persisted_events..].to_vec(),
        };
        let Ok(line) = serde_json::to_string(&chunk) else {
            return;
        };
        let result = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut f| writeln!(f, "{line}"));
        match result {
            Ok(()) => session.persisted_events = events.len(),
            Err(e) => eprintln!(
                "セッション永続化の書き込みに失敗しました ({}): {e}",
                path.display()
            ),
        }
    }

    /// TTLを過ぎた永続化ファイルを掃除する（終局通知が無いプロトコルなので、
    /// メモリ側のセッションTTLと同じ経過時間で消す）
    fn prune_stale_session_files(&self) {
        let Some(dir) = self.session_dir.as_ref() else {
            return;
        };
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let now = SystemTime::now();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let stale = entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|mtime| now.duration_since(mtime).ok())
                .is_some_and(|age| age >= SESSION_TTL);
            if stale {
                let _ = fs::remove_file(path);
            }
        }
    }

    #[cfg(test)]
    fn session_count(&self) -> usize {
        self.games.lock().unwrap().len()
    }
}

/// リクエストを検証し、キャッシュされた（または新規の）ゲームセッションを
/// 現在のplyまで進めたうえで着手を選び、CSA文字列で返す。
/// 差分リクエストを手元の履歴に足せないときは `TurnReply::RequestFullHistory` を返す
/// （全履歴のリクエストには返さない。全履歴を受け取った直後の再要求は投了扱いになる）
pub fn choose_move(store: &SessionStore, req: &BotTurnRequest) -> Result<TurnReply, SessionError> {
    if req.kind != "your_turn" {
        return Err(SessionError::UnsupportedRequestType(req.kind.clone()));
    }
    // 差分化後、`game` は初回リクエストにしか含まれない。検証も初回のみで、
    // 非対応のゲームは初回で拒否されてセッションが作られないため、以後の
    // 差分リクエストも（履歴が無いことにより）先へ進まない
    if let Some(game) = &req.game {
        if game.kind != SUPPORTED_GAME_TYPE {
            return Err(SessionError::UnsupportedGameType(game.kind.clone()));
        }
        if game.required_players.b != 1 || game.required_players.w != 1 {
            return Err(SessionError::UnsupportedPlayers);
        }
        validate_game_parameters(game)?;
    }
    let my_color =
        parse_bw_color(&req.color).ok_or_else(|| SessionError::InvalidColor(req.color.clone()))?;

    let has_full_history = req.positions.contains_key("0");
    // 全履歴の再送を求めてよいのは差分リクエストだけ
    let may_request_full_history = req.base_ply.is_some() && !has_full_history;
    let (arc, new_session) = store.session_for(&req.game_id, my_color, has_full_history)?;
    let mut session = arc.lock().expect("session mutex poisoned");

    if !req.request_id.is_empty() {
        if let Some(cached) = session.request_cache.get(&req.request_id) {
            return Ok(TurnReply::Move(cached.clone()));
        }
    }

    // requestIdキャッシュから外れた遅延再送で、進行済みセッションを過去へ
    // 巻き戻すと、その後の履歴を二重適用するため拒否する。
    if session.processed_ply > req.ply {
        return Err(SessionError::StaleRequest);
    }

    // 差分リクエストは basePly+1 からしか含まないので、保持済みply（復元込み）が
    // basePly に届いていなければ適用できない（前回リクエストの取りこぼし・復元できない
    // キャッシュ喪失）。advance を汚す前に検知して全履歴の再送を求める（保持済みが
    // 先行しているぶんには差分が重複するだけで、advance が処理済みplyを読み飛ばす）
    if let Some(base) = req.base_ply {
        if session.processed_ply < base && may_request_full_history {
            eprintln!(
                "[{}] 履歴が足りない（保持済み ply={} < basePly={base}）ので全履歴を求める",
                req.game_id, session.processed_ply
            );
            return Ok(TurnReply::RequestFullHistory);
        }
    }

    let mut cold_start = new_session;
    if let Err(e) = advance(&mut session, &req.positions, req.ply) {
        if !has_full_history {
            if may_request_full_history {
                // 差分が手元の履歴に足せない（ply の欠け等）。適用できたところまでは正しいので
                // セッションはそのまま残し、全履歴で続きを読む
                eprintln!("[{}] 差分を適用できない（{e}）ので全履歴を求める", req.game_id);
                return Ok(TurnReply::RequestFullHistory);
            }
            return Err(e);
        }
        // 想定外の食い違い（プロセス再起動直後でキャッシュが空、ply欠落等）は
        // セッションを作り直して0手目からやり直す
        *session = store.new_session(&req.game_id, my_color)?;
        if let Some(path) = store.session_file(&req.game_id, my_color) {
            let _ = fs::remove_file(path);
        }
        advance(&mut session, &req.positions, req.ply)?;
        cold_start = true;
    }
    // ついたてランダム: 最初に手を選ぶ前の履歴に自分の手（サーバーが自動で指した序盤）があれば、
    // 序盤の定跡を外した戦略に作り直す（作り直した戦略は履歴をまだ食っていないので prewarm する）
    if store.settle_opening(&req.game_id, &mut session)? {
        cold_start = true;
    }

    if !session.model.consistent() {
        return Err(SessionError::InconsistentHistory);
    }
    store.persist_session(&req.game_id, &mut session);
    let view = build_player_view(&session, req)?;
    let mut foul_tried = collect_foul_tried(&session.log, session.next_move_number);
    let mut deduced_illegal = HashSet::new();
    exclude_moves_on_known_opponent(&session.log, &view, &mut deduced_illegal);

    let GameSession { strategy, log, .. } = &mut *session;
    if cold_start {
        // 一括 update だと長い履歴で粒子が完全枯渇するため、自分の手番ごとに
        // 逐次 prewarm してから choose する（bin/scenario.rs::prewarm_strategy
        // と同じ手当て。通常の増分パスは choose 自体の内部 update で十分）
        let budget_ms = std::env::var("TSUITATE_COLD_START_PREWARM_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_COLD_START_PREWARM_MS);
        strategy::prewarm_strategy_with_budget(
            &mut **strategy,
            &view,
            log,
            Some(Duration::from_millis(budget_ms)),
        );
    }
    let chosen = choose_avoiding_deduced_illegal(
        &mut **strategy,
        &view,
        log,
        &mut foul_tried,
        &deduced_illegal,
    );
    let usi = chosen.ok_or(SessionError::NoLegalMove)?;

    let model = &session.model;
    let csa = usi_move_to_csa(my_color, &usi, |c| {
        model
            .my_pieces()
            .into_iter()
            .find(|p| p.square == make_usi_square(c))
            .map(|p| p.role)
    })
    .ok_or(SessionError::ResponseEncodingFailed)?;

    if !req.request_id.is_empty() {
        const REQUEST_CACHE_LIMIT: usize = 128;
        session
            .request_cache
            .insert(req.request_id.clone(), csa.clone());
        session
            .request_cache_order
            .push_back(req.request_id.clone());
        while session.request_cache_order.len() > REQUEST_CACHE_LIMIT {
            if let Some(old) = session.request_cache_order.pop_front() {
                session.request_cache.remove(&old);
            }
        }
    }
    Ok(TurnReply::Move(csa))
}

/// `Strategy::choose` に渡す `foul_tried` は、王手中は `CheckSolver` へも
/// 「実際に試みて反則になった手」という証拠としてそのまま流れ込む（凍結版
/// 含め全戦略共通の規約で、trait signature を変えない限り経路を分けられない）。
/// `exclude_moves_on_known_opponent` の演繹的除外（占有マスへの打ち・
/// そこを飛び越える長距離移動）を無条件に `foul_tried` へ混ぜると、実際には
/// 一度も試していない手が「反則だった」という誤った証拠として扱われ、
/// 無関係な王手駒仮説を誤って減衰させかねない
/// （占有マスの駒が王手駒仮説と紛らわしく `check.rs` の `base` から一時的に
/// 取り除かれるケースで顕在化する）。
///
/// そのため演繹的除外は事前に `foul_tried` へ混ぜず、戦略が実際にそれを
/// 選んだ場合だけ事後的に足して選び直させる。選ばれなかった除外候補は
/// 一切証拠として扱わないため、汚染は「戦略が現に選ぼうとした手」だけに
/// 限定される（サーバーへ反則を1回無駄撃ちする代わりに、ローカルで
/// 選び直す点は元の意図のまま）
fn choose_avoiding_deduced_illegal(
    strategy: &mut dyn Strategy,
    view: &PlayerView,
    log: &ObservationLog,
    foul_tried: &mut HashSet<String>,
    deduced_illegal: &HashSet<String>,
) -> Option<String> {
    // deduced_illegal に含まれる手は candidate_moves から1つずつ確実に
    // 除外されていくため、高々 deduced_illegal.len() 回で終端する
    for _ in 0..=deduced_illegal.len() {
        let chosen = strategy.choose(view, log, foul_tried)?;
        if !deduced_illegal.contains(&chosen) {
            return Some(chosen);
        }
        foul_tried.insert(chosen);
    }
    None
}

/// 直近まで消化済みのログの末尾から、今回の手番で自分が試みた反則（まだ
/// move_number が進んでいないもの）を集める。client.rs の
/// `state.foul_tried`（move_number が変わったらクリア）と同じ規約
fn collect_foul_tried(log: &ObservationLog, current_move_number: u32) -> HashSet<String> {
    log.events()
        .iter()
        .filter_map(|e| match e {
            Observation::MyFoul { move_number, usi } if *move_number == current_move_number => {
                Some(usi.clone())
            }
            _ => None,
        })
        .collect()
}

/// 相手が直前の正規手で自駒を取った升には、相手の着手駒が確実に存在する。
/// 打ちは駒を取れないため、その升への駒打ちは粒子推定によらず必ず反則になる。
/// 呼び出し側（`choose_avoiding_deduced_illegal`）が `foul_tried` とは別に
/// 保持し、戦略が実際にそれを選んだ場合だけ事後的に反則として扱う
/// （`foul_tried` へ直接混ぜない理由は同関数のコメント参照）。
///
/// それより古い捕獲升は相手駒が既に動いた可能性があるので使わない。自分が
/// 王手回避を反則にされた場合も盤面は変わらず、直前の捕獲升は引き続き有効。
fn exclude_moves_on_known_opponent(
    log: &ObservationLog,
    view: &PlayerView,
    excluded: &mut HashSet<String>,
) {
    let mut occupied = HashSet::new();
    if let Some(square) = log
        .events()
        .iter()
        .rev()
        .find_map(|event| match event {
            Observation::OpponentMoved {
                captured_my_piece_at,
                ..
            } => Some(
                captured_my_piece_at
                    .as_deref()
                    .and_then(crate::board::parse_usi_square),
            ),
            _ => None,
        })
        .flatten()
    {
        occupied.insert(square);
    }

    // 王手中でない非歩の駒打ちが反則になった場合、候補生成が既知の
    // 二歩・行き所のない駒を除外しているため、着地点は相手駒で占有されている。
    // 同じ手番中は反則で盤面が変わらないので、これも確定情報として使う。
    if !view.you_in_check {
        for event in log.events() {
            let Observation::MyFoul { move_number, usi } = event else {
                continue;
            };
            if *move_number != view.move_number {
                continue;
            }
            if let Some(ShogiMove::Drop { role, to }) = crate::shogi::parse_usi(usi) {
                if role != crate::protocol::Role::Pawn {
                    occupied.insert(to);
                }
            }
        }
    }

    if occupied.is_empty() {
        return;
    }

    // 駒打ちは着地点そのもの、盤上の長距離移動は確定占有升を
    // 飛び越える場合が必ず反則になる。着地点への盤上移動（捕獲）は許可する。
    let candidates = strategy::candidate_moves(view, &HashSet::new());
    for square in occupied {
        for (usi, mv) in &candidates {
            let blocked = match mv {
                ShogiMove::Drop { to, .. } => *to == square,
                ShogiMove::Board { from, to, .. } => crosses_square(*from, *to, square),
            };
            if blocked {
                excluded.insert(usi.clone());
            }
        }
    }
}

fn crosses_square(
    from: crate::board::Coord,
    to: crate::board::Coord,
    square: crate::board::Coord,
) -> bool {
    let df = to.file - from.file;
    let dr = to.rank - from.rank;
    let aligned = (df == 0 || dr == 0 || df.abs() == dr.abs()) && (df != 0 || dr != 0);
    if !aligned {
        return false;
    }
    let step_file = df.signum();
    let step_rank = dr.signum();
    let mut current = crate::board::Coord {
        file: from.file + step_file,
        rank: from.rank + step_rank,
    };
    while current != to {
        if current == square {
            return true;
        }
        current.file += step_file;
        current.rank += step_rank;
    }
    false
}

/// エンジンが標準ついたて用に固定実装されているため、ゲーム設定も標準値だけを
/// 受理する。`param` がない旧形式のテストpayloadは標準値として扱う。
fn validate_game_parameters(game: &crate::webhook_protocol::GameInfo) -> Result<(), SessionError> {
    let Some(param) = game.param.as_deref() else {
        return Ok(());
    };
    let mut values = HashMap::new();
    for pair in param.split('&') {
        let Some((key, value)) = pair.split_once('=') else {
            continue;
        };
        values.insert(key, value.replace("%2F", "/").replace("%2f", "/"));
    }
    let standard_board = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL";
    let standard = [
        ("initial_board", standard_board),
        ("promotion_rank", "3"),
        ("foul_limits", "9.9"),
        ("draw_move_count", "150"),
        ("enable_try_rule", "false"),
    ];
    if standard
        .iter()
        .any(|(key, expected)| values.get(key).is_some_and(|actual| actual != expected))
    {
        return Err(SessionError::UnsupportedGameParameters);
    }
    Ok(())
}

fn build_player_view(
    session: &GameSession,
    req: &BotTurnRequest,
) -> Result<PlayerView, SessionError> {
    let current_fouls = req
        .positions
        .get(&req.ply.to_string())
        .and_then(|entry| entry.fouls);
    let (you_fouls, opponent_fouls) = if let Some(current) = current_fouls {
        // 差分リクエストには0手目が含まれないので、開始残数は標準の初期値
        // （9,9。非標準の foul_limits は初回の validate_game_parameters で
        // 拒否済み）で補完する
        let start_fouls = start_fouls(&req.positions);
        let (you_start, opp_start) = split_by_color(session.my_color, start_fouls);
        let (you_remaining, opp_remaining) =
            split_by_color(session.my_color, (current.b, current.w));
        (
            you_start.saturating_sub(you_remaining),
            opp_start.saturating_sub(opp_remaining),
        )
    } else {
        (session.model.my_fouls(), session.model.opponent_fouls())
    };

    Ok(PlayerView {
        game_id: req.game_id.clone(),
        your_color: session.my_color,
        your_pieces: session.model.my_pieces(),
        your_hand: session.model.my_hand(),
        turn: session.my_color,
        move_number: session.next_move_number,
        // このサイトの clocks は戦略の意思決定に使われない（TSUITATE_THINK_BUDGET_MS
        // による固定の思考予算で足りている）ため、プレースホルダで埋める
        clocks: ClockState {
            sente_ms: 0,
            gote_ms: 0,
            running: None,
            server_time: 0,
        },
        fouls: FoulCounts {
            you: you_fouls,
            opponent: opponent_fouls,
        },
        you_in_check: session.check_holder == Some(session.my_color),
        opponent_in_check: false,
        status: GameStatus::Playing,
    })
}

/// 開始時の反則残数。差分リクエストには0手目が含まれないため、無ければ
/// 標準ついたての初期残数（9,9）として扱う（非標準の foul_limits は初回の
/// validate_game_parameters で拒否済み。fouls 自体も契約上任意フィールド）
fn start_fouls(positions: &HashMap<String, PositionEntry>) -> (u32, u32) {
    positions
        .get("0")
        .and_then(|entry| entry.fouls)
        .map(|f| (f.b, f.w))
        .unwrap_or((9, 9))
}

fn split_by_color(color: Color, (b, w): (u32, u32)) -> (u32, u32) {
    match color {
        Color::Sente => (b, w),
        Color::Gote => (w, b),
    }
}

/// セッションを `session.processed_ply + 1` から `target_ply` まで進める。
/// 各plyの `lastMove`(CSA) の符号から手番側を判定し（自分の手は常に開示、
/// 相手の手は捕獲時のみ移動先マスが判明）、Observation を組み立てて記録する。
fn advance(
    session: &mut GameSession,
    positions: &HashMap<String, PositionEntry>,
    target_ply: u32,
) -> Result<(), SessionError> {
    if session.processed_ply > target_ply {
        return Err(SessionError::MissingPosition(target_ply));
    }
    for ply in (session.processed_ply + 1)..=target_ply {
        let entry = positions
            .get(&ply.to_string())
            .ok_or(SessionError::MissingPosition(ply))?;
        let raw = entry
            .last_move
            .as_deref()
            .ok_or(SessionError::MissingLastMove(ply))?;
        let parsed = parse_csa_move(raw).ok_or_else(|| SessionError::InvalidLastMove {
            ply,
            raw: raw.to_string(),
        })?;
        let info = entry.last_info.unwrap_or(0);
        let is_foul = is_foul_info(info);
        let mover = parsed.mover;

        let event = if mover == session.my_color {
            let usi = match parsed.kind {
                CsaMoveKind::Board {
                    from,
                    to,
                    role_after,
                } => {
                    // 成りの判定は wasPromotion だけに頼らない。実戦 dispatcher は
                    // **反則エントリで `wasPromotion: false` を明示的に返す**
                    // （着手が適用されなかったので「成りは起きていない」扱い。
                    // 2026-08-19 に VPS ログ 1,302 反則行で確認: 成駒コード付きの
                    // 反則 202 件すべてが false）。欠落時だけの復元では
                    // `Some(false)` を素通しして `4g4a+` の反則を `4g4a` と記録し、
                    // foul_tried の完全一致から漏れて同じ成り手を反則し続けていた
                    // （実測: 同一成り手の連続反則 65 回、`+4741NY` ×4 等）。
                    // そこで「着手前に from にあった自駒の成り先 == 着手後の駒種
                    // 2文字」なら常に成りとみなす。役に立つ比較ができない場合
                    // （from に自駒が見つからない、成れない駒種等。存在しない駒を
                    // 動かす反則など role_after が pre-role と無関係な場合を含む）
                    // は wasPromotion の値（欠落なら不成）に従う
                    let role_after_is_promotion_of_pre_role = session
                        .model
                        .my_pieces()
                        .into_iter()
                        .find(|p| p.square == make_usi_square(from))
                        .and_then(|p| promote_role(p.role))
                        == Some(role_after);
                    let promoted =
                        role_after_is_promotion_of_pre_role || entry.was_promotion == Some(true);
                    make_usi_move(from, to, promoted)
                }
                CsaMoveKind::Drop { role, to } => {
                    make_usi_drop(role, to).ok_or_else(|| SessionError::InvalidLastMove {
                        ply,
                        raw: raw.to_string(),
                    })?
                }
                CsaMoveKind::Masked { .. } => {
                    return Err(SessionError::InvalidLastMove {
                        ply,
                        raw: raw.to_string(),
                    });
                }
            };
            // 手数の規約は審判・Socket.IO 版と同じ: 反則は今の手数、受理手は適用後の手数（初手が 2）。
            // 〜2026-11-24 は受理手を適用前の手数（初手が 1）で付けていて、方策ネットの鮮度のプレーンが
            // 学習（審判の規約）より1手ぶん古く出ていた。永続化した古いログは `replay_event` が付け替える
            if is_foul {
                Observation::MyFoul {
                    move_number: session.next_move_number,
                    usi,
                }
            } else {
                let captured = entry.last_capture.as_deref().and_then(parse_capture_letter);
                Observation::MyMove {
                    move_number: session.next_move_number + 1,
                    usi,
                    captured,
                }
            }
        } else if is_foul {
            let count = opponent_foul_count(session, positions, ply, mover)?;
            Observation::OpponentFoul { count }
        } else {
            let captured_my_piece_at = match parsed.kind {
                CsaMoveKind::Masked { to } => to.map(make_usi_square),
                _ => {
                    return Err(SessionError::InvalidLastMove {
                        ply,
                        raw: raw.to_string(),
                    });
                }
            };
            Observation::OpponentMoved {
                move_number: session.next_move_number + 1,
                captured_my_piece_at,
            }
        };

        session.log.record(event.clone());
        session.model.apply(&event);

        if !is_foul {
            session.next_move_number += 1;
            session.check_holder = if is_check_info(info) {
                Some(mover.other())
            } else {
                None
            };
            if is_check_info(info) {
                let in_check = mover.other();
                session.log.record(Observation::Check { in_check });
                session.model.apply(&Observation::Check { in_check });
            }
        }
        session.processed_ply = ply;
    }
    Ok(())
}

/// 相手の残り反則数（`fouls`）から累計反則回数を逆算する。開始値は0手目
/// （初期局面）の残り数から読み、差分リクエストで0手目が無ければ標準の
/// 初期残数（9,9）とみなす
fn opponent_foul_count(
    session: &GameSession,
    positions: &HashMap<String, PositionEntry>,
    ply: u32,
    mover: Color,
) -> Result<u32, SessionError> {
    let (start_b, start_w) = start_fouls(positions);
    let current = positions
        .get(&ply.to_string())
        .and_then(|entry| entry.fouls);
    let Some((cur_b, cur_w)) = current.map(|f| (f.b, f.w)) else {
        return Ok(session
            .log
            .events()
            .iter()
            .filter(|event| matches!(event, Observation::OpponentFoul { .. }))
            .count() as u32
            + 1);
    };
    let (start, cur) = match mover {
        Color::Sente => (start_b, cur_b),
        Color::Gote => (start_w, cur_w),
    };
    Ok(start.saturating_sub(cur))
}

/// webhook 版と Socket.IO 版の一致の検査（審判で1局を進めて手番ごとに突き合わせる）
#[cfg(test)]
#[path = "webhook_parity_tests.rs"]
mod webhook_parity;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::Role;
    use crate::shogi::{Position, ShogiMove, promote_role};
    use crate::webhook_csa::{role_to_csa2, to_csa_square};
    use crate::webhook_protocol::{
        FoulsField, GameInfo, INFO_CHECK, INFO_FOUL, INFO_NONE, RequiredPlayers,
    };

    fn initial_entry() -> PositionEntry {
        PositionEntry {
            sfen: "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1".into(),
            fouls: Some(FoulsField { b: 9, w: 9 }),
            last_move: None,
            last_info: None,
            last_capture: None,
            was_promotion: None,
        }
    }

    fn game_info(kind: &str) -> GameInfo {
        GameInfo {
            kind: kind.into(),
            required_players: RequiredPlayers { b: 1, w: 1 },
            param: None,
        }
    }

    fn request(
        game_id: &str,
        color: &str,
        ply: u32,
        positions: HashMap<String, PositionEntry>,
    ) -> BotTurnRequest {
        BotTurnRequest {
            kind: "your_turn".into(),
            request_id: "r1".into(),
            bot_id: None,
            bot_params: None,
            game_id: game_id.into(),
            color: color.into(),
            number: 0,
            ply,
            base_ply: None,
            deadline_ms: 5000,
            positions,
            game: Some(game_info(SUPPORTED_GAME_TYPE)),
        }
    }

    /// 差分化後の2回目以降のリクエスト（`game` なし・`basePly` あり・
    /// positions は base_ply+1..=ply の差分だけ）
    fn subsequent_request(
        game_id: &str,
        color: &str,
        base_ply: u32,
        ply: u32,
        positions: HashMap<String, PositionEntry>,
        request_id: &str,
    ) -> BotTurnRequest {
        BotTurnRequest {
            kind: "your_turn".into(),
            request_id: request_id.into(),
            bot_id: None,
            bot_params: None,
            game_id: game_id.into(),
            color: color.into(),
            number: 0,
            ply,
            base_ply: Some(base_ply),
            deadline_ms: 0,
            positions,
            game: None,
        }
    }

    #[test]
    fn rejects_unsupported_game_type() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let mut req = request("g1", "b", 0, positions);
        req.game = Some(game_info("カスタム"));
        let err = choose_move(&store, &req).unwrap_err();
        assert!(matches!(err, SessionError::UnsupportedGameType(_)));
        assert_eq!(err.status_code(), 400);
    }

    #[test]
    fn rejects_relay_format() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let mut req = request("g1", "b", 0, positions);
        req.game.as_mut().unwrap().required_players = RequiredPlayers { b: 2, w: 1 };
        let err = choose_move(&store, &req).unwrap_err();
        assert!(matches!(err, SessionError::UnsupportedPlayers));
    }

    #[test]
    fn opening_book_forces_the_first_move() {
        let book = crate::rl::forced::book_from_json(
            r#"{"lines":[{"moves":["5g5f","2h5h"],"category":"nakabisha"}]}"#,
            1.0,
            None,
            crate::rl::forced::ForcedSides::Both,
        )
        .unwrap();
        let store = SessionStore::new("heuristic".into()).with_opening_book(Some(book));
        for id in ["g1", "g2", "g3"] {
            let mut positions = HashMap::new();
            positions.insert("0".to_string(), initial_entry());
            assert_eq!(choose_move(&store, &request(id, "b", 0, positions)).unwrap().into_move(), "+5756FU");
        }
    }

    #[test]
    fn first_move_from_initial_position_returns_legal_looking_move() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let req = request("g1", "b", 0, positions);
        let mv = choose_move(&store, &req).unwrap().into_move();
        // 7文字固定・先手番の符号
        assert_eq!(mv.len(), 7);
        assert!(mv.starts_with('+'));
        assert_eq!(store.session_count(), 1);

        // 同じrequestIdの再送は戦略を再実行せず、同じ応答を返す
        assert_eq!(choose_move(&store, &req).unwrap().into_move(), mv);
    }

    #[test]
    fn missing_fouls_use_standard_default() {
        let store = SessionStore::new("heuristic".into());
        let mut entry = initial_entry();
        entry.fouls = None;
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), entry);
        let req = request("g-default-fouls", "b", 0, positions);
        assert!(choose_move(&store, &req).is_ok());
    }

    #[test]
    fn reuses_cached_session_across_incremental_requests() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let req0 = request("g1", "b", 0, positions.clone());
        choose_move(&store, &req0).unwrap().into_move();
        assert_eq!(store.session_count(), 1);

        // 黒が7六歩、白が3四歩と進んだあと、再び黒番
        positions.insert(
            "1".to_string(),
            PositionEntry {
                sfen: "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2".into(),
                fouls: Some(FoulsField { b: 9, w: 9 }),
                last_move: Some("+7776FU".into()),
                last_info: Some(INFO_NONE),
                last_capture: None,
                was_promotion: Some(false),
            },
        );
        positions.insert(
            "2".to_string(),
            PositionEntry {
                sfen: "lnsgkgsnl/1r5b1/pp1ppppp/9/2p6/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 3".into(),
                fouls: Some(FoulsField { b: 9, w: 9 }),
                last_move: Some("-0000ZZ".into()),
                last_info: Some(INFO_NONE),
                last_capture: None,
                was_promotion: Some(false),
            },
        );
        let req2 = request("g1", "b", 2, positions);
        let mv = choose_move(&store, &req2).unwrap().into_move();
        assert_eq!(mv.len(), 7);
        assert!(mv.starts_with('+'));
        // 同じ gameId なのでセッションは1件のまま（作り直されていない）
        assert_eq!(store.session_count(), 1);
    }

    fn move_entry(last_move: &str, last_info: u8) -> PositionEntry {
        PositionEntry {
            sfen: "masked".into(),
            fouls: None,
            last_move: Some(last_move.into()),
            last_info: Some(last_info),
            last_capture: None,
            was_promotion: Some(false),
        }
    }

    /// 差分化後の2回目以降（`game` なし・0手目なし・basePly+1..=ply だけ）でも
    /// キャッシュ済みセッションが増分適用できる
    #[test]
    fn subsequent_diff_request_advances_cached_session() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let mv0 = choose_move(&store, &request("g-diff", "b", 0, positions)).unwrap().into_move();

        let mut diff = HashMap::new();
        diff.insert("1".to_string(), move_entry(&mv0, INFO_NONE));
        diff.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let req = subsequent_request("g-diff", "b", 0, 2, diff, "r2");
        let mv = choose_move(&store, &req).unwrap().into_move();
        assert_eq!(mv.len(), 7);
        assert!(mv.starts_with('+'));
        assert_eq!(store.session_count(), 1);
    }

    /// basePly が保持済みplyより先の差分には全履歴の再送を求め、セッションを壊さない
    /// （正しい差分が後から来ればそのまま続行できる）
    #[test]
    fn history_gap_requests_full_history_without_wrecking_session() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let mv0 = choose_move(&store, &request("g-gap", "b", 0, positions)).unwrap().into_move();

        // 保持済みは ply0 なのに basePly=2 の差分が届いた（前回リクエストの取りこぼし）
        let mut skipped = HashMap::new();
        skipped.insert("3".to_string(), move_entry("+7776FU", INFO_NONE));
        let reply = choose_move(&store, &subsequent_request("g-gap", "b", 2, 3, skipped, "r2")).unwrap();
        assert_eq!(reply, TurnReply::RequestFullHistory);

        // セッションは無傷なので、正しい差分（basePly=0）は適用できる
        let mut diff = HashMap::new();
        diff.insert("1".to_string(), move_entry(&mv0, INFO_NONE));
        diff.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let mv = choose_move(&store, &subsequent_request("g-gap", "b", 0, 2, diff, "r3")).unwrap().into_move();
        assert_eq!(mv.len(), 7);
    }

    /// キャッシュ喪失（再起動相当）後の差分リクエストは、永続化なしなら全履歴の再送を求め、
    /// 同じ requestId で届いた全履歴（basePly なし・game つき）から作り直して指す
    #[test]
    fn cache_loss_without_session_dir_recovers_with_full_history() {
        let store = SessionStore::new("heuristic".into());
        let mut diff = HashMap::new();
        diff.insert("3".to_string(), move_entry("+5756FU", INFO_NONE));
        diff.insert("4".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let reply = choose_move(&store, &subsequent_request("g-lost", "b", 2, 4, diff, "g-lost:4:b:0")).unwrap();
        assert_eq!(reply, TurnReply::RequestFullHistory);

        let mut full = HashMap::new();
        full.insert("0".to_string(), initial_entry());
        full.insert("1".to_string(), move_entry("+7776FU", INFO_NONE));
        full.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
        full.insert("3".to_string(), move_entry("+5756FU", INFO_NONE));
        full.insert("4".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let mut recovery = request("g-lost", "b", 4, full);
        recovery.request_id = "g-lost:4:b:0".into();
        let mv = choose_move(&store, &recovery).unwrap().into_move();
        assert!(mv.starts_with('+'));
    }

    /// 全履歴のリクエストには、読めなくても全履歴を求め返さない（受け取った直後の再要求は投了扱い）
    #[test]
    fn full_history_request_never_asks_for_full_history_again() {
        let store = SessionStore::new("heuristic".into());
        let mut full = HashMap::new();
        full.insert("0".to_string(), initial_entry());
        full.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE)); // ply1 が欠けている
        let err = choose_move(&store, &request("g-broken", "b", 2, full)).unwrap_err();
        assert!(matches!(err, SessionError::MissingPosition(1)));
    }

    /// ついたてランダム: 初回リクエストが自動の序盤の後（ply>0）から始まり、履歴に自分の手として
    /// 自動で指された手も入る。履歴どおりに盤面を進めてから指す
    #[test]
    fn random_opening_first_request_replays_auto_moves() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        positions.insert("1".to_string(), move_entry("+7776FU", INFO_NONE));
        positions.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
        positions.insert("3".to_string(), move_entry("+2726FU", INFO_NONE));
        positions.insert("4".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let mv = choose_move(&store, &request("g-random", "b", 4, positions)).unwrap().into_move();
        assert!(mv.starts_with('+'));
        {
            let games = store.games.lock().unwrap();
            let session = games[&SessionStore::session_key("g-random", Color::Sente)].1.lock().unwrap();
            assert_eq!(session.processed_ply, 4);
            assert_eq!(session.next_move_number, 5);
            let pawns: Vec<_> = session
                .model
                .my_pieces()
                .into_iter()
                .filter(|p| p.role == Role::Pawn)
                .map(|p| p.square.clone())
                .collect();
            assert!(pawns.contains(&"7f".to_string()) && pawns.contains(&"2f".to_string()), "{pawns:?}");
            assert!(!pawns.contains(&"7g".to_string()) && !pawns.contains(&"2g".to_string()));
        }

        // 2回目以降はふつうの差分
        let mut diff = HashMap::new();
        diff.insert("5".to_string(), move_entry(&mv, INFO_NONE));
        diff.insert("6".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let mv2 = choose_move(&store, &subsequent_request("g-random", "b", 4, 6, diff, "r2")).unwrap().into_move();
        assert!(mv2.starts_with('+'));
    }

    /// 後手の初回リクエストも同じ（自動の序盤の後、先手の手番が終わってから届く）
    #[test]
    fn random_opening_first_request_as_gote() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        positions.insert("1".to_string(), move_entry("+0000ZZ", INFO_NONE));
        positions.insert("2".to_string(), move_entry("-3334FU", INFO_NONE));
        positions.insert("3".to_string(), move_entry("+0000ZZ", INFO_NONE));
        positions.insert("4".to_string(), move_entry("-8384FU", INFO_NONE));
        positions.insert("5".to_string(), move_entry("+0000ZZ", INFO_NONE));
        let mv = choose_move(&store, &request("g-random-w", "w", 5, positions)).unwrap().into_move();
        assert!(mv.starts_with('-'));
    }

    /// 自動の序盤で自分の手がラインと違えば、序盤の強制（TSUITATE_OPEN_BOOK）はラインの続きを指さない。
    /// ラインどおりなら続きを指す
    #[test]
    fn random_opening_does_not_continue_a_mismatched_book_line() {
        let book = || {
            crate::rl::forced::book_from_json(
                r#"{"lines":[{"moves":["7g7f","2g2f","5g5f","2h5h"],"category":"x"}]}"#,
                1.0,
                None,
                crate::rl::forced::ForcedSides::Both,
            )
            .unwrap()
        };
        let auto = |own2: &str| {
            let mut positions = HashMap::new();
            positions.insert("0".to_string(), initial_entry());
            positions.insert("1".to_string(), move_entry("+7776FU", INFO_NONE));
            positions.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
            positions.insert("3".to_string(), move_entry(own2, INFO_NONE));
            positions.insert("4".to_string(), move_entry("-0000ZZ", INFO_NONE));
            positions
        };
        let store = SessionStore::new("heuristic".into()).with_opening_book(Some(book()));
        assert_eq!(
            choose_move(&store, &request("g-book-match", "b", 4, auto("+2726FU"))).unwrap().into_move(),
            "+5756FU"
        );
        let store = SessionStore::new("heuristic".into()).with_opening_book(Some(book()));
        let moves: HashSet<String> = (0..12)
            .map(|i| {
                choose_move(&store, &request(&format!("g-book-miss{i}"), "b", 4, auto("+6766FU")))
                    .unwrap()
                    .into_move()
            })
            .collect();
        assert!(moves.len() > 1, "ラインの続きを毎回指している: {moves:?}");
    }

    /// 定跡を内蔵した凍結版（Ninja の rl_scratch7w_v4）でも、自動の序盤の後から指せる
    /// （内蔵の定跡を外した中の方策ネットで指す）
    #[test]
    fn random_opening_with_builtin_book_strategy() {
        let store = SessionStore::new("rl_scratch7w_v4".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        positions.insert("1".to_string(), move_entry("+9796FU", INFO_NONE));
        positions.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
        positions.insert("3".to_string(), move_entry("+1716FU", INFO_NONE));
        positions.insert("4".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let mv = choose_move(&store, &request("g-random-ninja", "b", 4, positions)).unwrap().into_move();
        assert!(mv.starts_with('+'), "{mv}");
        let games = store.games.lock().unwrap();
        let session = games[&SessionStore::session_key("g-random-ninja", Color::Sente)].1.lock().unwrap();
        assert!(session.opening_settled);
    }

    /// 同じBot（や Secret を共有する派生Bot）が1局の両方の席に座っても、互いのセッションを潰さない
    #[test]
    fn both_seats_of_one_game_keep_separate_sessions() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let b0 = choose_move(&store, &request("g-both", "b", 0, positions)).unwrap().into_move();

        let mut wpos = HashMap::new();
        wpos.insert("0".to_string(), initial_entry());
        wpos.insert("1".to_string(), move_entry("+0000ZZ", INFO_NONE));
        let w1 = choose_move(&store, &request("g-both", "w", 1, wpos)).unwrap().into_move();
        assert_eq!(store.session_count(), 2);

        let mut diff = HashMap::new();
        diff.insert("1".to_string(), move_entry(&b0, INFO_NONE));
        diff.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let b2 = choose_move(&store, &subsequent_request("g-both", "b", 0, 2, diff, "rb2")).unwrap();
        assert!(matches!(b2, TurnReply::Move(_)), "先手のセッションが残っている");

        let mut wdiff = HashMap::new();
        wdiff.insert("2".to_string(), move_entry(&w1, INFO_NONE));
        wdiff.insert("3".to_string(), move_entry("+0000ZZ", INFO_NONE));
        let w3 = choose_move(&store, &subsequent_request("g-both", "w", 1, 3, wdiff, "rw3")).unwrap();
        assert!(matches!(w3, TurnReply::Move(_)), "後手のセッションが残っている");

        store.finish_game("g-both");
        assert_eq!(store.session_count(), 0);
    }

    /// TSUITATE_WEBHOOK_SESSION_DIR 相当の永続化があれば、キャッシュ喪失後も
    /// ディスクの観測イベント列から復元して差分を継続できる
    #[test]
    fn session_dir_restores_after_cache_loss() {
        let dir = std::env::temp_dir().join(format!(
            "tsuitate-webhook-session-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let store = SessionStore::new("heuristic".into()).with_session_dir(Some(dir.clone()));
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let mv0 = choose_move(&store, &request("g-persist", "b", 0, positions)).unwrap().into_move();

        let mut diff = HashMap::new();
        diff.insert("1".to_string(), move_entry(&mv0, INFO_NONE));
        diff.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let mv1 =
            choose_move(&store, &subsequent_request("g-persist", "b", 0, 2, diff, "r2")).unwrap().into_move();
        assert!(dir.join("g-persist.b.jsonl").exists());

        // プロセス再起動相当: 新しいストアに ply3..4 の差分だけが届く
        let store2 = SessionStore::new("heuristic".into()).with_session_dir(Some(dir.clone()));
        let mut diff2 = HashMap::new();
        diff2.insert("3".to_string(), move_entry(&mv1, INFO_NONE));
        diff2.insert("4".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let mv2 =
            choose_move(&store2, &subsequent_request("g-persist", "b", 2, 4, diff2, "r3")).unwrap().into_move();
        assert_eq!(mv2.len(), 7);
        assert!(mv2.starts_with('+'));

        let _ = fs::remove_dir_all(&dir);
    }

    /// 更新前の名前（`<gameId>.jsonl`）で書いた永続化ファイルからも復元できる
    #[test]
    fn session_dir_restores_from_legacy_file_name() {
        let dir = std::env::temp_dir().join(format!(
            "tsuitate-webhook-session-legacy-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let store = SessionStore::new("heuristic".into()).with_session_dir(Some(dir.clone()));
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let mv0 = choose_move(&store, &request("g-legacy", "b", 0, positions)).unwrap().into_move();
        let mut diff = HashMap::new();
        diff.insert("1".to_string(), move_entry(&mv0, INFO_NONE));
        diff.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let mv1 =
            choose_move(&store, &subsequent_request("g-legacy", "b", 0, 2, diff, "r2")).unwrap().into_move();
        let legacy = store.legacy_session_file_for_test("g-legacy").unwrap();
        fs::rename(dir.join("g-legacy.b.jsonl"), &legacy).unwrap();

        let store2 = SessionStore::new("heuristic".into()).with_session_dir(Some(dir.clone()));
        let mut diff2 = HashMap::new();
        diff2.insert("3".to_string(), move_entry(&mv1, INFO_NONE));
        diff2.insert("4".to_string(), move_entry("-0000ZZ", INFO_NONE));
        let reply = choose_move(&store2, &subsequent_request("g-legacy", "b", 2, 4, diff2, "r3")).unwrap();
        assert!(matches!(reply, TurnReply::Move(_)));
        assert!(dir.join("g-legacy.b.jsonl").exists(), "続きは新しい名前へ書く");

        store2.finish_game("g-legacy");
        assert!(!dir.join("g-legacy.b.jsonl").exists() && !legacy.exists(), "終局で消す");
        let _ = fs::remove_dir_all(&dir);
    }

    /// 旧名のファイルは色で分かれていないので、もう一方の席の復元では使わず、新しい名前へも写さない
    #[test]
    fn legacy_file_of_other_seat_is_not_copied() {
        let dir = std::env::temp_dir().join(format!(
            "tsuitate-webhook-session-legacy-other-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 先手の席が旧名で書いた永続化ファイル
        let store = SessionStore::new("heuristic".into()).with_session_dir(Some(dir.clone()));
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let mv0 = choose_move(&store, &request("g-other", "b", 0, positions)).unwrap().into_move();
        let mut diff = HashMap::new();
        diff.insert("1".to_string(), move_entry(&mv0, INFO_NONE));
        diff.insert("2".to_string(), move_entry("-0000ZZ", INFO_NONE));
        choose_move(&store, &subsequent_request("g-other", "b", 0, 2, diff, "r2")).unwrap().into_move();
        let legacy = store.legacy_session_file_for_test("g-other").unwrap();
        fs::rename(dir.join("g-other.b.jsonl"), &legacy).unwrap();

        // 再起動後、後手の席に差分が届く: 旧名は先手のものなので復元できず、全履歴を求める
        let store2 = SessionStore::new("heuristic".into()).with_session_dir(Some(dir.clone()));
        let mut wdiff = HashMap::new();
        wdiff.insert("4".to_string(), move_entry("-0000ZZ", INFO_NONE));
        wdiff.insert("5".to_string(), move_entry("+0000ZZ", INFO_NONE));
        let reply = choose_move(&store2, &subsequent_request("g-other", "w", 3, 5, wdiff, "rw5")).unwrap();
        assert_eq!(reply, TurnReply::RequestFullHistory);
        assert!(!dir.join("g-other.w.jsonl").exists(), "先手の中身を後手の名前へ写さない");
        assert!(legacy.exists(), "先手の席の復元のために旧名は残す");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn masked_opponent_check_and_capture_updates_view() {
        let mut session = GameSession::new("heuristic", Color::Gote).unwrap();
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        // 先手が後手の2bの角(初期配置)を取りつつ王手をかけた体で合成
        positions.insert(
            "1".to_string(),
            PositionEntry {
                sfen: "ignored".into(),
                fouls: Some(FoulsField { b: 9, w: 9 }),
                last_move: Some("+0022ZZ".into()),
                last_info: Some(INFO_CHECK),
                last_capture: Some("B".into()),
                was_promotion: None,
            },
        );
        advance(&mut session, &positions, 1).unwrap();

        assert_eq!(session.check_holder, Some(Color::Gote));
        assert!(session.model.consistent());
        assert_eq!(session.model.lost_pieces().len(), 1);
        assert_eq!(session.model.lost_pieces()[0].1, Role::Bishop);
        assert_eq!(session.next_move_number, 2);

        let req = request("g2", "w", 1, positions);
        let view = build_player_view(&session, &req).unwrap();
        assert!(view.you_in_check);
        assert!(!view.opponent_in_check);
    }

    #[test]
    fn foul_retry_is_tracked_and_does_not_advance_move_number() {
        let mut session = GameSession::new("heuristic", Color::Sente).unwrap();
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        positions.insert(
            "1".to_string(),
            PositionEntry {
                sfen: "ignored".into(),
                fouls: Some(FoulsField { b: 8, w: 9 }),
                last_move: Some("+9998FU".into()), // 存在しない歩を動かす反則
                last_info: Some(INFO_FOUL),
                last_capture: None,
                was_promotion: None,
            },
        );
        advance(&mut session, &positions, 1).unwrap();

        assert_eq!(session.next_move_number, 1); // 反則では手数は進まない
        assert_eq!(session.model.my_fouls(), 1);
        let foul_tried = collect_foul_tried(&session.log, session.next_move_number);
        // "+9998FU" = 99(9i)から98(9h)への移動。USIは筋+段(段はa〜iの文字)表記
        assert!(foul_tried.contains("9i9h"));
    }

    #[test]
    fn missing_was_promotion_is_recovered_from_pre_move_role() {
        let mut session = GameSession::new("heuristic", Color::Sente).unwrap();
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        positions.insert(
            "1".to_string(),
            PositionEntry {
                sfen: "ignored".into(),
                fouls: Some(FoulsField { b: 9, w: 9 }),
                // 初期配置の角(8h)が2bへ成り、実戦の反則エントリ等で
                // wasPromotion が欠落したケースを模する
                last_move: Some("+8822UM".into()),
                last_info: Some(INFO_NONE),
                last_capture: None,
                was_promotion: None,
            },
        );
        advance(&mut session, &positions, 1).unwrap();

        let my_move = session.log.events().iter().find_map(|e| match e {
            Observation::MyMove { usi, .. } => Some(usi.clone()),
            _ => None,
        });
        assert_eq!(my_move.as_deref(), Some("8h2b+"));
    }

    #[test]
    fn foul_entry_with_explicit_false_was_promotion_still_records_promoted_usi() {
        // 実戦 dispatcher の反則エントリ: lastMove は成駒コード付きの手そのもの
        // （+4741NY = 4七香→4一成）だが wasPromotion は明示的に false で返る。
        // ここで "4g4a" と記録すると foul_tried が "4g4a+" を除外できず
        // 同じ成り手を反則し続ける（VPS ログで確認済みの実バグ）
        let mut session = GameSession::new("heuristic", Color::Sente).unwrap();
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        // 香を 9i→9g→... と動かすのは手数がかかるので、初期配置の角(8h)の
        // 成り込み反則で同じ経路を検証する
        positions.insert(
            "1".to_string(),
            PositionEntry {
                sfen: "ignored".into(),
                fouls: Some(FoulsField { b: 8, w: 9 }),
                last_move: Some("+8822UM".into()),
                last_info: Some(INFO_FOUL),
                last_capture: None,
                was_promotion: Some(false),
            },
        );
        advance(&mut session, &positions, 1).unwrap();

        let foul_usi = session.log.events().iter().find_map(|e| match e {
            Observation::MyFoul { usi, .. } => Some(usi.clone()),
            _ => None,
        });
        assert_eq!(foul_usi.as_deref(), Some("8h2b+"));
        let foul_tried = collect_foul_tried(&session.log, session.next_move_number);
        assert!(foul_tried.contains("8h2b+"));
        assert!(!foul_tried.contains("8h2b"));
        assert_eq!(session.next_move_number, 1, "反則なので手番は進まない");
    }

    #[test]
    fn accepted_unpromoted_move_with_false_was_promotion_stays_unpromoted() {
        // 成れる駒が成らずに動いた受理手（wasPromotion=false・末尾は元の駒種）
        // は従来どおり不成のまま。role_after(角) != promote_role(角)=馬 なので
        // 新しい判定でも成りに化けない
        let mut session = GameSession::new("heuristic", Color::Sente).unwrap();
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        positions.insert(
            "1".to_string(),
            PositionEntry {
                sfen: "ignored".into(),
                fouls: Some(FoulsField { b: 9, w: 9 }),
                last_move: Some("+8822KA".into()),
                last_info: Some(INFO_NONE),
                last_capture: None,
                was_promotion: Some(false),
            },
        );
        advance(&mut session, &positions, 1).unwrap();

        let my_move = session.log.events().iter().find_map(|e| match e {
            Observation::MyMove { usi, .. } => Some(usi.clone()),
            _ => None,
        });
        assert_eq!(my_move.as_deref(), Some("8h2b"));
    }

    #[test]
    fn missing_was_promotion_defaults_to_unpromoted_when_pre_role_unknown() {
        // "+9998FU" は存在しない歩を動かす反則で、from(9i)には実際には香車がいる。
        // role_after(歩)がpromote_role(香車)と一致しないため、成りとは誤認しない
        // （foul_retry_is_tracked_and_does_not_advance_move_number と同じ入力で、
        // 成り判定の観点から明示的に確認する回帰テスト）
        let mut session = GameSession::new("heuristic", Color::Sente).unwrap();
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        positions.insert(
            "1".to_string(),
            PositionEntry {
                sfen: "ignored".into(),
                fouls: Some(FoulsField { b: 8, w: 9 }),
                last_move: Some("+9998FU".into()),
                last_info: Some(INFO_FOUL),
                last_capture: None,
                was_promotion: None,
            },
        );
        advance(&mut session, &positions, 1).unwrap();

        let foul_usi = session.log.events().iter().find_map(|e| match e {
            Observation::MyFoul { usi, .. } => Some(usi.clone()),
            _ => None,
        });
        assert_eq!(foul_usi.as_deref(), Some("9i9h"));
    }

    /// choose_avoiding_deduced_illegal のテスト用スタブ: 呼ばれるたびに
    /// 事前に用意した候補列から、foul_tried に含まれない最初の1手を返す
    /// （実戦略の候補生成と同じ「除外されたら次点を返す」挙動だけを模す）。
    /// 実際に choose() へ渡された foul_tried の内容も記録し、除外された
    /// 手ぶんだけ余計な情報が渡っていないかを検証できるようにする
    struct StubStrategy {
        candidates: Vec<&'static str>,
        seen_foul_tried: Vec<HashSet<String>>,
    }

    impl Strategy for StubStrategy {
        fn choose(
            &mut self,
            _view: &PlayerView,
            _log: &ObservationLog,
            foul_tried: &HashSet<String>,
        ) -> Option<String> {
            self.seen_foul_tried.push(foul_tried.clone());
            self.candidates
                .iter()
                .find(|c| !foul_tried.contains(**c))
                .map(|c| c.to_string())
        }

        fn name(&self) -> &'static str {
            "stub"
        }
    }

    fn stub_view() -> PlayerView {
        PlayerView {
            game_id: "stub".into(),
            your_color: Color::Sente,
            your_pieces: vec![],
            your_hand: HashMap::new(),
            turn: Color::Sente,
            move_number: 1,
            clocks: ClockState {
                sente_ms: 0,
                gote_ms: 0,
                running: None,
                server_time: 0,
            },
            fouls: FoulCounts {
                you: 0,
                opponent: 0,
            },
            you_in_check: false,
            opponent_in_check: false,
            status: GameStatus::Playing,
        }
    }

    #[test]
    fn choose_avoiding_deduced_illegal_returns_first_pick_when_not_excluded() {
        let mut strategy = StubStrategy {
            candidates: vec!["7g7f", "2g2f"],
            seen_foul_tried: vec![],
        };
        let view = stub_view();
        let log = ObservationLog::default();
        let mut foul_tried = HashSet::new();
        let deduced_illegal = HashSet::new();

        let chosen = choose_avoiding_deduced_illegal(
            &mut strategy,
            &view,
            &log,
            &mut foul_tried,
            &deduced_illegal,
        );

        assert_eq!(chosen.as_deref(), Some("7g7f"));
        assert_eq!(
            strategy.seen_foul_tried.len(),
            1,
            "除外がなければ1回で決まる"
        );
        assert!(
            foul_tried.is_empty(),
            "選ばれなかった除外候補まで foul_tried を汚してはいけない"
        );
    }

    #[test]
    fn choose_avoiding_deduced_illegal_retries_locally_without_polluting_foul_tried() {
        // 戦略の一番手("L*5g")が演繹的除外候補と衝突するケース。
        // ローカルで選び直し、最終的に採用したのは次点("2g2f")だけであるべきで、
        // 除外候補のうち実際に選ばれなかったもの（"B*5g"）は foul_tried に
        // 残らない（=王手ソルバーへの偽の反則証拠として混入しない）ことを確認する
        let mut strategy = StubStrategy {
            candidates: vec!["L*5g", "2g2f"],
            seen_foul_tried: vec![],
        };
        let view = stub_view();
        let log = ObservationLog::default();
        let mut foul_tried = HashSet::new();
        let mut deduced_illegal = HashSet::new();
        deduced_illegal.insert("L*5g".to_string());
        deduced_illegal.insert("B*5g".to_string());

        let chosen = choose_avoiding_deduced_illegal(
            &mut strategy,
            &view,
            &log,
            &mut foul_tried,
            &deduced_illegal,
        );

        assert_eq!(chosen.as_deref(), Some("2g2f"));
        assert_eq!(strategy.seen_foul_tried.len(), 2, "1回除外されて選び直す");
        assert!(
            foul_tried.contains("L*5g"),
            "実際に選ばれた除外候補は反則として扱う"
        );
        assert!(
            !foul_tried.contains("B*5g"),
            "選ばれなかった除外候補まで反則扱いしてはいけない"
        );
    }

    #[test]
    fn excludes_drops_on_square_where_opponent_just_captured() {
        let mut log = ObservationLog::default();
        log.record(Observation::OpponentMoved {
            move_number: 25,
            captured_my_piece_at: Some("5g".into()),
        });
        log.record(Observation::Check {
            in_check: Color::Sente,
        });
        // 王手回避の失敗後も相手駒は5gに残っている。
        log.record(Observation::MyFoul {
            move_number: 26,
            usi: "5h7g".into(),
        });

        let mut hand = HashMap::new();
        hand.insert(Role::Lance, 2);
        hand.insert(Role::Bishop, 1);
        let view = PlayerView {
            game_id: "known-occupied-drop".into(),
            your_color: Color::Sente,
            your_pieces: vec![crate::protocol::VisiblePiece {
                square: "5i".into(),
                role: Role::Rook,
            }],
            your_hand: hand,
            turn: Color::Sente,
            move_number: 26,
            clocks: ClockState {
                sente_ms: 0,
                gote_ms: 0,
                running: None,
                server_time: 0,
            },
            fouls: FoulCounts {
                you: 1,
                opponent: 0,
            },
            you_in_check: true,
            opponent_in_check: false,
            status: GameStatus::Playing,
        };
        let mut excluded = HashSet::new();
        exclude_moves_on_known_opponent(&log, &view, &mut excluded);

        assert!(excluded.contains("L*5g"));
        assert!(excluded.contains("B*5g"));
        assert!(excluded.contains("5i5f"));
        assert!(!excluded.contains("5i5g"));
        assert!(!excluded.contains("L*5f"));
    }

    #[test]
    fn missing_fouls_after_a_foul_are_recovered_from_history() {
        let mut session = GameSession::new("heuristic", Color::Sente).unwrap();
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        positions.insert(
            "1".to_string(),
            PositionEntry {
                sfen: "ignored".into(),
                fouls: None,
                last_move: Some("+9998FU".into()),
                last_info: Some(INFO_FOUL),
                last_capture: None,
                was_promotion: None,
            },
        );
        advance(&mut session, &positions, 1).unwrap();
        let req = request("g-missing-foul-after", "b", 1, positions);
        let view = build_player_view(&session, &req).unwrap();
        assert_eq!(view.fouls.you, 1);
    }

    #[test]
    fn rejects_nonstandard_game_parameters() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let mut req = request("g-custom-param", "b", 0, positions);
        req.game.as_mut().unwrap().param = Some("promotion_rank=4".into());
        let err = choose_move(&store, &req).unwrap_err();
        assert!(matches!(err, SessionError::UnsupportedGameParameters));
        assert_eq!(err.status_code(), 400);
    }

    #[test]
    fn accepts_standard_game_parameters() {
        let store = SessionStore::new("heuristic".into());
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        let mut req = request("g-standard-param", "b", 0, positions);
        req.game.as_mut().unwrap().param = Some("initial_board=lnsgkgsnl%2F1r5b1%2Fppppppppp%2F9%2F9%2F9%2FPPPPPPPPP%2F1B5R1%2FLNSGKGSNL&promotion_rank=3&draw_move_count=150&enable_try_rule=false&foul_limits=9.9".into());
        assert!(choose_move(&store, &req).is_ok());
    }

    #[test]
    fn does_not_treat_an_older_capture_square_as_still_occupied() {
        let mut log = ObservationLog::default();
        log.record(Observation::OpponentMoved {
            move_number: 10,
            captured_my_piece_at: Some("5g".into()),
        });
        log.record(Observation::OpponentMoved {
            move_number: 11,
            captured_my_piece_at: None,
        });
        let mut hand = HashMap::new();
        hand.insert(Role::Lance, 1);
        let view = PlayerView {
            game_id: "stale-capture-square".into(),
            your_color: Color::Sente,
            your_pieces: vec![],
            your_hand: hand,
            turn: Color::Sente,
            move_number: 12,
            clocks: ClockState {
                sente_ms: 0,
                gote_ms: 0,
                running: None,
                server_time: 0,
            },
            fouls: FoulCounts {
                you: 0,
                opponent: 0,
            },
            you_in_check: false,
            opponent_in_check: false,
            status: GameStatus::Playing,
        };
        let mut excluded = HashSet::new();
        exclude_moves_on_known_opponent(&log, &view, &mut excluded);

        assert!(!excluded.contains("L*5g"));
    }

    #[test]
    fn opponent_foul_count_is_derived_from_remaining_fouls() {
        let mut session = GameSession::new("heuristic", Color::Sente).unwrap();
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        positions.insert(
            "1".to_string(),
            PositionEntry {
                sfen: "ignored".into(),
                fouls: Some(FoulsField { b: 9, w: 7 }), // 後手が反則2回済み
                last_move: Some("-9998FU".into()),
                last_info: Some(INFO_FOUL),
                last_capture: None,
                was_promotion: None,
            },
        );
        advance(&mut session, &positions, 1).unwrap();
        assert_eq!(session.model.opponent_fouls(), 2);
    }

    /// 実際に合法手を連続再生して長い履歴を合成し、Kifu/scenario.rs には
    /// 頼らずパイプライン全体（履歴組み立て→戦略呼び出し→CSAエンコード）を
    /// 一気通貫で検証する。相手側の手は運営側の書式でマスクする
    fn synth_positions(plies: usize, my_color: Color) -> HashMap<String, PositionEntry> {
        let mut pos = Position::initial();
        let mut positions = HashMap::new();
        positions.insert("0".to_string(), initial_entry());
        for ply in 1..=plies {
            let mover = pos.turn();
            let legal = pos.legal_moves();
            if legal.is_empty() {
                break;
            }
            let mv = legal[ply % legal.len()];
            let pre_role = match mv {
                ShogiMove::Board { from, .. } => pos.piece_at(from).map(|p| p.role),
                ShogiMove::Drop { role, .. } => Some(role),
            };
            let captured = pos.play_unchecked(&mv);
            let gives_check = pos.in_check(pos.turn());
            let last_info = if gives_check { INFO_CHECK } else { INFO_NONE };
            let was_promotion = matches!(mv, ShogiMove::Board { promote: true, .. });

            let (last_move, last_capture) = if mover == my_color {
                let role_after = if was_promotion {
                    promote_role(pre_role.unwrap()).unwrap_or(pre_role.unwrap())
                } else {
                    pre_role.unwrap()
                };
                let sign = if mover == Color::Sente { '+' } else { '-' };
                let body = match mv {
                    ShogiMove::Board { from, to, .. } => format!(
                        "{}{}{}",
                        to_csa_square(from),
                        to_csa_square(to),
                        role_to_csa2(role_after)
                    ),
                    ShogiMove::Drop { role, to } => {
                        format!("00{}{}", to_csa_square(to), role_to_csa2(role))
                    }
                };
                (format!("{sign}{body}"), captured.map(|r| role_letter(r)))
            } else {
                let sign = if mover == Color::Sente { '+' } else { '-' };
                let masked = match (captured, mv) {
                    (Some(_), ShogiMove::Board { to, .. }) => {
                        format!("00{}ZZ", to_csa_square(to))
                    }
                    _ => "0000ZZ".to_string(),
                };
                (format!("{sign}{masked}"), captured.map(|r| role_letter(r)))
            };

            positions.insert(
                ply.to_string(),
                PositionEntry {
                    sfen: "ignored".into(),
                    fouls: Some(FoulsField { b: 9, w: 9 }),
                    last_move: Some(last_move),
                    last_info: Some(last_info),
                    last_capture,
                    was_promotion: Some(was_promotion),
                },
            );
        }
        positions
    }

    fn role_letter(role: Role) -> String {
        // lastCapture は1文字USI駒コード（常に不成の基本形）
        match crate::shogi::unpromote_role(role) {
            Role::Pawn => "P",
            Role::Lance => "L",
            Role::Knight => "N",
            Role::Silver => "S",
            Role::Gold => "G",
            Role::Bishop => "B",
            Role::Rook => "R",
            Role::King => "K",
            _ => unreachable!("unpromote_role は基本形を返す"),
        }
        .to_string()
    }

    #[test]
    fn long_synthetic_history_replays_cold_start_with_heuristic() {
        let store = SessionStore::new("heuristic".into());
        let positions = synth_positions(60, Color::Sente);
        let last_ply = positions
            .keys()
            .filter_map(|k| k.parse::<u32>().ok())
            .max()
            .unwrap();
        let req = request("g-long", "b", last_ply, positions);
        let mv = choose_move(&store, &req).unwrap().into_move();
        assert_eq!(mv.len(), 7);
    }

    /// webhook のセッションが作る観測ログは、エンコーダ v6 から見て「履歴が欠けていない」ログになる
    /// （欠けていると締めた相手玉の候補が上界へ戻る = 学習の自己対局と違う入力になる）。受理手の手数は審判・
    /// サーバーと同じ適用後の値（初手が 2）。〜2026-11-24 は適用前の値（初手が 1）だった
    #[test]
    fn session_log_is_contiguous_for_the_encoder() {
        for (color, name) in [(Color::Sente, "b"), (Color::Gote, "w")] {
            let positions = synth_positions(41, color);
            let mut session = GameSession::new("heuristic", color).unwrap();
            // 自分の手番になる ply まで進める（先手は偶数 ply の後、後手は奇数 ply の後）
            let ply = if color == Color::Sente { 40 } else { 41 };
            advance(&mut session, &positions, ply).unwrap();
            let req = request("g-contig", name, ply, positions);
            let view = build_player_view(&session, &req).unwrap();
            assert_eq!(view.move_number, ply + 1);
            assert!(
                crate::rl::encode::moves_contiguous(&session.log, view.move_number),
                "{color:?}: webhook のログが欠けていると判定された"
            );
        }
    }

    /// webhook のセッションが作る観測ログは、同じ対局を審判で進めたときのログと一致する（手数の規約も同じ =
    /// 受理手は適用後の手数）。違うと、方策ネットの鮮度のプレーンが学習（審判のログ）より1手ぶんずれる
    #[test]
    fn session_log_matches_referee_log() {
        use crate::referee::{Referee, StepResult};
        use crate::rl::encode::{NUM_PLANES_V6, encode_planes};
        let plies = 41;
        // synth_positions と同じ手順（各 ply で legal[ply % len]）を審判で進める
        let mut referee = Referee::new();
        for ply in 1..=plies {
            let legal = referee.position().legal_moves();
            if legal.is_empty() {
                break;
            }
            let usi = legal[ply % legal.len()].to_usi();
            assert_eq!(referee.step(&usi, 0), StepResult::Accepted, "ply {ply}");
        }
        for (color, name) in [(Color::Sente, "b"), (Color::Gote, "w")] {
            let positions = synth_positions(plies, color);
            let mut session = GameSession::new("heuristic", color).unwrap();
            advance(&mut session, &positions, plies as u32).unwrap();
            assert_eq!(
                serde_json::to_string(session.log.events()).unwrap(),
                serde_json::to_string(referee.log(color).events()).unwrap(),
                "{color:?}: 観測ログが審判と違う"
            );
            // 手番側（後手）はネットの入力まで審判と一致する
            if color == referee.to_move() {
                let req = request("g-referee", name, plies as u32, positions);
                let view = build_player_view(&session, &req).unwrap();
                let rv = referee.view(color, [0, 0], 0);
                let none = HashSet::new();
                assert_eq!(
                    encode_planes(NUM_PLANES_V6, &view, &session.log, &none),
                    encode_planes(NUM_PLANES_V6, &rv, referee.log(color), &none),
                    "{color:?}: ネットの入力が審判と違う"
                );
            }
        }
    }

    /// 〜2026-11-24 の永続化ファイル（受理手を適用前の手数で書いた）から復元しても、ログは今の規約（適用後）に
    /// そろう。対局の途中で更新をまたいで、1つのファイルに両方の規約が混ざっていても同じ
    #[test]
    fn replay_normalizes_legacy_move_numbers() {
        let color = Color::Sente;
        let positions = synth_positions(30, color);
        let mut session = GameSession::new("heuristic", color).unwrap();
        advance(&mut session, &positions, 30).unwrap();
        let events = session.log.events().to_vec();
        let legacy = |e: &Observation| -> Observation {
            match e.clone() {
                Observation::MyMove { move_number, usi, captured } => {
                    Observation::MyMove { move_number: move_number - 1, usi, captured }
                }
                Observation::OpponentMoved { move_number, captured_my_piece_at } => {
                    Observation::OpponentMoved { move_number: move_number - 1, captured_my_piece_at }
                }
                other => other,
            }
        };
        let half = events.len() / 2;
        for (name, file) in [
            ("全部が古い規約", events.iter().map(legacy).collect::<Vec<_>>()),
            (
                "途中から今の規約",
                events[..half].iter().map(legacy).chain(events[half..].iter().cloned()).collect(),
            ),
            ("全部が今の規約", events.clone()),
        ] {
            let mut restored = GameSession::new("heuristic", color).unwrap();
            for e in file {
                restored.replay_event(e);
            }
            assert_eq!(
                serde_json::to_string(restored.log.events()).unwrap(),
                serde_json::to_string(&events).unwrap(),
                "{name}"
            );
            assert_eq!(restored.next_move_number, session.next_move_number, "{name}");
        }
    }

    /// estimator_v10 での実測（手動実行用）。particle filter を含むため遅く、
    /// 通常の `cargo test` では走らせない: `cargo test -- --ignored` で確認する
    #[test]
    #[ignore]
    fn long_synthetic_history_replays_cold_start_with_estimator_v10_within_deadline() {
        let store = SessionStore::new("estimator_v10".into());
        let positions = synth_positions(80, Color::Sente);
        let last_ply = positions
            .keys()
            .filter_map(|k| k.parse::<u32>().ok())
            .max()
            .unwrap();
        let req = request("g-long-v10", "b", last_ply, positions);
        let start = std::time::Instant::now();
        let mv = choose_move(&store, &req).unwrap().into_move();
        let elapsed = start.elapsed();
        println!("estimator_v10 cold-start replay ({last_ply} plies) took {elapsed:?} -> {mv}");
        assert_eq!(mv.len(), 7);
        assert!(
            elapsed < Duration::from_secs(10),
            "cold start exceeded webhook budget"
        );
    }

    /// rl_search（方策ネット＋粒子の探索）での実測（手動実行用）。推定器の逐次 prewarm と
    /// 探索が両方乗る最悪ケース: `cargo test --release -- --ignored rl_search_within_deadline --nocapture`
    #[test]
    #[ignore]
    fn long_synthetic_history_replays_cold_start_with_rl_search_within_deadline() {
        let name = format!(
            "rl_search:{}/models/rl_v25.bin,eta=30",
            env!("CARGO_MANIFEST_DIR")
        );
        let store = SessionStore::new(name);
        let positions = synth_positions(80, Color::Sente);
        let last_ply = positions
            .keys()
            .filter_map(|k| k.parse::<u32>().ok())
            .max()
            .unwrap();
        let req = request("g-long-rl-search", "b", last_ply, positions);
        let start = std::time::Instant::now();
        let mv = choose_move(&store, &req).unwrap().into_move();
        let elapsed = start.elapsed();
        println!("rl_search cold-start replay ({last_ply} plies) took {elapsed:?} -> {mv}");
        assert_eq!(mv.len(), 7);
        assert!(
            elapsed < Duration::from_secs(10),
            "cold start exceeded webhook budget"
        );
    }
}
