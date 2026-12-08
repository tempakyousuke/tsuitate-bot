//! 「ついたて将棋ビューワー」（tsuboshun氏運営の第三者サイト）向け webhook bot。
//!
//! 本体（main.rs、Socket.IO常駐）とは完全に独立したプロセス。サイトの
//! dispatcher が `your_turn` を毎手POSTしてくる同期HTTPサーバーとして動く。
//!
//! 環境変数:
//! - TSUITATE_WEBHOOK_SECRET（必須）: サイト登録時に発行されるWebhook Secret
//! - TSUITATE_WEBHOOK_BIND（既定 127.0.0.1:8787）: bind先（Caddy等でリバースプロキシする前提）
//! - TSUITATE_WEBHOOK_PATH（既定 /webhook）: 受け付けるパス。サイト登録時のエンドポイントURLと一致させる
//! - TSUITATE_WEBHOOK_STRATEGY（既定 estimator_v10）: 戦略名
//! - WEBHOOK_TIMESTAMP_TOLERANCE_SECONDS（既定 300）: HMAC timestampの許容秒数
//! - TSUITATE_THINK_BUDGET_MS: strategy.rs 側の思考予算（既定2000ms）。
//!   登録する「レスポンス時間」より十分小さい値に絞ること
//! - TSUITATE_COLD_START_PREWARM_MS（既定2500）: 再起動後の履歴prewarm上限ms。
//! - TSUITATE_WEBHOOK_SESSION_DIR（既定 未設定＝無効）: 設定すると、対局ごとの
//!   観測イベント列を `<dir>/<gameId>.jsonl` へ追記し、プロセス再起動後も
//!   そこからセッションを復元する。差分プロトコル（2026-08 改訂）では
//!   リクエストから全履歴を再構成できないため、本番運用では設定を強く推奨
//! - TSUITATE_OPEN_BOOK / TSUITATE_OPEN_P / TSUITATE_OPEN_LEN: 序盤の強制（既定オフ。
//!   `rl::forced::bot_book_from_env`。ラインは gameId から決まる）
//! - TSUITATE_WEBHOOK_LOG_DIR（既定 未設定＝無効）: 設定すると、検証済みリクエストの
//!   生payload・応答・所要時間を `<dir>/<gameId>.jsonl` に1行1リクエストで追記する
//!   （本体の TSUITATE_RECORD_DIR と同じ「対局ごとに1ファイル」の思想。
//!   実戦での「弱く感じる」挙動を後から再現・分析するための診断用）。
//!   終局通知（`type: game_end`）も同じファイルの末尾に `{"ts", "game_end": ...}` で
//!   残る。`game_end.param` に相手の手も含む真の棋譜・対局者名・終局理由が入る
//!
//! 差分リクエストを手元の履歴に足せないとき（再起動でセッションを失い、永続化からも戻せない等）は、
//! 指し手の代わりに HTTP 200 の `{"requestFullHistory": true}` を返し、全履歴を送り直させる

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::process::exit;
use std::sync::Arc;

use tiny_http::{Header, Method, Response, Server};

use tsuitate_bot::strategy;
use tsuitate_bot::webhook_hmac;
use tsuitate_bot::webhook_protocol::{
    BotTurnRequest, GameEndNotice, is_game_end, request_full_history_body,
};
use tsuitate_bot::webhook_session::{SessionStore, TurnReply, choose_move};

const MAX_BODY_BYTES: u64 = 128 * 1024;

fn main() {
    let secret = match std::env::var("TSUITATE_WEBHOOK_SECRET") {
        Ok(v) if !v.is_empty() => v,
        _ => {
            eprintln!("環境変数 TSUITATE_WEBHOOK_SECRET にWebhook Secretを設定してください");
            exit(1);
        }
    };
    let bind = std::env::var("TSUITATE_WEBHOOK_BIND").unwrap_or_else(|_| "127.0.0.1:8787".into());
    let path = std::env::var("TSUITATE_WEBHOOK_PATH").unwrap_or_else(|_| "/webhook".into());
    let strategy_name =
        std::env::var("TSUITATE_WEBHOOK_STRATEGY").unwrap_or_else(|_| "estimator_v10".into());
    if strategy::make(&strategy_name).is_none() {
        eprintln!("未知の戦略名です: {strategy_name}");
        exit(1);
    }
    // 方策ネットの凍結版の重みは最初の着手で読むので、読めるかはここで確かめる（対局の途中で止まらないように）
    if let Err(e) = tsuitate_bot::frozen::check_weights(&strategy_name) {
        eprintln!("{e}");
        exit(1);
    }
    let tolerance_secs: i64 = std::env::var("WEBHOOK_TIMESTAMP_TOLERANCE_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let session_dir = match std::env::var("TSUITATE_WEBHOOK_SESSION_DIR") {
        Ok(v) if !v.is_empty() => match fs::create_dir_all(&v) {
            Ok(()) => Some(std::path::PathBuf::from(v)),
            Err(e) => {
                eprintln!("TSUITATE_WEBHOOK_SESSION_DIR ({v}) の作成に失敗しました: {e}");
                exit(1);
            }
        },
        _ => None,
    };
    let log_dir = match std::env::var("TSUITATE_WEBHOOK_LOG_DIR") {
        Ok(v) if !v.is_empty() => match fs::create_dir_all(&v) {
            Ok(()) => Some(v),
            Err(e) => {
                eprintln!("TSUITATE_WEBHOOK_LOG_DIR ({v}) の作成に失敗しました: {e}");
                exit(1);
            }
        },
        _ => None,
    };

    let server = match Server::http(&bind) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("HTTPサーバーの起動に失敗しました ({bind}): {e}");
            exit(1);
        }
    };
    println!("webhook_bot listening on http://{bind}{path} (strategy={strategy_name})");

    let opening_book = match tsuitate_bot::rl::forced::bot_book_from_env() {
        Ok(book) => book,
        Err(e) => {
            eprintln!("{e}");
            exit(1);
        }
    };
    if let Some(book) = &opening_book {
        println!("序盤の強制: 有効（ライン {} 本）", book.line_lengths().len());
    }

    let store = Arc::new(
        SessionStore::new(strategy_name)
            .with_session_dir(session_dir)
            .with_opening_book(opening_book),
    );
    let secret = Arc::new(secret);
    let path = Arc::new(path);
    let log_dir = Arc::new(log_dir);

    for request in server.incoming_requests() {
        let store = store.clone();
        let secret = secret.clone();
        let path = path.clone();
        let log_dir = log_dir.clone();
        std::thread::spawn(move || {
            handle(
                request,
                &store,
                &secret,
                &path,
                tolerance_secs,
                log_dir.as_deref(),
            )
        });
    }
}

fn handle(
    request: tiny_http::Request,
    store: &SessionStore,
    secret: &str,
    expected_path: &str,
    tolerance_secs: i64,
    log_dir: Option<&str>,
) {
    let mut request = request;
    if *request.method() != Method::Post {
        respond(
            request,
            405,
            &serde_json::json!({ "error": "method_not_allowed" }),
        );
        return;
    }
    if request.url() != expected_path {
        respond(request, 404, &serde_json::json!({ "error": "not_found" }));
        return;
    }

    let mut body = Vec::new();
    if let Err(e) = request
        .as_reader()
        .take(MAX_BODY_BYTES + 1)
        .read_to_end(&mut body)
    {
        eprintln!("リクエストボディの読み取りに失敗: {e}");
        respond(
            request,
            400,
            &serde_json::json!({ "error": "invalid_body" }),
        );
        return;
    }
    if body.len() as u64 > MAX_BODY_BYTES {
        respond(
            request,
            413,
            &serde_json::json!({ "error": "request_too_large" }),
        );
        return;
    }

    let timestamp = header_value(request.headers(), "X-Tsuitate-Timestamp");
    let signature = header_value(request.headers(), "X-Tsuitate-Signature");
    let verified = match (timestamp, signature) {
        (Some(ts), Some(sig)) => webhook_hmac::verify(
            secret.as_bytes(),
            &ts,
            &sig,
            &body,
            tolerance_secs,
            webhook_hmac::unix_now(),
        ),
        _ => false,
    };
    if !verified {
        respond(
            request,
            401,
            &serde_json::json!({ "error": "unauthorized" }),
        );
        return;
    }

    // 終局通知は手番の通知と形が違う（positions も requestId も無い）ので先に振り分ける
    if let Ok(raw) = serde_json::from_slice::<serde_json::Value>(&body)
        && is_game_end(&raw)
    {
        handle_game_end(request, raw, store, log_dir);
        return;
    }

    let payload: BotTurnRequest = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("payload解析に失敗: {e}");
            respond(
                request,
                400,
                &serde_json::json!({ "error": "invalid_json" }),
            );
            return;
        }
    };

    let start = std::time::Instant::now();
    let result = choose_move(store, &payload);
    let elapsed_ms = start.elapsed().as_millis() as u64;

    let response_json = match &result {
        Ok(TurnReply::Move(mv)) => {
            println!("[{}] ply={} -> {}", payload.game_id, payload.ply, mv);
            serde_json::json!({ "move": mv })
        }
        Ok(TurnReply::RequestFullHistory) => {
            println!(
                "[{}] ply={} -> requestFullHistory",
                payload.game_id, payload.ply
            );
            request_full_history_body()
        }
        Err(e) => {
            eprintln!("[{}] ply={} エラー: {e}", payload.game_id, payload.ply);
            serde_json::json!({ "error": e.to_string() })
        }
    };
    if let Some(dir) = log_dir {
        log_raw_request(dir, &payload, &body, &response_json, elapsed_ms);
    }

    let status = match &result {
        Ok(_) => 200,
        Err(e) => e.status_code(),
    };
    respond(request, status, &response_json);
}

/// 終局通知（`type: game_end`）を受ける。真の棋譜（`param`）を手番ログと同じ
/// `<dir>/<gameId>.jsonl` の末尾に `{"ts", "game_end": <生payload>}` の1行で残し、
/// 仕様どおり本文なしの 204 を返す（再送されないので、ログ失敗でも 204 を返す）
fn handle_game_end(
    request: tiny_http::Request,
    raw: serde_json::Value,
    store: &SessionStore,
    log_dir: Option<&str>,
) {
    match serde_json::from_value::<GameEndNotice>(raw.clone()) {
        Ok(end) => {
            println!(
                "[{}] game_end result={} winner={}",
                end.game_id,
                end.result.as_deref().unwrap_or("?"),
                end.winner.as_deref().unwrap_or("-"),
            );
            if let Some(dir) = log_dir {
                let line = serde_json::json!({
                    "ts": webhook_hmac::unix_now(),
                    "game_end": raw,
                });
                append_line(&format!("{dir}/{}.jsonl", end.game_id), &line);
            }
            // 対局は終わったので、メモリのセッションと永続化ファイルを捨てる
            store.finish_game(&end.game_id);
        }
        Err(e) => eprintln!("game_end の解析に失敗: {e}"),
    }
    let response = Response::empty(204);
    if let Err(e) = request.respond(response) {
        eprintln!("レスポンス送信に失敗: {e}");
    }
}

/// 検証済みリクエストの生payload・応答・所要時間を `<dir>/<gameId>.jsonl` に1行追記する
fn log_raw_request(
    dir: &str,
    payload: &BotTurnRequest,
    raw_body: &[u8],
    response: &serde_json::Value,
    elapsed_ms: u64,
) {
    let raw: serde_json::Value =
        serde_json::from_slice(raw_body).unwrap_or(serde_json::Value::Null);
    let line = serde_json::json!({
        "ts": webhook_hmac::unix_now(),
        "ply": payload.ply,
        "elapsed_ms": elapsed_ms,
        "request": raw,
        "response": response,
    });
    append_line(&format!("{dir}/{}.jsonl", payload.game_id), &line);
}

fn append_line(path: &str, line: &serde_json::Value) {
    let file = OpenOptions::new().create(true).append(true).open(path);
    match file {
        Ok(mut f) => {
            if let Err(e) = writeln!(f, "{line}") {
                eprintln!("ログ書き込みに失敗しました ({path}): {e}");
            }
        }
        Err(e) => eprintln!("ログファイルを開けませんでした ({path}): {e}"),
    }
}

fn header_value(headers: &[Header], name: &'static str) -> Option<String> {
    headers
        .iter()
        .find(|h| h.field.equiv(name))
        .map(|h| h.value.as_str().to_string())
}

fn respond(request: tiny_http::Request, status: u16, body: &serde_json::Value) {
    let json = serde_json::to_vec(body).unwrap_or_default();
    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..])
        .expect("static content-type header is valid");
    let response = Response::from_data(json)
        .with_status_code(status)
        .with_header(header);
    if let Err(e) = request.respond(response) {
        eprintln!("レスポンス送信に失敗: {e}");
    }
}
