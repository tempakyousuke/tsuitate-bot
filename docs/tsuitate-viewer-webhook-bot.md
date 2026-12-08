# ついたて将棋ビューワー向け webhook bot（`webhook_bot`）

tsuboshun氏運営の第三者サイト「ついたて将棋ビューワー」向けの HTTP アダプタ。
既定の戦略は凍結版 `estimator_v10`（現行 `estimator` にしたいときは
`TSUITATE_WEBHOOK_STRATEGY=estimator`）。tsuitate リポジトリ本体（本番bot、
`main.rs`/`client.rs` のSocket.IO常駐接続）とは完全に独立したプロセス・プロトコル。

対応は**標準「ついたて」(9x9) のみ**。盤サイズ9x9はboard.rs/shogi.rs/estimator.rs/
strategy.rs/NN特徴量にモジュール横断でハードコードされており、「ついたて5五」や
カスタム盤には対応していない（`webhook_session::choose_move` が
`game.type != "ついたて"` または `requiredPlayers != {b:1,w:1}`（リレー形式）を
検出したら 400 を返すだけで、盤面計算は一切行わない）。

## プロトコル概要

サイトのdispatcherが `your_turn` を毎手POSTしてくるHTTP webhook。botプロセス内では
`gameId` ごとのセッションをTTL付きで保持し、前回までの履歴を再利用する。
真実は運営者提供のサンプル
（<https://github.com/tsuboshun/tsuitate-sample-bot>）のREADME。

- **差分プロトコル（2026-08 改訂、従量課金対策）**: 初回リクエストだけが
  手数0から現在までの全 `positions` と `game` を含み、2回目以降は
  `basePly`（botが保持済みと想定される最終手数）と `basePly+1..=ply` の差分
  `positions` だけが届く（`game` は来ない。README の型定義ではトップレベルの
  `type`/`deadlineMs` も2回目以降の型から消えているため、こちらの実装では
  どちらも任意フィールドとして扱う）。かつては毎回全履歴が届いており
  「キャッシュを失ったら受信履歴で0手目から作り直す」復旧ができたが、
  差分化で不可能になった（下記 `TSUITATE_WEBHOOK_SESSION_DIR` と「既知の制約」）。
  2026-12 の仕様追加で、履歴が足りないときは指し手の代わりに HTTP 200 の
  `{"requestFullHistory": true}` を返せば、dispatcher が同じ requestId・ply で
  局面0からの全履歴（`basePly` なし、`game`・`botParams` つき）を送り直すようになった（下記）
- **ついたてランダム**（2026-12 対応。サーバーが序盤を自動で指す）: 初回リクエストは自動の序盤が
  終わったあとの手数（ply>0）から始まり、`positions` には**自分の手として自動で指された手も入る**
  （自分の手は `lastMove` で開示、相手の手はいつもどおり `+0000ZZ` / `-0000ZZ`）。`game.type` は
  「ついたて」のままで、ランダムかどうかを示す欄は無い。観測ログはふつうの対局と同じく
  `advance` が履歴を1手ずつ読んで作る（＝内部の盤面を履歴どおりに強制的に進める）ので、
  盤面の再構成に特別な処理は要らない。気をつけるのは**序盤の定跡**で、`TSUITATE_OPEN_BOOK` の包みも
  凍結版が内蔵する定跡（`rl_scratch*` の多く。Ninja の `rl_scratch7w_v4` もそう）も
  「自分が何手指したか」だけでラインの続きを決めていたため、自動で指された手がラインと違っても
  ラインの続きを指してしまっていた。対応は2つ:
  - `rl::forced::ForcedOpening` は履歴の自分の手がラインの頭と一致するときだけ強制する
    （包みが自分で指した手はラインどおりなので、arena・学習・Socket.IO 版の挙動は変わらない）
  - 凍結版の内蔵の定跡は凍結ファイルを編集できないので、**最初に手を選ぶ前の履歴に自分の手がもうある**
    セッションは `strategy::make_without_builtin_opening`（内蔵の定跡を外した中の方策ネット。定跡を抜けた
    後の手は元の版と同じ）で戦略を作り直す。キャッシュ喪失からの作り直し・永続化からの復元も
    この条件に当たる（以前は内蔵の定跡が新しい乱数で別のラインを引き、途中の局面に続きを指していた）
- 盤面は SFEN、指し手は CSA 形式（7文字固定: 符号1 + 移動元2桁 + 移動先2桁 + 駒種2文字）。
  マスは USI と違い筋・段とも数字（例 `"76"`）
- 相手の手は常にマスクされる: 捕獲時のみ `+00<to>ZZ` で移動先が開示され、
  それ以外は `+0000ZZ`。自分の手は常に全開示
- `lastCapture` は実戦dispatcherでは **2文字のCSA駒コード**（FU/KY/KE/GI/KI/KA/HI）。
  エンジン直結のサンプルでは1文字のUSI駒コード（P/L/N/S/G/B/R/K）が使われることも
  あるため、実装は両形式を受理する。
- `positions` はply（反則試行含む）をキーにした履歴（初回=全量、以降=差分）。
  SFENは使わず、各plyの `lastMove`/`lastInfo`/`lastCapture`/`wasPromotion` だけから
  `Observation` イベント列を組み立てる（詳細は `webhook_session.rs` 冒頭コメント）。
  差分に0手目が含まれない場合、開始時の反則残数は標準の初期値（9,9）として扱う
- 直前の相手正規手が自駒を取った場合、その捕獲升には相手の着手駒が確実にいる。
  駒打ちは捕獲できないため、その升への全ての駒打ちを候補から除外する。
  さらに、その升を飛び越える飛車・角・香などの長距離移動も除外する。
  王手回避の反則後も盤面は変わらないので、同じ手番中はこの除外を維持する
- **反則エントリの `wasPromotion` は信用しない**（2026-08-19、VPS ログ 1,302 反則行で
  確認）: 成り手の反則は `lastMove` が成駒コード付きの手そのもの（`+4741NY`）で
  届くのに `wasPromotion` は明示的に `false`（着手が適用されなかったので「成りは
  起きていない」扱いらしい。成駒コード付きの反則 202 件すべて）。`wasPromotion`
  だけを見ると `4g4a+` の反則を `4g4a` と記録してしまい、`foul_tried` の完全一致から
  漏れて**同じ成り手を反則し続ける**（実測: 同一成り手の連続反則 65 回、
  `+4741NY`×4・`-2629NY`×8 等。Socket.IO 版の `client.rs` は自分の送った USI を
  そのまま覚えるので起きない webhook 固有のバグ）。`advance` は「着手前に from に
  いた自駒の成り先 == 末尾の駒種2文字」なら `wasPromotion` に依らず成りとみなす
- **終局通知 `type: game_end`**（2026-11-18 対応）: 終局後に1回だけ（再送なし）
  `{type, botId, gameId, param, result, winner}` が届く。`param` は Bot 一覧の
  棋譜ダウンロードと同じ形式で、**相手の手も伏せられていない真の棋譜**
  （`moves=` / `move_durations=` / `black_player=` / `white_player=` 等）。
  `result` は Checkmate / LossByFoul / Draw / Resign / TimeUp / WinByTry、`winner` は
  b / w / null。本文なしの 204 を返す。`TSUITATE_WEBHOOK_LOG_DIR` があれば手番ログと
  同じ `<gameId>.jsonl` の末尾に `{"ts", "game_end": <生payload>}` の1行で残る
  （対戦相手名・勝敗・真の手順はここからしか取れない）
- `fouls` はプロトコル上任意。欠落時は標準ついたての初期残数（黒9・白9）として扱う
- `fouls` が履歴途中で欠落しても、観測した反則イベントから累計を補完する
- 同じ `requestId` を再送した場合は、セッションを進めず前回と同じCSA応答を返す
  （セッションごとに直近128件を保持）
- キャッシュから外れた古い `ply` のリクエストは、履歴を巻き戻さず409で拒否する
- `basePly` が保持済み（ディスク復元込み）のplyより先を指す差分（前回リクエストの
  取りこぼし・復元不能なキャッシュ喪失）や、手元の履歴に足せない差分（ply の欠け等）には、
  セッションを壊さず HTTP 200 の `{"requestFullHistory": true}` を返す（2026-12〜。それまでは
  409 `history_gap`）。全履歴は同じ requestId で届き、保持済みの続きから読むか、読めなければ
  0手目から作り直す。**全履歴のリクエスト（`basePly` なし）には決して返さない**（全履歴を受け取った
  直後の再要求は投了扱い）。受理されるのは1対局・1Botにつき3回まで・同一 dispatch 内で1回まで
  （超えると投了扱い）。保持済みが `basePly` より先行しているぶんには
  差分が重複するだけなので、処理済みplyを読み飛ばして正常に続行する
- セッションは `gameId` と色の組で持つ（2026-12〜）。同じBot（や Webhook Secret を共有する派生Bot）が
  1局の両方の席に座っても互いのセッションを潰さない。`botId`・`botParams` は読むが使っていない
  （1プロセス＝1戦略＝1エンドポイントなので、Botを見分ける必要がない）
- 終局通知を受けたら、その対局のセッションと永続化ファイルを捨てる（取りこぼした分は従来どおり TTL で消える）
- HMAC は `timestamp + "." + rawBody` を Secret で署名した値を定数時間で比較し、失敗は 401。
  timestamp が現在時刻から許容秒数（既定 300）**以上**ずれていれば拒否する
- 実戦payload（`TSUITATE_WEBHOOK_LOG_DIR`で取得、2026-07-23確認。**差分化前の
  旧仕様時点の観測**）で判明した点:
  - （旧仕様）`positions` は長い対局（実測82ply）でも常に0手目から現在plyまで
    欠番なく全量で届いていた（2026-08 の差分化でこの前提は廃止）
  - `deadlineMs` は相対時間ではなく**絶対epoch msタイムスタンプ**（リクエスト受信の
    約9〜11秒後を指す値を観測）。現状コードはこの値を参照していない
    （`webhook_protocol.rs` の `deadline_ms` は `#[allow(dead_code)]`）
  - `game` オブジェクトに `param`（URLクエリ文字列: `foul_limits=9.9&time_limits=180.180&
    byoyomi=60&promotion_rank=3&draw_move_count=150&enable_try_rule=false` 等）が
    含まれる。反則上限9（＝10回で反則負け）は実測と一致。時計は300秒+3秒のFischerではなく
    **180秒＋60秒秒読み**方式（`clocks`は戦略側で未使用のため動作への影響はない）
  - `sfen` は視点ごとにマスクされる（自分から見えない側の升は空で埋まる）。
    元々SFENには依存しない設計だったため実害はないが、実データで裏付けが取れた

## モジュール

- `webhook_protocol.rs` — `BotTurnRequest`/`PositionEntry` 等のserde型
- `webhook_hmac.rs` — HMAC-SHA256署名検証（`timestamp + "." + rawBody`）
- `webhook_csa.rs` — CSA⇔内部表現の変換。`parse_csa_move` が7文字固定のCSAを
  パースし、`usi_move_to_csa` が自分の選んだUSI手を送信用CSAへ変換する
  （盤上移動の駒種は「移動前の自駒配置」から解決する）
- `webhook_parity_tests.rs`（テストだけ）— **webhook 版と Socket.IO 版の一致の検査**（2026-12-08）。
  審判で1局を進め（相手の席は反則・駒取りを混ぜた乱数）、bot の席の手番ごとに審判の真実から dispatcher と
  同じ形のリクエスト（伏せ字・差分・反則の成り手は `wasPromotion: false`）を作って `choose_move` に通し、
  同じ戦略に審判の視界とログを `client.rs` と同じ形で渡したものと、視界・観測ログ・反則済みの手・
  方策ネットの入力（v8）・行動マスク・選んだ手を突き合わせる。ついたてランダム（途中の手数から始まる初回
  リクエスト）の版もある。選び直し（`choose_avoiding_deduced_illegal`）が働いた手番だけは手が違ってよい。
  CI ではフィクスチャの小さいネットで回し、本番の重みは
  `cargo test --release --lib webhook_parity -- --ignored --nocapture`（rl_distill8_v1、約2分）
- `webhook_session.rs` — ply履歴から `ObservationLog`/`GameModel`/`PlayerView`
  を組み立て、gameIdごとに `Box<dyn Strategy>` をメモリ上にキャッシュする。
  標準の `game.param`（初期盤面・昇格段・反則上限・千日手手数・try rule）以外は
  初回リクエストで400拒否し（`game` は初回にしか来ない）、
  履歴から再構成した自駒局面に矛盾があれば着手せず400を返す。
  キャッシュ済みなら新しいplyぶんだけ増分で読み進める。キャッシュを失った
  （プロセス再起動直後・老朽化したセッションの掃除後）場合、
  `TSUITATE_WEBHOOK_SESSION_DIR` が設定されていればディスクの観測イベント列から
  復元し、無ければ全履歴の再送を求める（`requestFullHistory`）
  （リクエストに0手目からの全履歴が含まれる場合のみ従来どおり作り直す）。
  老朽化したセッションはリクエストのたびに掃除する（TTL 2時間、永続化ファイルも同じ）
- `src/bin/webhook_bot.rs` — エントリポイント。`tiny_http` の同期HTTPサーバーで
  リクエストごとにスレッドを立てる（本体は非同期ランタイム未使用のため、
  tokio/axum一式ではなくこちらに合わせた）

## 環境変数

| 変数 | 既定値 | 説明 |
| --- | --- | --- |
| `TSUITATE_WEBHOOK_SECRET` | （必須） | サイト登録時に発行されるWebhook Secret |
| `TSUITATE_WEBHOOK_BIND` | `127.0.0.1:8787` | bind先。Caddy等でリバースプロキシする前提 |
| `TSUITATE_WEBHOOK_PATH` | `/webhook` | 受け付けるパス。サイト登録時のエンドポイントURLと一致させる |
| `TSUITATE_WEBHOOK_STRATEGY` | `estimator_v10` | 戦略名（`strategy::make` が認識する名前） |
| `WEBHOOK_TIMESTAMP_TOLERANCE_SECONDS` | `300` | HMAC timestampの許容秒数 |
| `TSUITATE_THINK_BUDGET_MS` | `2000`（strategy.rs既定） | 応答時間の上限より十分小さい値に絞ること（2026-10-06 時点で登録画面に上限の項目は無い） |
| `TSUITATE_COLD_START_PREWARM_MS` | `2500` | 再起動後の履歴prewarmに使う上限。残りの履歴は通常updateで処理する |
| `TSUITATE_WEBHOOK_SESSION_DIR` | 未設定（無効） | 対局ごとの観測イベント列を `<dir>/<gameId>.<b\|w>.jsonl` へ追記し（〜2026-12-08 は `<gameId>.jsonl`。復元はこちらも読む）、プロセス再起動・セッションTTL掃除の後もそこから復元する。未設定でも再起動後は全履歴の再送（`requestFullHistory`）で続けられるが、その再送は1対局3回までなので、本番運用では設定を推奨 |
| `TSUITATE_WEBHOOK_LOG_DIR` | 未設定（無効） | 設定すると検証済みリクエストの生payload・応答・所要時間を `<dir>/<gameId>.jsonl` に1行1リクエストで追記する（本体の `TSUITATE_RECORD_DIR` と同じ思想。実戦での「弱く感じる」挙動を後から再現・分析するための診断用） |

## デプロイ手順（既存VPS、`tsuitate/scripts/server/setup/07-bot.sh` と同じ思想）

tsuitate-bot本体の運営bot（`tsuitate-bot.service`）とは別サービスとして、
既存VPS（systemd常駐＋Caddy自動HTTPS）に相乗りする。AWSは不要。

1. ローカルで `openssl rand -hex 16` してランダムなwebhookパスを決める
   （以下 `<path>` と書いた箇所に使う）
2. VPSにSSHし、`tsuitate` ユーザーに切り替えてビルドする（`root`でSSHしている
   場合、`su -` の `-` を忘れるとログインシェルにならずPATH等が引き継がれない
   ので注意）:

   ```bash
   su - tsuitate
   # ~/tsuitate-bot が無ければ（本体bot用に既にクローン済みのはず）:
   #   git clone https://github.com/tempakyousuke/tsuitate-bot.git ~/tsuitate-bot
   cd ~/tsuitate-bot
   git pull   # webhook_bot 関連のコードを取り込む
   cargo build --release --bin webhook_bot
   ```

3. env file とsystemdユニットの2つのファイルを作って起動する。
   仮のSecretを使うのは、この時点ではまだサイト側に登録しておらず
   本物のSecretが発行されていないため（登録後にstep 6で本物へ差し替える）:

   ```bash
   # --- 設定値（Secret・戦略名など）を env file に書く ---
   sudo -u tsuitate tee /home/tsuitate/tsuitate-webhook-bot.env > /dev/null <<'EOF'
   TSUITATE_WEBHOOK_SECRET=temporary-secret-before-registration
   TSUITATE_WEBHOOK_PATH=/webhook/<path>
   TSUITATE_WEBHOOK_STRATEGY=estimator_v10
   TSUITATE_THINK_BUDGET_MS=2000
   TSUITATE_COLD_START_PREWARM_MS=2500
   TSUITATE_WEBHOOK_SESSION_DIR=/home/tsuitate/webhook-sessions
   TSUITATE_WEBHOOK_LOG_DIR=/home/tsuitate/webhook-logs
   EOF
   sudo chmod 600 /home/tsuitate/tsuitate-webhook-bot.env

   # --- systemd のサービス定義を作る（07-bot.sh の tsuitate-bot.service と同パターン） ---
   sudo tee /etc/systemd/system/tsuitate-webhook-bot.service > /dev/null <<'EOF'
   [Unit]
   Description=tsuitate-viewer webhook bot (webhook_bot)
   After=network.target

   [Service]
   User=tsuitate
   WorkingDirectory=/home/tsuitate/tsuitate-bot
   EnvironmentFile=/home/tsuitate/tsuitate-webhook-bot.env
   ExecStart=/home/tsuitate/tsuitate-bot/target/release/webhook_bot
   Restart=always
   RestartSec=5
   MemoryMax=512M

   [Install]
   WantedBy=multi-user.target
   EOF

   # --- systemd に認識させて起動 ---
   sudo systemctl daemon-reload
   sudo systemctl enable --now tsuitate-webhook-bot
   sudo systemctl status tsuitate-webhook-bot   # active (running) になっていればOK
   ```

   この時点では `TSUITATE_WEBHOOK_SECRET` が仮の値なので、外から本物の
   webhookが来てもHMAC検証に失敗して401を返す（＝まだ機能はしないが、
   プロセスとしては正常に起動している状態）。

4. 既存Caddyfile（`beta.tsuitate.info`）にパスベースの `handle` ブロックを
   1つ追記して `127.0.0.1:8787` へリバースプロキシする（新規ドメイン不要）:

   ```
   beta.tsuitate.info {
       handle /webhook/* {
           reverse_proxy 127.0.0.1:8787
       }
       reverse_proxy 127.0.0.1:3000
   }
   ```

   `caddy validate --config /etc/caddy/Caddyfile` → `systemctl reload caddy`。
   この編集は tsuitate リポジトリの自動化スクリプト（`05-https.sh` 等）には
   含めない。tsuitate-bot側の独立運用としてこの手順書で管理する
5. 「ついたて将棋ビューワー」の「Bot作成」フォームでBot名（`:` 始まり）と
   `https://beta.tsuitate.info/webhook/<path>` を登録 → 表示されるWebhook Secret
   を控える（**一度しか表示されない**）
6. env fileの `TSUITATE_WEBHOOK_SECRET` を本物のSecretに書き換えて再起動する:

   ```bash
   sudo -u tsuitate sed -i 's/^TSUITATE_WEBHOOK_SECRET=.*/TSUITATE_WEBHOOK_SECRET=<フォームで表示されたSecret>/' \
     /home/tsuitate/tsuitate-webhook-bot.env
   sudo systemctl restart tsuitate-webhook-bot
   sudo systemctl status tsuitate-webhook-bot
   ```

## プロフィール画像

サイトのbot設定でアップロードしている Kakurenbot のアイコンは
`assets/kakurenbot-icon/kakurenbot-a-512.webp`（2026-10-05、衝立から片目でのぞく
ロボット）。元は同じディレクトリの `kakurenbot-a.svg` で、差し替えるときは
SVG を直して `rsvg-convert -w 512 -h 512 kakurenbot-a.svg -o tmp.png` →
`cwebp tmp.png -o kakurenbot-a-512.webp` で書き出す。サイトの制約は
JPEG/PNG/WebP・100kB以下で、表示は円形に切り抜かれる（中心から直径80%の内側に収める）。

2体目の Ninja のアイコンは `assets/ninja-icon/ninja-a-512.webp`（2026-12-04、紺の頭巾に赤い鉢巻の
ロボットが衝立の上から両目でのぞく）。元は `ninja-a.svg` で、書き出し方は同じ。Kakurenbot と
兄弟に見えるよう、背景・輪郭線・衝立の色・耳のボルトをそろえてある。

## 稼働中の2体（2026-12-04〜）

| bot | 戦略 | サービス | env | ポート | ログ / セッション |
| --- | --- | --- | --- | --- | --- |
| Kakurenbot | 小さいネット（64ch） | `tsuitate-webhook-bot` | `tsuitate-webhook-bot.env` | 8787 | `webhook-logs` / `webhook-sessions` |
| Ninja | 大きいネット（128ch。設置時は `rl_scratch7w_v4`） | `tsuitate-webhook-bot-ninja` | `tsuitate-webhook-bot-ninja.env` | 8788 | `webhook-ninja-logs` / `webhook-ninja-sessions` |

env とログはどれも `/home/tsuitate/` の下。リポジトリとバイナリは2体で共有するので、更新は
pull とビルドを1回して、サービスを2つとも再起動する。Caddy は Ninja のパスだけを 8788 へ送る
`handle` を、既存の `/webhook/*` → 8787 の前に置いてある（下の節の構成）。
王様のかくれんぼ側の運営bot も同じ2体（`kakuren_bot` / `ninja`）で、そちらは tsuitate の
`docs/operations.md` の「運営bot」節。

## 別バージョンのbotを並行稼働させる（例: v10を動かしたままv20を追加）

「1プロセス = 1戦略 = 1エンドポイント」という設計なので、既存の稼働中プロセスに
触れずに別プロセスとして追加できる。コード変更は不要（対象の戦略が
`strategy::make()` に登録済みであれば）で、以下をv10とは別名義で用意するだけ:

- 別のbind先ポート（例 `TSUITATE_WEBHOOK_BIND=127.0.0.1:8788`）
- 別のwebhookパス（`openssl rand -hex 16` で生成し直す）
- `TSUITATE_WEBHOOK_STRATEGY=estimator_v20`
- 別のsystemdユニット（`tsuitate-webhook-bot-v20.service`）＋別のenv file
- 既存Caddyfileに新しいパス→新しいポートへの `handle` ブロックを1つ追記
  （既存の `/webhook/<v10のpath>` ブロックはそのまま残す）
- サイトの「Bot作成」フォームで別のBot名（例 `:EstimatorV20`）として新規登録し、
  別のWebhook Secretを取得

v10・v20は別プロセス・別ポート・別Secretで完全に独立するため、片方の再起動や
停止がもう片方に影響することはない。

## 既知の制約

- **プロセス再起動後の進行中対局**は、`TSUITATE_WEBHOOK_SESSION_DIR` があればディスクの
  観測イベント列から復元して0手目からのフルreplayを行い、無ければ全履歴の再送
  （`requestFullHistory`、1対局3回まで）で作り直す（〜2026-12 は dispatcher に再送の仕組みが無く、
  永続化が無いと 409 `history_gap` を返し続けて継続できなかった）。どちらもコールドスタートになる。
  当初は一括updateで粒子が完全枯渇するリスクがあったため、`bin/scenario.rs`と
  同じ「自分の手番ごとに逐次prewarmする」パターン（`strategy::prewarm_strategy_with_budget`）
  をコールドスタート経路に追加済み。HTTPではprewarmに既定2.5秒の上限を設け、
  残りの履歴は通常updateで処理する（80plyの合成履歴で約7.3秒）。
  合成した80ply（≒40手ずつ）の履歴で estimator_v10 のコールドスタートreplayを
  実測したもの（`webhook_session::tests::
  long_synthetic_history_replays_cold_start_with_estimator_v10_within_deadline`、
  `cargo test --release -- --ignored` で再実行できる）で、対局が長くなるほど
  この時間は伸びる。以前はサイトの登録に「レスポンス時間」（既定5000ms）があり
  10000ms程度を推奨していたが、**2026-10-06 時点で登録画面からこの項目が無くなっている**
  （ユーザー確認。上限が撤廃されたと推測しているが未検証で、サイト側の固定値が
  残っている可能性はある）。rl_search（`rl_search:...`）は同じ80plyで約6.5秒
  （`long_synthetic_history_replays_cold_start_with_rl_search_within_deadline`。推定器の更新が
  `slow_ms` を超えた手番は探索を省くガード込み）。`deadlineMs`（リクエストで渡ってくる値）は現状コード側で
  参照していない（差分化後の型定義からは消えており、欠落も許容する）ため、
  内部で早期打ち切りはしない
- `sfen` フィールドを使った `GameModel::diff_view` 相当の整合性チェックは
  実装していない（観測ログ経路のみで自己完結）。ただし履歴モデル自身の矛盾は
  400で拒否する。SFENとの照合が必要なズレの実例が出たら追加検討する
- ゲームID使い回し等で色が食い違った場合はセッションを作り直す（`SessionStore::session_for`）

## 実戦の挙動を後から調べる（`TSUITATE_WEBHOOK_LOG_DIR`）

「弱く感じる」等、実戦での挙動を後から検証したい場合は `TSUITATE_WEBHOOK_LOG_DIR`
を設定しておく。gameIdごとに `<dir>/<gameId>.jsonl` へ、検証済みリクエストごとに
1行（生payload全文・返した手・所要時間ms）が追記される:

```bash
# 該当対局の各手を時系列で
jq -r '"\(.ply)\t\(.elapsed_ms)ms\t\(.request.positions[(.ply|tostring)].fouls)\t\(.response)"' \
  /home/tsuitate/webhook-logs/<gameId>.jsonl

# 特定plyの生リクエストだけ詳しく見る
jq 'select(.ply == 12)' /home/tsuitate/webhook-logs/<gameId>.jsonl
```

gameIdはサイトの対局URL等から控えておく。コールドスタート（プロセス再起動直後の
フルreplay）が疑わしい場合は `elapsed_ms` が跳ねている行を探すとよい
（`journalctl -u tsuitate-webhook-bot` の再起動ログと突き合わせる）。

## ローカル動作確認

```sh
cargo build --release --bin webhook_bot
TSUITATE_WEBHOOK_SECRET=testsecret TSUITATE_WEBHOOK_BIND=127.0.0.1:8799 \
TSUITATE_WEBHOOK_STRATEGY=heuristic ./target/release/webhook_bot
```

別ターミナルで署名つきリクエストを送る（`openssl` で HMAC-SHA256 を計算）:

```sh
BODY='{"type":"your_turn","requestId":"r1","gameId":"g1","color":"b","number":0,"ply":0,"deadlineMs":5000,"game":{"type":"ついたて","requiredPlayers":{"b":1,"w":1}},"positions":{"0":{"sfen":"lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1","fouls":{"b":9,"w":9}}}}'
TS=$(date +%s)
SIG=$(printf '%s.%s' "$TS" "$BODY" | openssl dgst -sha256 -hmac testsecret | sed 's/^.* //')
curl -s -X POST "http://127.0.0.1:8799/webhook" \
  -H "Content-Type: application/json" \
  -H "X-Tsuitate-Timestamp: $TS" \
  -H "X-Tsuitate-Signature: sha256=$SIG" \
  --data "$BODY"
# => {"move":"+2726FU"}
```

2回目以降の差分リクエスト（`type`/`deadlineMs`/`game` なし・`basePly` あり・
positions は差分のみ）の形。ply 1 の `lastMove` には直前の応答で返した手を入れる:

```sh
BODY='{"requestId":"r2","gameId":"g1","color":"b","number":1,"ply":2,"basePly":0,"positions":{"1":{"sfen":"masked","lastMove":"+2726FU","lastInfo":0},"2":{"sfen":"masked","lastMove":"-0000ZZ","lastInfo":0}}}'
TS=$(date +%s)
SIG=$(printf '%s.%s' "$TS" "$BODY" | openssl dgst -sha256 -hmac testsecret | sed 's/^.* //')
curl -s -X POST "http://127.0.0.1:8799/webhook" \
  -H "Content-Type: application/json" \
  -H "X-Tsuitate-Timestamp: $TS" \
  -H "X-Tsuitate-Signature: sha256=$SIG" \
  --data "$BODY"
# => {"move":"+..."}（セッションが増分適用されて2手目を返す）
```
