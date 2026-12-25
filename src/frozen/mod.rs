//! 凍結した過去バージョンの戦略。
//!
//! アリーナ（bin/arena.rs）のガントレット比較の基準として挙動を固定する。
//! 新戦略の合格条件は凍結版への勝ち越し。**既定の対象は方策ネットの rl_v15 以降＋歩哨の estimator_v14**。
//! estimator の凍結版で残してあるのは v10（webhook 版 bot の既定の戦略）と v14 だけで、
//! v1〜v9・v11〜v13 は破棄済み（v6〜v9・v11〜v13 は 2026-12-01。成績は docs/frozen-versions.md）。
//! 非推移性（新しい版に勝つが一つ前に負ける）を検出するため、対象は複数置く。
//!
//! 運用ルール:
//! - 各ファイルは凍結後、ルールエンジンの追随を除いて編集しない
//! - 改善は src/estimator.rs / src/strategy.rs で行い、アリーナで確定したら
//!   その時点のコピーを estimator_vN.rs として追加し strategy::make に登録する
//! - ルールエンジン（shogi.rs / board.rs）と観測（observation.rs）は共有する
//!   （ルールのバグ修正は全バージョンに反映されるべきなので）

/// 方策ネットの凍結版の重み（`models/<ファイル名>`）。
///
/// **既定は実行時に読む**（2026-12-01）。以前は全版を `include_bytes!` で埋め込んでいて、
/// 戦略を作るバイナリ1本ごとに全版の重み（76版で約 200MB）が入り、`target/` が
/// release だけで約 10GB になっていた。読む場所は**ビルドしたリポジトリの `models/`**
/// （`CARGO_MANIFEST_DIR`）なので、ビルドした場所で動かすかぎり（手元・CI・本番の VPS）
/// 何も変わらない。読んだ重みは sha256 を凍結時点の値と照合する（違えば止まる）ので、
/// 埋め込みと同じ重みで動くことは実行時にも保証される。
///
/// バイナリを別の場所へ持っていく用途（配布する wheel など）は feature `embed-weights` で
/// 従来どおり埋め込む。
#[cfg(feature = "embed-weights")]
macro_rules! frozen_weights {
    ($file:literal, $sha:expr) => {
        std::borrow::Cow::Borrowed(
            include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/models/", $file)) as &'static [u8],
        )
    };
}
#[cfg(not(feature = "embed-weights"))]
macro_rules! frozen_weights {
    ($file:literal, $sha:expr) => {
        std::borrow::Cow::<'static, [u8]>::Owned(crate::frozen::read_weights($file, $sha))
    };
}
pub(crate) use frozen_weights;

/// `models/<file>` を読み、sha256 が凍結時点の値と一致することを確かめる（[`frozen_weights`] の実行時読み込み）。
#[cfg(not(feature = "embed-weights"))]
pub(crate) fn read_weights(file: &str, want_sha256: &str) -> Vec<u8> {
    try_read_weights(file, want_sha256).unwrap_or_else(|e| panic!("{e}"))
}

/// [`read_weights`] の本体。読めない・sha256 が違うときは理由を返す
#[cfg(not(feature = "embed-weights"))]
fn try_read_weights(file: &str, want_sha256: &str) -> Result<Vec<u8>, String> {
    use sha2::{Digest, Sha256};
    let path = format!("{}/models/{file}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(&path).map_err(|e| {
        format!(
            "凍結版の重み {path} が読めない（{e}）。ビルドしたリポジトリの models/ が要る。\
             別の場所で動かすなら --features embed-weights でビルドする"
        )
    })?;
    let got: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if got != want_sha256 {
        return Err(format!("凍結版の重み {path} が凍結時点と違う（sha256 {got}、凍結時点は {want_sha256}）"));
    }
    Ok(bytes)
}

/// 凍結ファイルのソースから、重みのファイル名と sha256 を取り出す（`scripts/freeze_rl.py` のテンプレートの形）
fn weights_entry(src: &str) -> Option<(&str, &str)> {
    let file = src.split_once("frozen_weights!(\"")?.1.split_once('"')?.0;
    let sha = src.split_once("pub const WEIGHTS_SHA256: &str = \"")?.1.split_once('"')?.0;
    Some((file, sha))
}

/// 戦略名が使う方策ネットの凍結版（`rl_v30`、`open:book:rl_v30` などに含まれる `rl_` 版）の重みが
/// **今読めるか**を確かめる。起動時の検査用（`main` / `webhook_bot`）。
///
/// 重みは最初の着手のときに読む（`net()` の `OnceLock`）ので、`strategy::make` が通っても
/// `models/` が欠けていれば対局の1手目で止まる。常駐の bot だと再起動 → 復帰対局でまた止まる、を
/// 繰り返して時間切れ負けになるので、起動の時点で落とす。`embed-weights` では何もしない（重みはバイナリの中）。
pub fn check_weights(strategy_name: &str) -> Result<(), String> {
    let tokens: Vec<&str> = strategy_name
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .collect();
    for (_, name, src) in SOURCES {
        if !name.starts_with("rl_") || !tokens.contains(name) {
            continue;
        }
        let Some((_file, _sha)) = weights_entry(src) else {
            return Err(format!("{name} の凍結ファイルに重みのファイル名か sha256 が見つからない"));
        };
        #[cfg(not(feature = "embed-weights"))]
        try_read_weights(_file, _sha)?;
    }
    Ok(())
}

pub mod estimator_v10;
pub mod estimator_v14;
/// v15 以降は方策ネット（DeepNash 路線）。推論の一式を固定コピーで持つ（`scripts/freeze_rl.py`）
pub mod rl_v15;
pub mod rl_v16;
pub mod rl_v17;
pub mod rl_v18;
pub mod rl_v19;
pub mod rl_v20;
pub mod rl_v21;
pub mod rl_v22;
pub mod rl_v23;
pub mod rl_v24;
pub mod rl_v25;
pub mod rl_v26;
pub mod rl_nyugyoku_v1;
pub mod rl_nyugyoku_v2;
pub mod rl_speed_v1;
pub mod rl_speed_v2;
pub mod rl_speed_v3;
pub mod rl_speed_v4;
pub mod rl_v27;
pub mod rl_v28;
pub mod rl_v29;
pub mod rl_v29branch_v1;
pub mod rl_v30;
pub mod rl_selfplay_v1;
pub mod rl_selfplay_v2;
pub mod rl_selfplay_v3;
pub mod rl_selfplay_v4;
pub mod rl_deduce_v1;
pub mod rl_deduce_v2;
pub mod rl_deduce_v3;
pub mod rl_deduce_v4;
pub mod rl_deduce_v5;
pub mod rl_deduce_v6;
pub mod rl_deduce_v7;
pub mod rl_deduce_v8;
pub mod rl_deduce_v9;
pub mod rl_deduce_v10;
pub mod rl_mmd_v1;
pub mod rl_mmd_v2;
pub mod rl_mmd_v3;
pub mod rl_mmd_v4;
pub mod rl_mmdopen_v1;
pub mod rl_mmdopen_v2;
pub mod rl_mmdopen_v3;
pub mod rl_mmdopen_v4;
pub mod rl_mmdopen_v5;
pub mod rl_mmdopen_v6;
pub mod rl_mmdopen_v7;
pub mod rl_mmdgae_v1;
pub mod rl_mmdopen_v8;
pub mod rl_mmdopen_v9;
pub mod rl_mmdopen_v10;
pub mod rl_mmdopen_v11;
pub mod rl_mmdopen_v12;
pub mod rl_mmdopen_v13;
pub mod rl_mmdopen_v14;
pub mod rl_mmdopen_v15;
pub mod rl_mmdhand_v1;
pub mod rl_mmdhandv1branch_v1;
pub mod rl_mmdhandex_v1;
pub mod rl_mmdhandex_v2;
pub mod rl_mmdhandexv2branch_v1;
pub mod rl_scratch_v1;
pub mod rl_scratch_v2;
pub mod rl_scratch5_v1;
pub mod rl_scratch5_v2;
pub mod rl_scratch5free_v1;
pub mod rl_scratch6_v1;
pub mod rl_scratch6_v2;
pub mod rl_scratch6w_v1;
pub mod rl_scratch6w_v2;
pub mod rl_scratch7w_v1;
pub mod rl_scratch7wb8_v1;
pub mod rl_scratch7w_v2;
pub mod rl_scratch7w_v3;
pub mod rl_distill8_v1;
pub mod rl_distill8_v2;
pub mod rl_distill8c64_v1;
pub mod rl_distill9_v1;
pub mod rl_distill10_v1;
pub mod rl_scratch7w_v4;
pub mod rl_scratch8w_v1;
pub mod rl_scratch8wall_v1;
pub mod rl_scratch8wbook2_v1;
pub mod rl_mmdv3branch_v1;
pub mod rl_guard_v1;

/// **hermetic 規約を適用する最初の版**（issue #21）。
///
/// v6〜v14 は凍結時点で `std::env::var("TSUITATE_...")` を持ち込んでおり、
/// 実行時のプロセス env に反応する。**過去の挙動を作り変えない**方針なので
/// 一括編集はしない（当時の計測結果と対応が取れなくなる）。
/// 代わりに、この版以降は `scripts/freeze_estimator.py` が env 読取を落とし、
/// 下のテストが実際に落ちていることを検査する。
pub const HERMETIC_FROM: u32 = 15;

/// 凍結版のソース（**compile-time に埋め込む**）。監査（どの env を読むか・
/// 共有依存が何か）と hermetic ガードが使う。版を足したらここにも足すこと。
pub const SOURCES: &[(u32, &str, &str)] = &[
    // estimator の凍結版は v10（webhook 版 bot の既定の戦略）と v14（ガントレットの歩哨）だけ残してある。
    // v6〜v9・v11〜v13 は 2026-12-01 に破棄した（方策ネットが全版に大差で勝ち越していて、
    // どこからも使っていなかった。番号は詰めない。成績は docs/frozen-versions.md と git 履歴）
    (10, "estimator_v10", include_str!("estimator_v10.rs")),
    (14, "estimator_v14", include_str!("estimator_v14.rs")),
    (15, "rl_v15", include_str!("rl_v15.rs")),
    (16, "rl_v16", include_str!("rl_v16.rs")),
    (17, "rl_v17", include_str!("rl_v17.rs")),
    (18, "rl_v18", include_str!("rl_v18.rs")),
    (19, "rl_v19", include_str!("rl_v19.rs")),
    (20, "rl_v20", include_str!("rl_v20.rs")),
    (21, "rl_v21", include_str!("rl_v21.rs")),
    (22, "rl_v22", include_str!("rl_v22.rs")),
    (23, "rl_v23", include_str!("rl_v23.rs")),
    (24, "rl_v24", include_str!("rl_v24.rs")),
    // スタイル特化の系列（rl_<系列>_vN）。番号は凍結の通し番号（HERMETIC_FROM の判定に使う）
    (25, "rl_nyugyoku_v1", include_str!("rl_nyugyoku_v1.rs")),
    (26, "rl_speed_v1", include_str!("rl_speed_v1.rs")),
    (27, "rl_guard_v1", include_str!("rl_guard_v1.rs")),
    (28, "rl_v25", include_str!("rl_v25.rs")),
    (29, "rl_speed_v2", include_str!("rl_speed_v2.rs")),
    (30, "rl_nyugyoku_v2", include_str!("rl_nyugyoku_v2.rs")),
    (31, "rl_v26", include_str!("rl_v26.rs")),
    (32, "rl_speed_v3", include_str!("rl_speed_v3.rs")),
    (33, "rl_speed_v4", include_str!("rl_speed_v4.rs")),
    (34, "rl_v27", include_str!("rl_v27.rs")),
    (35, "rl_v28", include_str!("rl_v28.rs")),
    (36, "rl_v29", include_str!("rl_v29.rs")),
    (37, "rl_v29branch_v1", include_str!("rl_v29branch_v1.rs")),
    (38, "rl_v30", include_str!("rl_v30.rs")),
    (39, "rl_selfplay_v1", include_str!("rl_selfplay_v1.rs")),
    (40, "rl_selfplay_v2", include_str!("rl_selfplay_v2.rs")),
    (41, "rl_selfplay_v3", include_str!("rl_selfplay_v3.rs")),
    (42, "rl_selfplay_v4", include_str!("rl_selfplay_v4.rs")),
    (43, "rl_deduce_v1", include_str!("rl_deduce_v1.rs")),
    (44, "rl_deduce_v2", include_str!("rl_deduce_v2.rs")),
    (45, "rl_deduce_v3", include_str!("rl_deduce_v3.rs")),
    (46, "rl_deduce_v4", include_str!("rl_deduce_v4.rs")),
    (47, "rl_deduce_v5", include_str!("rl_deduce_v5.rs")),
    (48, "rl_deduce_v6", include_str!("rl_deduce_v6.rs")),
    (49, "rl_deduce_v7", include_str!("rl_deduce_v7.rs")),
    (50, "rl_deduce_v8", include_str!("rl_deduce_v8.rs")),
    (51, "rl_deduce_v9", include_str!("rl_deduce_v9.rs")),
    (52, "rl_deduce_v10", include_str!("rl_deduce_v10.rs")),
    (53, "rl_mmd_v1", include_str!("rl_mmd_v1.rs")),
    (54, "rl_mmd_v2", include_str!("rl_mmd_v2.rs")),
    (55, "rl_mmd_v3", include_str!("rl_mmd_v3.rs")),
    (56, "rl_mmdv3branch_v1", include_str!("rl_mmdv3branch_v1.rs")),
    (57, "rl_mmd_v4", include_str!("rl_mmd_v4.rs")),
    (58, "rl_mmdopen_v1", include_str!("rl_mmdopen_v1.rs")),
    (59, "rl_mmdopen_v2", include_str!("rl_mmdopen_v2.rs")),
    (60, "rl_mmdopen_v3", include_str!("rl_mmdopen_v3.rs")),
    (61, "rl_mmdopen_v4", include_str!("rl_mmdopen_v4.rs")),
    (62, "rl_mmdopen_v5", include_str!("rl_mmdopen_v5.rs")),
    (63, "rl_mmdopen_v6", include_str!("rl_mmdopen_v6.rs")),
    (64, "rl_mmdopen_v7", include_str!("rl_mmdopen_v7.rs")),
    (65, "rl_mmdgae_v1", include_str!("rl_mmdgae_v1.rs")),
    (66, "rl_mmdopen_v8", include_str!("rl_mmdopen_v8.rs")),
    (67, "rl_mmdopen_v9", include_str!("rl_mmdopen_v9.rs")),
    (68, "rl_mmdopen_v10", include_str!("rl_mmdopen_v10.rs")),
    (69, "rl_mmdopen_v11", include_str!("rl_mmdopen_v11.rs")),
    (70, "rl_mmdopen_v12", include_str!("rl_mmdopen_v12.rs")),
    (71, "rl_mmdopen_v13", include_str!("rl_mmdopen_v13.rs")),
    (72, "rl_mmdopen_v14", include_str!("rl_mmdopen_v14.rs")),
    (73, "rl_mmdopen_v15", include_str!("rl_mmdopen_v15.rs")),
    (74, "rl_mmdhand_v1", include_str!("rl_mmdhand_v1.rs")),
    (75, "rl_mmdhandv1branch_v1", include_str!("rl_mmdhandv1branch_v1.rs")),
    (76, "rl_mmdhandex_v1", include_str!("rl_mmdhandex_v1.rs")),
    (77, "rl_mmdhandex_v2", include_str!("rl_mmdhandex_v2.rs")),
    (78, "rl_mmdhandexv2branch_v1", include_str!("rl_mmdhandexv2branch_v1.rs")),
    (79, "rl_scratch_v1", include_str!("rl_scratch_v1.rs")),
    (80, "rl_scratch_v2", include_str!("rl_scratch_v2.rs")),
    (81, "rl_scratch5_v1", include_str!("rl_scratch5_v1.rs")),
    (82, "rl_scratch5_v2", include_str!("rl_scratch5_v2.rs")),
    (83, "rl_scratch5free_v1", include_str!("rl_scratch5free_v1.rs")),
    (84, "rl_scratch6_v1", include_str!("rl_scratch6_v1.rs")),
    (85, "rl_scratch6w_v1", include_str!("rl_scratch6w_v1.rs")),
    (86, "rl_scratch6_v2", include_str!("rl_scratch6_v2.rs")),
    (87, "rl_scratch6w_v2", include_str!("rl_scratch6w_v2.rs")),
    (88, "rl_scratch7w_v1", include_str!("rl_scratch7w_v1.rs")),
    (89, "rl_scratch7wb8_v1", include_str!("rl_scratch7wb8_v1.rs")),
    (90, "rl_scratch7w_v2", include_str!("rl_scratch7w_v2.rs")),
    (91, "rl_scratch7w_v3", include_str!("rl_scratch7w_v3.rs")),
    (92, "rl_scratch8w_v1", include_str!("rl_scratch8w_v1.rs")),
    (93, "rl_scratch8wall_v1", include_str!("rl_scratch8wall_v1.rs")),
    (94, "rl_scratch8wbook2_v1", include_str!("rl_scratch8wbook2_v1.rs")),
    (95, "rl_scratch7w_v4", include_str!("rl_scratch7w_v4.rs")),
    (96, "rl_distill8_v1", include_str!("rl_distill8_v1.rs")),
    (97, "rl_distill8_v2", include_str!("rl_distill8_v2.rs")),
    (98, "rl_distill8c64_v1", include_str!("rl_distill8c64_v1.rs")),
    (99, "rl_distill9_v1", include_str!("rl_distill9_v1.rs")),
    (100, "rl_distill10_v1", include_str!("rl_distill10_v1.rs")),
];

/// 凍結版 `name` が**自分のファイルの中で**読む `TSUITATE_*` の一覧。
/// 共有モジュール経由の読取は含まない（それは呼び出し側が別途走査する）。
///
/// `std::env::var(name)` のように**変数越しに**読む箇所（思考予算）があるので、
/// 呼び出し形ではなく**文字列リテラル**を拾う（安全側 = 多めに出る）。
/// doc コメントの中は backtick で書く規約なので誤検出しない。
pub fn env_keys_in_source(name: &str) -> Vec<String> {
    let Some((_, _, src)) = SOURCES.iter().find(|(_, n, _)| *n == name) else {
        return vec![];
    };
    env_literals(src)
}

/// ソース中の `"TSUITATE_*"` 文字列リテラルを拾う。
fn env_literals(src: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for (i, _) in src.match_indices("\"TSUITATE_") {
        let rest = &src[i + 1..];
        if let Some(end) = rest.find('"') {
            out.push(rest[..end].to_string());
        }
    }
    out.sort();
    out.dedup();
    out
}

/// **共有モジュール経由で凍結版に効く env**。
///
/// 実装が `crate::config` を経由するので、モジュール本体には文字列リテラルが
/// 無い（`opening.rs` は `config` が解決した `joseki_path` を読むだけ）。
/// 走査では拾えないので明示する。
const SHARED_MODULE_ENV: &[(&str, &[&str])] = &[("opening", &["TSUITATE_JOSEKI"])];

/// 凍結版 `name` が**共有モジュール経由も含めて**読む env の一覧。
///
/// 凍結ファイル自身のリテラルだけを見ると、v12〜v14 が `opening.rs` 経由で
/// 読む `TSUITATE_JOSEKI` を取りこぼす（PR #20 4回目レビューと同じ穴）。
pub fn env_keys_read_by(name: &str) -> Vec<String> {
    let mut out = env_keys_in_source(name);
    for (_, _, module, src) in SHARED_MODEL_PINS {
        if versions_using(module).contains(&name) {
            out.extend(env_literals(src));
        }
    }
    for (module, keys) in SHARED_MODULE_ENV {
        if versions_using(module).contains(&name) {
            out.extend(keys.iter().map(|k| k.to_string()));
        }
    }
    out.sort();
    out.dedup();
    out
}

/// 凍結版の**実効思考予算**（PR #22 再レビュー P2）。
///
/// 予算の読み方は版ごとに違う（v12/v13 は凍結時に
/// `TSUITATE_CAND_THINK_BUDGET_MS` を持ち込んでいて読む、v14 以前の他の版は
/// `TSUITATE_THINK_BUDGET_MS` だけ、v15 以降は**どちらも読まない**）。
/// **凍結ファイル自身から読み取り規則と既定値を取り出す**ので、
/// 「現行 estimator の解決式で代用する」ことによる嘘を混ぜない。
///
/// 凍結版でない名前は `None`（呼び出し側が instance config か「該当なし」を選ぶ）。
/// 方策ネットの凍結版（`rl_v15` 以降）は思考予算を持たないので 0。
pub fn effective_think_budget_ms(
    name: &str,
    env: &std::collections::BTreeMap<String, String>,
) -> Option<u64> {
    let (_, _, src) = SOURCES.iter().find(|(_, n, _)| *n == name)?;
    // 既定値（凍結ファイル自身の const）
    let default = src
        .split("const DEFAULT_THINK_BUDGET_MS: u64 = ")
        .nth(1)
        .and_then(|rest| rest.split(';').next())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    // 読む env 名を、凍結ファイルに書かれている順で拾う
    let keys: Vec<&str> = match src.split("for name in [").nth(1).and_then(|r| r.split(']').next())
    {
        // v12 / v13 のように配列で優先順を書いている版
        Some(list) => list
            .split(',')
            .filter_map(|t| t.trim().strip_prefix('"')?.strip_suffix('"'))
            .collect(),
        // 単一キーを直接読む版（v6〜v11）。v15 以降は env を読まないので空
        None => {
            let mut v = vec![];
            for k in ["TSUITATE_CAND_THINK_BUDGET_MS", "TSUITATE_THINK_BUDGET_MS"] {
                if src.contains(&format!("env::var(\"{k}\")")) {
                    v.push(k);
                }
            }
            v
        }
    };
    Some(
        keys.iter()
            .find_map(|k| env.get(*k).and_then(|v| v.parse::<u64>().ok()))
            .unwrap_or(default),
    )
}

/// 凍結版の**実効挙動の指紋**（PR #22 レビュー指摘4）。
///
/// 「相手の設定」を現行 `StrategyConfig` の指紋で記録すると、v6〜v14 は
/// 各凍結ファイル内の旧既定値・旧 env 読取規則で動くので**相手名に依らず
/// 同じ値**になり、実効設定を表さない。ここでは名前だけでは表せないものを混ぜる:
///
/// - 凍結版ソースの sha256（その版そのもの）
/// - **その版が読む env の実効値**（共有モジュール経由を含む）
/// - その版が呼ぶ共有モデル・データの pin ハッシュ
///
/// 凍結版でない名前（現行 estimator 系）は `None`。呼び出し側が
/// instance の `StrategyConfig::fingerprint()` を使うこと。
pub fn behavior_fingerprint(
    name: &str,
    env: &std::collections::BTreeMap<String, String>,
) -> Option<String> {
    use sha2::{Digest, Sha256};
    let (_, _, src) = SOURCES.iter().find(|(_, n, _)| *n == name)?;
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    h.update(b"\x00");
    h.update(sha256_hex(src).as_bytes());
    for k in env_keys_read_by(name) {
        h.update(b"\x00");
        h.update(k.as_bytes());
        h.update(b"=");
        h.update(env.get(&k).map(String::as_str).unwrap_or("").as_bytes());
    }
    for (path, _, module, shared) in SHARED_MODEL_PINS {
        if versions_using(module).contains(&name) {
            h.update(b"\x00");
            h.update(path.as_bytes());
            h.update(b"=");
            h.update(sha256_hex(shared).as_bytes());
        }
    }
    Some(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// **凍結版が呼ぶ共有モデル・特徴量モジュール**（issue #21 の依存監査）。
///
/// ここに載っているファイルを更新すると、依存している凍結版の**挙動が変わる**。
/// 実際に 2026-08-21 の value NN 再学習（`src/value_nn.rs`）は v12〜v14 の挙動を
/// 変えている（当時は検知する仕組みが無かった）。opp_move NN は同じ問題に対して
/// `opp_move_nn_v25.rs` という固定コピーを作って解決した先例。
///
/// 記録した sha256 と実ファイルが食い違うとテストが落ちるので、更新する人は
/// 「どの凍結版の挙動が変わるか」を必ず一度は見ることになる。対応は2択:
/// - 固定コピーを作って凍結版だけそちらを呼ばせる（`opp_move_nn_v25` 方式）
/// - 変わることを承知でハッシュを更新し、影響する基準の再計測を記録する
pub const SHARED_MODEL_PINS: &[(&str, &str, &str, &str)] = &[
    (
        "src/likelihood.rs",
        "296d5ce86f6b89d6b433d82bb29cedf5921f8a78738646fa41a90dbfa38342fb",
        "likelihood",
        include_str!("../likelihood.rs"),
    ),
    (
        "src/opp_move_nn_v25.rs",
        "3a1cf06b261f6253ecc95cae27b11d69eb05a3c8f345a82a3c09d530d82d2b90",
        "opp_move_nn_v25",
        include_str!("../opp_move_nn_v25.rs"),
    ),
    (
        "src/opp_move_features.rs",
        "ba6a075b78120105c3b36e0043b1ed08ab84c45f29978b1e0caa8a67ed2024d4",
        "opp_move_features",
        include_str!("../opp_move_features.rs"),
    ),
    (
        "src/value_nn_v22.rs",
        "7d89a8ae23c07b99d7ef37405ca113a6ca2420d0f4fc40f389ac0b0b4204b42f",
        "value_nn_v22",
        include_str!("../value_nn_v22.rs"),
    ),
    (
        "src/value_features.rs",
        "b309c5778792b06dd96fe0366a658c789ae018e4a88a42d0537a45726f211597",
        "value_features",
        include_str!("../value_features.rs"),
    ),
    (
        "src/belief_nn.rs",
        "6a421d86c3881a0dcaee96d70ead71a32c9d2ce9a4ccdcaf9cd4d20b728562a9",
        "belief_nn",
        include_str!("../belief_nn.rs"),
    ),
    (
        "src/belief_features.rs",
        "78a64579e94658861312603b87bbe174f345fd04013fe7224e37eb2a38df38fd",
        "belief_features",
        include_str!("../belief_features.rs"),
    ),
    (
        // **定跡の読み込み実装**。パスの解決規則やフォールバックを変えると
        // 凍結版の序盤分布が変わる（この中の `TSUITATE_JOSEKI` が
        // `env_keys_read_by` で凍結版の実効 env として拾われる）
        "src/opening.rs",
        // 2026-08-26 更新（PR #25）: `load()` の中身を `parse_book()` へ切り出し、
        // 「与えた bytes からキャッシュへ入れる」`preload()` を足した。**凍結版の
        // 挙動は変わらない**（`load()` の読み取り規則・フォールバックは文字どおり
        // 同じで、`preload` を呼ぶのは `bin/export_eval_rank_data` だけ）ので、
        // 基準の再計測はしていない。ここは「読んだ上での更新」
        "ff35932492b9dc3a2917aca1c1971c130ba131b3353ddc3d4389e971eb43f05e",
        "opening",
        include_str!("../opening.rs"),
    ),
    (
        // **定跡データ**。パスは凍結版が固定するが、中身は実行時に読むので
        // ここで内容を pin する（編集すると v12〜v14 と v15 以降の序盤分布が変わる）
        "joseki.json",
        "5076b863f0c68d001df2405e63692b8475bba0386d4b32af1f6b0a5e3e8acaa8",
        "opening",
        include_str!("../../joseki.json"),
    ),
    (
        "src/king_belief_nn.rs",
        "dc8e4165ec0c5a78c4a8c44d2dceb3547f48179b747834455186a44c7815499d",
        "king_belief_nn",
        include_str!("../king_belief_nn.rs"),
    ),
    (
        // **自駒の再構成**。方策ネットの凍結版（rl_v15〜）が観測のテンソル化で使う
        // （取られた駒・王手されたときの自玉の位置）。estimator の凍結版 v6〜v14 も使っていた
        // （v15 の凍結時に pin へ加えて判明）。変えると全凍結版の挙動が変わりうる
        "src/model.rs",
        "7fcbf2018bbec4f221603b0b4f090e0a44c1e763ddb0a4ac8934bdf41e0524ff",
        "model",
        include_str!("../model.rs"),
    ),
    (
        // **観測からの演繹**。方策ネットの凍結版のうちエンコーダ v2（確定事実のプレーンつき、rl_deduce_v1〜）が
        // 相手玉の候補と動けない歩のプレーンに使う。estimator の凍結版 v8〜v14 も呼んでいた（rl_deduce_v1 の凍結で
        // pin に加えた。それまでは pin なしの共有だった）。変えるとプレーンの中身＝挙動が変わりうるので、
        // 速くするだけの書き換え（差分更新など）でも出力が同じことを確かめてから更新する。
        // 2026-10-18 更新: `opp_king_candidates` / `immobile_opponent_pawns` の途中状態を `KingCandidates` /
        // `ImmobilePawns` へ切り出した（RL のエンコーダが観測ログの伸びたぶんだけ処理するため）。両関数はそれを
        // 通るだけで**出力は同じ**: 書き換えの前後で、ランダム対局 300局・37,816決定点の両側の両関数の結果と
        // v2 の観測テンソルの sha256 が一致した。ここは「読んだ上での更新」
        "src/deduce.rs",
        "881ee480782575d76d36e3f913b7316278f97ef36991f560a281e31988d3ebab",
        "deduce",
        include_str!("../deduce.rs"),
    ),
    (
        // 締めた相手玉の候補（エンコーダ v6 の `king_tight` のプレーン）。v6 以降の encode.rs を固定コピーした
        // 方策ネットの凍結版が共有のまま呼ぶ（2026-11-23、rl_scratch5free_v1 の凍結で足した。この版のネットは
        // v5 の 124枚しか読まないが、エンコーダの固定コピーは v6 の全プレーンを書く）
        // 2026-11-30 更新: 規則 4（今の手番の反則で埋まったと分かったマスから、直前の相手の1手を計算し直す）を
        // `RULE_FOUL_OCC` として足した。凍結版の固定コピーとエンコーダが呼ぶ `KingCandidatesTight::new` は規則 1〜3 のままで、
        // 規則 4 込みは `latest`（まだ誰も入力に使っていない）。`new` の出力が変わらないことは
        // `rl凍結版は元の重みと同じ手を指す`（全版）で確かめた。ここは「読んだ上での更新」
        // 2026-12-10 更新: 規則 5（居ると分かっている相手の駒を王手の読みに使う）を `RULE_KNOWN_CHECK` として足した。
        // 規則 5 は bit を渡したときだけ動き、`new`（規則 1〜3）と v8 の固定コピーが名指しする規則 1〜4 の出力は変わらない。
        // `rl凍結版は元の重みと同じ手を指す`（全版）で確かめた。ここは「読んだ上での更新」
        // 2026-12-11 更新: 規則 6（自分の飛び駒が通り抜けたマスに玉はいない）を `RULE_PASSED` として足した。規則 5 と同じく
        // bit を渡したときだけ動く。ここは「読んだ上での更新」
        // 2026-12-11 更新（2回目）: 規則 7（玉が動いたのなら、空と分かったマスは空のまま = 飛び駒の利きが確かに届く）・
        // 規則 8（歩打ちの反則も、打ち歩詰めがありえなければ駒がいる証拠）・規則 9（合駒が無かったと分かれば玉は動いていた）を
        // 足した。bit が u8 に入らないので内部の規則の集合は u16 にしたが、規則 1〜6 の定数は u8 のままで、
        // `with_rules` は u8 も受ける（凍結版の固定コピーの `RULES_V8: u8` はそのまま通る）。規則 7〜9 も bit を渡したときだけ動く。
        // `rl凍結版は元の重みと同じ手を指す` で確かめた。ここは「読んだ上での更新」
        "src/deduce_king.rs",
        "357473bec3bddba07e0b52bb05b25d29c17d8b4fdd404b3abc49a27f4a2ebcc4",
        "deduce_king",
        include_str!("../deduce_king.rs"),
    ),
];

/// 共有モジュール `module`（`likelihood` 等のモジュール名）を呼ぶ凍結版の一覧。
/// 再学習・係数更新の前に「何が動くか」を機械的に出すために使う。
pub fn versions_using(module: &str) -> Vec<&'static str> {
    let needle = format!("crate::{module}::");
    SOURCES
        .iter()
        .filter(|(_, _, src)| src.contains(&needle))
        .map(|(_, n, _)| *n)
        .collect()
}

fn sha256_hex(src: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(src.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **hermetic ガード**（issue #21）: v15 以降の凍結版は戦略 env を読まない。
    /// `scripts/freeze_estimator.py` が落とし忘れたらここで落ちる。
    #[test]
    fn 新しい凍結版は戦略envを読まない() {
        for (v, name, _) in SOURCES.iter().filter(|(v, _, _)| *v >= HERMETIC_FROM) {
            let keys = env_keys_in_source(name);
            assert!(
                keys.is_empty(),
                "凍結版 v{v} が実行時 env を読んでいます: {keys:?}\n                 \
                 scripts/freeze_estimator.py が落とすはずの経路です（issue #21）"
            );
        }
    }

    /// **共有モデル・データの更新を検知する**（issue #21）。
    /// 凍結版が呼ぶファイルの内容が変わったら、影響する基準を必ず見る。
    #[test]
    fn 共有モデルの更新は凍結版への影響つきで検知される() {
        for (path, want, module, src) in SHARED_MODEL_PINS {
            let got = sha256_hex(src);
            let affected = versions_using(module);
            assert_eq!(
                &got.as_str(),
                want,
                "\n{path} が凍結時点から変わっています。\n                 \
                 影響する凍結版: {affected:?}\n                 \
                 対応は2択です（issue #21 / docs/frozen-hermetic-boundary.md）:\n                 \
                 (a) 固定コピーを作って凍結版だけそちらを呼ばせる（opp_move_nn_v25 方式）\n                 \
                 (b) 変わることを承知でこの sha256 を {got} へ更新し、\n                     \
                     影響する基準の再計測を CLAUDE.md へ記録する"
            );
        }
    }

    /// 依存の一覧が機械可読に出せる（再学習前のチェックリスト用）。
    #[test]
    fn 共有モジュールから影響する凍結版を引ける() {
        assert_eq!(versions_using("king_belief_nn"), vec!["estimator_v14"]);
        // 自駒の再構成は estimator の凍結版も rl_v15 も使う（v15 の凍結で pin に加えた）
        let model_users = versions_using("model");
        for name in ["rl_v15", "rl_v16", "rl_v17", "rl_v18", "rl_v19", "rl_v20", "rl_v21", "rl_v22", "rl_v23", "rl_v24", "rl_v25", "rl_v26", "rl_v27", "rl_v28", "rl_v29", "rl_v29branch_v1", "rl_v30", "rl_selfplay_v1", "rl_selfplay_v2", "rl_selfplay_v3", "rl_selfplay_v4", "rl_deduce_v1", "rl_deduce_v2", "rl_deduce_v3", "rl_deduce_v4", "rl_deduce_v5", "rl_deduce_v6", "rl_deduce_v7", "rl_deduce_v8", "rl_deduce_v9", "rl_deduce_v10", "rl_mmd_v1", "rl_mmd_v2", "rl_mmd_v3", "rl_mmd_v4", "rl_mmdopen_v1", "rl_mmdopen_v2", "rl_mmdopen_v3", "rl_mmdopen_v4", "rl_mmdopen_v5", "rl_mmdopen_v6", "rl_mmdopen_v7", "rl_mmdopen_v8", "rl_mmdopen_v9", "rl_mmdopen_v10", "rl_mmdopen_v11", "rl_mmdopen_v12", "rl_mmdopen_v13", "rl_mmdopen_v14", "rl_mmdopen_v15", "rl_mmdhand_v1", "rl_mmdhandv1branch_v1", "rl_mmdhandex_v1", "rl_mmdhandex_v2", "rl_mmdhandexv2branch_v1", "rl_mmdgae_v1", "rl_mmdv3branch_v1", "rl_nyugyoku_v1", "rl_nyugyoku_v2", "rl_speed_v1", "rl_speed_v2", "rl_speed_v3", "rl_speed_v4", "rl_guard_v1", "rl_scratch_v1", "rl_scratch_v2", "rl_scratch5_v1", "rl_scratch5_v2", "rl_scratch5free_v1", "rl_scratch6_v1", "rl_scratch6_v2", "rl_scratch6w_v1", "rl_scratch6w_v2", "rl_scratch7w_v1", "rl_scratch7wb8_v1", "rl_scratch7w_v2", "rl_scratch7w_v3", "rl_scratch7w_v4", "rl_distill8_v1", "rl_distill8_v2", "rl_distill8c64_v1", "rl_distill9_v1", "rl_distill10_v1", "rl_scratch8w_v1", "rl_scratch8wall_v1", "rl_scratch8wbook2_v1", "estimator_v14"] {
            assert!(model_users.contains(&name), "{name}");
        }
        // 観測からの演繹は estimator の v8〜v14 と、エンコーダ v2 の方策ネット（rl_deduce_v1〜）が使う
        let deduce_users = versions_using("deduce");
        for name in ["estimator_v10", "estimator_v14", "rl_deduce_v1", "rl_deduce_v2", "rl_deduce_v3", "rl_deduce_v4", "rl_deduce_v5", "rl_deduce_v6", "rl_deduce_v7", "rl_deduce_v8", "rl_deduce_v9", "rl_deduce_v10", "rl_mmd_v1", "rl_mmd_v2", "rl_mmd_v3", "rl_mmd_v4", "rl_mmdopen_v1", "rl_mmdopen_v2", "rl_mmdopen_v3", "rl_mmdopen_v4", "rl_mmdopen_v5", "rl_mmdopen_v6", "rl_mmdopen_v7", "rl_mmdopen_v8", "rl_mmdopen_v9", "rl_mmdopen_v10", "rl_mmdopen_v11", "rl_mmdopen_v12", "rl_mmdopen_v13", "rl_mmdopen_v14", "rl_mmdopen_v15", "rl_mmdhand_v1", "rl_mmdhandv1branch_v1", "rl_mmdhandex_v1", "rl_mmdhandex_v2", "rl_mmdhandexv2branch_v1", "rl_mmdgae_v1", "rl_mmdv3branch_v1", "rl_scratch_v1", "rl_scratch_v2", "rl_scratch5_v1", "rl_scratch5_v2", "rl_scratch5free_v1", "rl_scratch6_v1", "rl_scratch6_v2", "rl_scratch6w_v1", "rl_scratch6w_v2", "rl_scratch7w_v1", "rl_scratch7wb8_v1", "rl_scratch7w_v2", "rl_scratch7w_v3", "rl_scratch7w_v4", "rl_distill8_v1", "rl_distill8_v2", "rl_distill8c64_v1", "rl_distill9_v1", "rl_distill10_v1", "rl_scratch8w_v1", "rl_scratch8wall_v1", "rl_scratch8wbook2_v1"] {
            assert!(deduce_users.contains(&name), "{name}");
        }
        assert!(!deduce_users.contains(&"rl_selfplay_v4"));
        // v10 は NN の重みを自分のファイルへコピーしているので影響しない
        assert!(versions_using("opp_move_nn").is_empty());
        for pinned in ["opp_move_nn_v25", "value_nn_v22"] {
            assert_eq!(versions_using(pinned), vec!["estimator_v14"], "{pinned}");
        }
        // **共有の生モジュールはもう凍結版から呼ばれない**（固定コピーへ移した）
        for shared in ["value_nn", "opp_move_nn"] {
            assert!(
                versions_using(shared).is_empty(),
                "{shared} を凍結版が直接呼んでいる（固定コピーへ向けること）"
            );
        }
    }

    /// **生成側のガード**（issue #21 の完了条件「freeze 生成時に env 読取漏れを
    /// 検出する CI ガード」）。`scripts/freeze_estimator.py` を実際に走らせて、
    /// 生成物に実行時 env が残らないこと・打ち切られていないことを見る。
    ///
    /// 以前 `strip_file` が最初のテストモジュールでファイル末尾まで打ち切って
    /// いた（strategy.rs の 2523 行目以降が丸ごと欠ける）ので、行数の検査も入れる。
    #[test]
    fn freeze生成物は実行時envを読まない() {
        let out = match std::process::Command::new("python3")
            .args(["scripts/freeze_estimator.py", "99", "2026-01-01", "ガード"])
            .output()
        {
            Ok(o) => o,
            // python3 が無い環境ではスキップ（CI には必ずある）
            Err(_) => return,
        };
        assert!(
            out.status.success(),
            "freeze スクリプトが失敗しました:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let body = String::from_utf8_lossy(&out.stdout);
        assert!(
            !body.contains("env::var("),
            "生成した凍結版が実行時 env を読んでいます（issue #21）"
        );
        assert!(body.contains("fn frozen_config()"), "実効設定の固定が入っていない");
        assert!(
            body.contains("pub struct EstimatorV99"),
            "本体が生成されていない（strip_file の打ち切り？）"
        );
        // 3ファイル合計から test / drop 対象を引いた規模。半分以下なら打ち切り
        let lines = body.lines().count();
        assert!(lines > 12_000, "生成物が短すぎます（{lines} 行）");
    }

    /// **相手の実効挙動の指紋**は名前だけでは決まらない（PR #22 レビュー指摘4）。
    #[test]
    fn 凍結版の挙動指紋は版とenvと共有pinで決まる() {
        use std::collections::BTreeMap;
        let empty = BTreeMap::new();
        let v10 = behavior_fingerprint("estimator_v10", &empty).expect("v10");
        let v14 = behavior_fingerprint("estimator_v14", &empty).expect("v14");
        assert_ne!(v10, v14, "版が違えば違う（現行 config の指紋は同じ値になる）");

        // その版が読む env を変えると動く
        let mut env = BTreeMap::new();
        env.insert("TSUITATE_HAND_ASSET_W".to_string(), "0.5".to_string());
        assert!(env_keys_read_by("estimator_v14").contains(&"TSUITATE_HAND_ASSET_W".to_string()));
        assert_ne!(behavior_fingerprint("estimator_v14", &env).unwrap(), v14);

        // **共有モジュール経由の env（定跡パス）も拾う**
        assert!(
            env_keys_read_by("estimator_v14").contains(&"TSUITATE_JOSEKI".to_string()),
            "opening.rs 経由の TSUITATE_JOSEKI を取りこぼしている"
        );
        assert!(!env_keys_in_source("estimator_v14").contains(&"TSUITATE_JOSEKI".to_string()));
        let mut jos = BTreeMap::new();
        jos.insert("TSUITATE_JOSEKI".to_string(), "other.json".to_string());
        assert_ne!(behavior_fingerprint("estimator_v14", &jos).unwrap(), v14);

        // その版が読まない env では動かない
        let mut other = BTreeMap::new();
        other.insert("TSUITATE_KING_REPEAT_FOUL_W".to_string(), "0.8".to_string());
        assert!(!env_keys_read_by("estimator_v14").contains(&"TSUITATE_KING_REPEAT_FOUL_W".to_string()));
        assert_eq!(behavior_fingerprint("estimator_v14", &other).unwrap(), v14);

        // 凍結版でない名前は None（呼び出し側が instance config の指紋を使う）
        assert!(behavior_fingerprint("estimator", &empty).is_none());

        // 共有モジュール経由の env は STRATEGY_ENV_KEYS にも載っていること
        for (_, keys) in SHARED_MODULE_ENV {
            for k in *keys {
                assert!(crate::config::STRATEGY_ENV_KEYS.contains(k), "{k}");
            }
        }
    }

    /// 凍結版の実効予算は**版ごとの読み取り規則**で決まる（PR #22 再レビュー P2）。
    #[test]
    fn 凍結版の実効思考予算は版ごとの規則で決まる() {
        use std::collections::BTreeMap;
        let mut cand = BTreeMap::new();
        cand.insert("TSUITATE_CAND_THINK_BUDGET_MS".to_string(), "777".to_string());
        let mut common = BTreeMap::new();
        common.insert("TSUITATE_THINK_BUDGET_MS".to_string(), "555".to_string());
        let empty = BTreeMap::new();

        // どの版も未設定なら凍結時点の既定（方策ネットの版は思考予算を持たないので 0）
        for (_, name, _) in SOURCES {
            let want = if name.starts_with("estimator_") { 2000 } else { 0 };
            assert_eq!(effective_think_budget_ms(name, &empty), Some(want), "{name}");
        }
        // 残してある版（v10 / v14）は候補専用の名前を読まない（読んでいたのは破棄した v12 / v13 だけ）
        for name in ["estimator_v10", "estimator_v14"] {
            assert_eq!(
                effective_think_budget_ms(name, &cand),
                Some(2000),
                "{name} は候補専用の名前を読まない"
            );
        }
        // 共通の名前は estimator のどの版も読む（v15 以降は env を読まないので既定のまま）
        for (_, name, _) in SOURCES {
            let want = if name.starts_with("estimator_") { 555 } else { 0 };
            assert_eq!(effective_think_budget_ms(name, &common), Some(want), "{name}");
        }
        // 凍結版でない名前は None
        assert!(effective_think_budget_ms("estimator", &common).is_none());
        assert!(effective_think_budget_ms("heuristic", &common).is_none());
    }

    /// v6〜v14 は env を読む「既知の負債」。一覧が取れることを担保する
    /// （checkpoint arena / arena の実行前検査がこれを使う）。
    #[test]
    fn 既存凍結版が読むenvを機械的に列挙できる() {
        // env を読む「既知の負債」は estimator の v6〜v14 だけ（v15 以降は hermetic）
        assert!(
            SOURCES
                .iter()
                .filter(|(v, _, _)| *v >= HERMETIC_FROM)
                .all(|(_, name, _)| env_keys_in_source(name).is_empty())
        );
        let v14 = env_keys_in_source("estimator_v14");
        assert!(v14.contains(&"TSUITATE_HAND_ASSET_W".to_string()), "{v14:?}");
        assert!(v14.contains(&"TSUITATE_THINK_BUDGET_MS".to_string()), "{v14:?}");
        // 共有モジュール経由（定跡）はファイル内には出ない
        assert!(!v14.contains(&"TSUITATE_JOSEKI".to_string()));
        assert!(env_keys_in_source("estimator_v10").len() < v14.len());
    }

    /// 方策ネットの凍結版 `rl_vN`・`rl_<系列>_vN` は元の重み（`rl_policy:models/<名前>.bin`）と
    /// 方策ネットの凍結版の**形式**の鍵: 凍結ファイルから版ごとに違う部分（コメント・版名・型名・重みの
    /// sha256）を除いた残りと、重みファイルの大きさ（ネットの大きさは重みの側で決まる）。
    /// 同じ鍵の版は、推論・エンコーダ・行動マスク・定跡の強制のコードが文字どおり同じで、違うのは重みの
    /// 値だけ。除き損ねると鍵が細かく割れるだけ（検査が増える側）なので、検査の漏れにはならない
    fn rl_format_key(name: &str, src: &str) -> String {
        let camel: String = name
            .split('_')
            .map(|part| {
                let mut chars = part.chars();
                chars.next().map(|c| c.to_ascii_uppercase().to_string() + chars.as_str()).unwrap_or_default()
            })
            .collect();
        let code: Vec<&str> = src
            .lines()
            .filter(|line| !line.trim_start().starts_with("//") && !line.contains("WEIGHTS_SHA256"))
            .collect();
        let weights = std::fs::metadata(format!("{}/models/{name}.bin", env!("CARGO_MANIFEST_DIR")))
            .map(|m| m.len())
            .expect("重みファイルが無い");
        format!("{weights}\n{}", code.join("\n").replace(name, "@").replace(&camel, "@"))
    }

    /// 同一性テストで検査する rl_ 版。`all` でなければ**形式ごとに最新の1版**（`SOURCES` は凍結の順）。
    /// 凍結ファイルと重みは凍結後に変わらないので、このテストが落ちるのは ①凍結した版の固定コピーが
    /// 元の重みと食い違う ②現行の `rl::` が古い形式を再現できなくなった、の2つだけ。①は新しい版が
    /// その形式の最新として必ず選ばれ、②は同じ形式の版が全部一緒に落ちるので1版で足りる
    /// （全版を直列に回すと 75 版で CI が 8〜10分かかり、20分の制限を超えるようになった。2026-11-29）
    fn rl_identity_targets(all: bool) -> Vec<(&'static str, &'static str)> {
        let rl: Vec<(&str, &str)> = SOURCES
            .iter()
            .map(|(_, name, src)| (*name, *src))
            .filter(|(name, _)| name.starts_with("rl_"))
            .collect();
        if all {
            return rl;
        }
        let keys: Vec<String> = rl.iter().map(|(name, src)| rl_format_key(name, src)).collect();
        rl.iter()
            .enumerate()
            .filter(|(i, _)| !keys[i + 1..].contains(&keys[*i]))
            .map(|(_, v)| *v)
            .collect()
    }

    #[test]
    fn rl同一性テストの対象は形式ごとの最新を含む() {
        let targets: Vec<&str> = rl_identity_targets(false).iter().map(|(n, _)| *n).collect();
        let all = rl_identity_targets(true);
        // いちばん新しい版は必ず入る（凍結した版が検査されることの担保）
        assert!(targets.contains(&all.last().unwrap().0), "最新の版が対象に無い: {targets:?}");
        // 重みだけが違う版は1つにまとまる（鍵が割れると CI の時間が元に戻る）
        let key = |name: &str| {
            let (n, src) = all.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("{name} が無い"));
            rl_format_key(n, src)
        };
        assert_eq!(key("rl_v29"), key("rl_v30"));
        assert_eq!(key("rl_scratch6_v1"), key("rl_scratch6_v2"));
        assert!(!targets.contains(&"rl_scratch6_v1"), "同じ形式の古い版が残っている: {targets:?}");
        // 形式が違う版は分かれる（入力・行動マスク・定跡の内蔵・ネットの大きさ）
        assert_ne!(key("rl_v29"), key("rl_scratch6_v2"));
        assert_ne!(key("rl_scratch6_v2"), key("rl_scratch6w_v2"));
        assert_ne!(key("rl_scratch5_v2"), key("rl_scratch5free_v1"));
        assert!(targets.len() * 2 < all.len(), "対象が多すぎる（{} / {}）: {targets:?}", targets.len(), all.len());
    }

    /// 定跡を内蔵した凍結版（凍結ファイルに `pub mod forced` を持つ版）は、どれも
    /// `strategy::make_without_builtin_opening` で定跡を外せる（webhook 版のついたてランダム対応）
    #[test]
    fn 定跡を外せる版は定跡を内蔵した凍結版の全量と一致する() {
        let mut builtin: Vec<&str> =
            SOURCES.iter().filter(|(_, _, src)| src.contains("pub mod forced")).map(|(_, n, _)| *n).collect();
        let mut listed = crate::strategy::BUILTIN_OPENING_VERSIONS.to_vec();
        builtin.sort();
        listed.sort();
        assert_eq!(builtin, listed, "定跡を内蔵した凍結版を足したら strategy::make_without_builtin_opening にも足す");
    }

    /// 方策ネットの凍結版はどれも重みのファイル名と sha256 をテンプレートの形で持つ（`check_weights` が引く）
    #[test]
    fn rl凍結版は重みの場所と_sha256_を持つ() {
        for (_, name, src) in SOURCES.iter().filter(|(_, n, _)| n.starts_with("rl_")) {
            let (file, sha) = weights_entry(src).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(file, format!("{name}.bin"), "{name}");
            assert_eq!(sha.len(), 64, "{name}");
            assert!(std::path::Path::new(&format!("{}/models/{file}", env!("CARGO_MANIFEST_DIR"))).exists(), "{name}");
        }
    }

    #[test]
    fn 起動時の重みの検査は戦略名に含まれる版を見る() {
        assert!(check_weights("rl_v15").is_ok());
        assert!(check_weights("open:book:rl_v15").is_ok());
        // 方策ネットの凍結版を使わない戦略は何も読まない
        assert!(check_weights("estimator_v14").is_ok());
        assert!(check_weights("rl_policy:models/rl_v15.bin").is_ok());
    }

    #[cfg(not(feature = "embed-weights"))]
    #[test]
    fn 重みが読めないときと違うときは理由を返す() {
        let missing = try_read_weights("no_such_weights.bin", "00").unwrap_err();
        assert!(missing.contains("読めない"), "{missing}");
        let wrong = try_read_weights("rl_v15.bin", &"0".repeat(64)).unwrap_err();
        assert!(wrong.contains("凍結時点と違う"), "{wrong}");
    }

    /// **同じ seed なら同じ手を指す**（既定は形式ごとに最新の1版 = `rl_identity_targets`。
    /// `FROZEN_IDENTITY_ALL=1` で `SOURCES` の rl_ 版を全部検査する = `rl::` の推論まわりを大きく触ったとき用。
    /// CI では test.yml を手動起動して `full_identity` を付ける）。
    /// 序盤の定跡を内蔵した版（`rl_scratch_v1` から）は、元の重みを同じ定跡（`models/<名前>.openings.json`）の
    /// 同じ seed の予定で包んだもの（= `open:book:rl_policy:<重み>` と同じ作り）と比べる。
    /// 審判で数局を進め、手番ごとに両者へ同じ入力を渡して一手ずつ突き合わせる
    /// （arena 100局の 50%±10 より強い同一性の担保）。debug の推論は1回 約0.1秒と重い
    /// （1版3局で約4分）ので release 専用で、CI は test.yml の release ステップで回す
    #[test]
    #[cfg_attr(debug_assertions, ignore = "release 専用（debug では推論が重い）")]
    fn rl凍結版は元の重みと同じ手を指す() {
        use crate::protocol::Color;
        use crate::referee::{Referee, StepResult};
        use crate::strategy::Strategy;
        let all = std::env::var("FROZEN_IDENTITY_ALL").is_ok_and(|v| v == "1");
        let rl_versions = rl_identity_targets(all);
        assert!(!rl_versions.is_empty(), "検査する rl_ 版が無い");
        eprintln!(
            "同一性を検査する版（{}）: {}",
            if all { "全版" } else { "形式ごとの最新" },
            rl_versions.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(" ")
        );
        let check = |version: &str, src: &str| {
            let path = format!("{}/models/{version}.bin", env!("CARGO_MANIFEST_DIR"));
            // 凍結時点と同じマスクで比較する。定数のない版は基本マスクを使う。
            let mask_version = src.lines().find_map(|line| {
                line.trim()
                    .strip_prefix("pub const MASK_VERSION: u32 = ")
                    .and_then(|value| value.strip_suffix(';'))
                    .map(|value| value.parse::<u32>().expect("凍結版のマスクの版"))
            }).unwrap_or(1);
            let prefix = if mask_version == 1 {
                crate::rl::policy::PREFIX_BASIC
            } else {
                crate::rl::policy::PREFIX_SAMPLE
            };
            let name = format!("{prefix}{path}");
            // 序盤の定跡を内蔵した版: 埋め込んだ定跡の固定コピーを読み、元の重みを同じ予定で包む
            let book = src.contains("pub mod forced").then(|| {
                let json = std::fs::read_to_string(format!("{}/models/{version}.openings.json", env!("CARGO_MANIFEST_DIR")))
                    .expect("定跡の固定コピーが無い");
                crate::rl::forced::book_from_json(&json, 1.0, None, crate::rl::forced::ForcedSides::Both).unwrap()
            });
            let make_orig = |seed: u64| -> Box<dyn Strategy> {
                let policy = crate::rl::policy::RlPolicy::from_name(&name, Some(seed)).unwrap()
                    .with_mask_version(mask_version);
                let inner: Box<dyn Strategy> = Box::new(policy);
                match &book {
                    Some(b) => Box::new(crate::rl::forced::ForcedOpening::new(
                        inner,
                        crate::rl::forced::book_plan(b, seed).unwrap(),
                    )),
                    None => inner,
                }
            };
            // 突き合わせた試行数は3局の合計で見る（1局だけ反則負けや早い詰みで短く終わるのは正当。
            // rl_deduce_v7 の局 0 は 20 試行で終わった）。3局で 60 試行に届かなければ局を足す
            // （rl_mmdopen_v7 は3局がどれも早く終わり、ちょうど 60 試行だった。手は全部一致）
            let mut total = 0;
            let mut game = 0u64;
            while game < 3 || (total <= 60 && game < 10) {
                let mut frozen = [
                    crate::strategy::make_seeded(version, game).unwrap(),
                    crate::strategy::make_seeded(version, game + 100).unwrap(),
                ];
                let mut orig = [make_orig(game), make_orig(game + 100)];
                let mut referee = Referee::new();
                let mut steps = 0;
                while referee.ended().is_none() && steps < 400 {
                    let c = referee.to_move();
                    let i = if c == Color::Sente { 0 } else { 1 };
                    let view = referee.view(c, [300_000, 300_000], 0);
                    let a = frozen[i].choose(&view, referee.log(c), referee.foul_tried(c));
                    let b = orig[i].choose(&view, referee.log(c), referee.foul_tried(c));
                    assert_eq!(a, b, "{version} 局 {game} の {steps} 試行目で食い違った");
                    let Some(usi) = a else { break };
                    if let StepResult::Ended { .. } = referee.step(&usi, 10) {
                        break;
                    }
                    steps += 1;
                }
                total += steps;
                game += 1;
            }
            assert!(total > 60, "{version} の {game} 局が短すぎる（計 {total} 試行）");
        };
        // 版どうしは独立なのでコア数のスレッドで分けて回す（食い違いの報告には版名が入る）
        let next = std::sync::atomic::AtomicUsize::new(0);
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rl_versions.len());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((version, src)) = rl_versions.get(i) else { break };
                    check(version, src);
                });
            }
        });
    }
}
