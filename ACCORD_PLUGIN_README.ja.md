# `accord-engine-strata`

[English version (ACCORD_PLUGIN_README.md)](ACCORD_PLUGIN_README.md)

`accord-engine-strata` は、CUDA および HIP バックエンド上で動作する [`Accord`](https://github.com/X8Z-poker/Accord)（`ACRD 0.6.0`、C-ABI v4）向けの MIT ライセンス別プロセス推論エンジンプラグインです。上流の [`Niko1221/Strata`](https://github.com/Niko1221/Strata)（`v0.2.32`、engine `0.1.81`）をベースにしています。

- Stage PP ホストおよびワーカー: `head`、`stage`、`tail` の各パイプラインロールを実行します。ネイティブの `DFlash2` および `MTP` 投機ドラフトを伴う同一プロセス `--head-output` にも対応します。
- Expert Fabric ホスト: `ACRD`（`op = 24..=27`）経由で最大 3 台のリモートワーカー（`accord-engine-llamacpp --accord-expert-worker` など）へ MoE エキスパートをオフロードします。このバイナリ自身には `--accord-expert-worker` モードはありません。
- ゼロコピーのネイティブパック自動準備 (`auto_pack`): GGUF ファイルからルーティング対象エキスパートをディスク上に複製せずに Strata ネイティブパックを準備します。

上流との差分範囲と同期手順については [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) を参照してください。

バイナリを `accord` に登録します（または `accord` と同じディレクトリに配置します）。

```bash
accord plugin add /path/to/accord-engine-strata
accord plugin ls
```

> **免責事項**: このフォークに含まれる Accord アダプタおよびフックコードは AI コーディングエージェントを用いて作成されており、人間による全行レビューや第三者によるセキュリティ監査を受けていません。
> 動作確認はメンテナ個人の所有ハードウェア環境でのみ行っています。
> 本ソフトウェアは MIT License のもとで**現状有姿**（AS IS）で提供され、いかなる保証、責任負担、継続的な保守の約束も伴いません。

---

## 1. 実行モード・引数の渡し方・`auto_pack` <a id="execution-modes"></a>

### 1.1 実行モードとメタフラグ <a id="meta-flags"></a>

メタフラグ（`--accord-capabilities`、`--accord-probe`、`--help`、`-h`）は必ず **`--` より前**に指定します。`--` より前に指定された場合、出力を書き出して即座に終了コード `0` で終了します。

| 起動形式 | 出力と動作 |
|---|---|
| `--accord-capabilities` | 機能マニフェスト JSON を `stdout` に出力します（`protocol: "acrd-0.6"`、`backends: ["cuda"]` または `["hip"]`、`multi_device_backends` は CUDA ビルド時 `["cuda"]` / HIP ビルド時 `[]`、`roles: ["head", "stage", "tail"]`、`architectures: ["qwen4exp"]`、`drafters: ["dflash2", "mtp", "none"]`、`modalities: ["text"]`、`virtual_slice: true`、`head_output: true`、`max_verify_rows: 8`）。 |
| `--accord-probe` | `schema_version: 1` のハードウェア診断 JSON（OS ページサイズ、CPU 命令フラグ、および CUDA・HIP ビルド時の GPU 総 VRAM と空き VRAM・推定帯域・UUID・PCI バス ID）を `stdout` に出力します。 |
| `--help`, `-h` | CLI の使い方一覧を `stderr` に出力します（引数なしで起動した場合も同様です）。 |
| `[accord-worker] <outer options...> [-- <engine_args...>]` | 認証付き `ACRD 0.6.0` TCP ステージワーカーとして起動します（`ACCORD_REMOTE_EXPERTS` または `STRATA_REMOTE_EXPERTS` 設定時は Expert Fabric ホストも兼ねます）。先頭の `accord-worker` は省略可能です。 |

### 1.2 外側フラグと `-- <engine_args...>` の優先順位 <a id="argument-precedence"></a>

`--` の前後ともに、`--flag VALUE` と `--flag=VALUE` の両形式を受け付けます。

- `--` より前（外側フラグ）: `accord up` が自動生成する引数（または単体テスト時の手動引数）です。将来の `accord` との前方互換性を保つため、`--` より前の未知フラグは警告を出して無視します。
- `--` より後（`engine_args`）: ユーザー指定の調整用引数です。`accord` 側で `cluster.toml [local]` -> ワーカー側 `local.toml` -> `cluster.toml [islands.<id>]` -> `accord up -- <ARGS>` の順に連結され、左から右への**後勝ち**（last-wins）で適用されます。`--` 以降の未知フラグは即座にエラー終了します。外側フラグを上書きした場合は起動時に `[accord-wrapper:strata] override: <field> (accord=<old> -> engine_args=<new>)` を出力します。
- `--` 以降で禁止される境界フラグ: 次の Accord 管理境界フラグを `--` より後に渡すとエラーで拒否されます: `--listen`、`--bind`、`--worker-id`、`--island`、`--edge-kind`、`--allowed-initiator-id`、`--allowed-initiator-roles`、`--secret-file`、`--stage-id`、`--role`、`--first-layer`、`--end-layer`、`--head-output`、`--model`、`--slice`、`--manifest-id`、`--slice-sha256`、`--virtual-slice`、`--plan-epoch`、`--wire-quant`、`--tap-layers`、`--draft-sha256`、`--devices`、`--device-vram-budgets`、`--device-splits`。さらに `--vram-budget-bytes`、`--spill-budget-bytes`、`--backend` は `--` より前でのみ有効であり、逆に別名の `--gpu` と `--cpu-threads` は `--` より後でのみ有効です。

### 1.3 ネイティブパックの自動解決 (`auto_pack`) <a id="auto-pack"></a>

`--pack <DIR>` を省略すると、`accord-engine-strata` は次の優先順位で決定される `cache_root` 配下にフィンガープリント付きの Strata ネイティブパックを自動解決または生成します。

1. `--cache-root <DIR>`
2. `STRATA_PACK_CACHE_DIR`
3. `<ACCORD_CACHE_DIR>/strata_packs`
4. OS 標準のユーザーキャッシュ（Windows は `%LOCALAPPDATA%\Accord\strata_packs`、Linux および macOS は `$XDG_CACHE_HOME/accord/strata_packs` または `~/.cache/accord/strata_packs`）
5. `<model_parent>/.strata_pack_cache`（親ディレクトリがない場合は `.strata_pack_cache`）

環境変数でキャッシュ先を変える場合は、`STRATA_PACK_CACHE` ではなく必ず `STRATA_PACK_CACHE_DIR` を設定してください。CLI 側の `cache_root` 解決で常に上記のいずれかが先に選ばれるため、下位の `STRATA_PACK_CACHE` フォールバックは通常起動では参照されません。

`auto_pack` はルーティング対象エキスパートをゼロコピーで索引化します（`native_experts.txt` が元の GGUF シャード内のバイトオフセットを直接参照するため、エキスパート重みのディスク複製は 0 B です）。あわせて分割 PLE シャードの検出、GGUF 版 `DFlash2` ドラフトモデルの `dflash2_<fp>.df2p` への変換、内蔵または外部 GGUF MTP 層の `mtp_rt_<fp>/` への展開（`NVFP4` 重みがネイティブ MTP カーネル非対応の場合は自動で `Q4_0` へフォールバック）、および `draft_vocab.bin` の探索を行います。

---

## 2. CLI オプション一覧 <a id="cli-options"></a>

### 2.1 調整用エンジンオプション（`--` 以降 / `engine_args` で指定可能） <a id="tunable-options"></a>

この節のオプションはすべて `--` より後で指定できます（`--` より後専用の `--gpu` と `--cpu-threads` を除き、`--` より前でも受け付けます）。

#### GPU・スレッド・メモリ予算 <a id="cli-gpu-memory"></a>

| オプション | 既定値 | 有効値と備考 |
|---|---|---|
| `--gpu-device <N>`, `--device <N>`, `--gpu <N>` | `0` | `0..255`。単一 GPU 実行時の GPU 番号を選択します。`--gpu` は `--` 以降専用です。`--devices` で 2 枚以上の GPU が指定されている場合、`--` 以降での上書きは拒否されます。 |
| `--vram-margin <MiB>`, `--vram-margin-mb <MiB>`, `--vram-reserve-mib <MiB>` | `1728.0` | `>= 0.0`。OS や画面描画ドライバ用に残す空き VRAM 量です（Windows 11 WDDM 環境では `1728` MiB 以上を推奨します）。単一 GPU で外側の `--vram-budget-bytes` がある場合、予算内に収まるよう実効マージンが引き上げられます。 |
| `--ram-keep-gib <GiB>`, `--ram-keep-mib <MiB>` | `12.0` GiB | `>= 0.0`。ホスト固定 RAM エキスパートキャッシュの自動算出時にシステムへ残す空き RAM 量です（`--ram-keep-mib` は `1024` で割って GiB 換算します）。内部計算では `0` 指定時に `8.0 GiB` の安全枠が適用され、`> 0` 指定時も最低 `4.0 GiB` の下限が適用されます。 |
| `--resident-budget-gib <GiB>` | `-1.0` (自動) | `>= -1.0`。常駐 MoE エキスパート用のホスト RAM 予算を明示指定します。`-1.0` は空き RAM から `--ram-keep-gib` を引いて自動決定します。`0.0` は `--ssd-experts` を有効化し、`--memory-cap-bytes` を解除します。 |
| `--ram-budget-bytes <BYTES>`, `--memory-cap-bytes <BYTES>` | 未指定 | `>= 0` (`uint64`)。バイト単位のホスト RAM エキスパート上限です。`0` は `--ssd-experts`（`resident_budget_gib = 0.0`）を有効化します。`> 0` の場合、`--` より前では `--resident-budget-gib` が負のときにのみ適用され、`--` より後では後勝ち（last-wins）で上書きします（`--threads` や `--ram-keep-mib` も `--` 以降では範囲/小数指定を含め後勝ちで上書きします）。 |
| `--ssd-experts` | `false` | `resident_budget_gib = 0.0` に設定し、ホスト RAM キャッシュを確保せず非 VRAM エキスパートをディスク（またはリモート EP ワーカー）で処理します。 |
| `--mmap-experts`, `--no-mmap-experts` | `true` | 互換維持のため受け付けるトグルです。実際の非バッファファイル I/O と GGUF マッピング保持は `STRATA_UNBUFFERED_LOAD` と `STRATA_KEEP_MAPPING` で制御します。 |
| `--threads <N>` | `0` (自動) | `0..1024`。CPU ワーカースレッド数です。`0` は物理コア数を自動検出しスレッド固定を行います。 |
| `--cpu-cores <SPEC>`, `--cpu-threads <SPEC>` | 未設定 | 個数 `1..1024` または範囲 CSV（例: `0-7,16-19`）。OS の CPU アフィニティマスクではなく合計スレッド数（`--threads`）へ変換されます。`--cpu-threads` は `--` 以降専用です。 |

#### コンテキスト・チャンク分割・QSA KV キャッシュ <a id="cli-context-kv"></a>

| オプション | 既定値 | 有効値と備考 |
|---|---|---|
| `--max-context <TOKENS>`, `--ctx <TOKENS>` | `16384` | `64..16777216` (`2^24`)。最大コンテキスト長です（実行時の下限は `256`）。 |
| `--max-chunk <TOKENS>` | `8192` | `1..1048576` (`2^20`)。1 回の forward チャンクで処理する最大 prefill トークン数です。実行時に `[256, 8192]`（マルチ GPU と `DFlash2` の併用時は `2048`）へクランプされます。 |
| `--max-window <ROWS>` | `8` | `1..64`。投機検証バッチの最大トークン窓サイズです（実行時は現在 `8` にクランプされ、`--accord-capabilities` も `max_verify_rows = 8` を返します）。 |
| `--kv <FMT>`, `--kv-cache <FMT>` | `int8`（`auto` は `int8` に解決） | `auto`、`int8`、`q8`、`q8_0`（いずれも `int8` に解決）、`fp16`（`f16`）、`k8v4`、`q4`（`q4_0`）、および `STRATA_KV_FP8` 有効ビルド時の `fp8`。QSA KV キャッシュ形式を選択します。 |
| `--kv-resident <TOKENS>` | `0` | `>= 0`。VRAM 常駐 KV トークン数の上限を指定し、古いトークンをホストメモリへ退避します（`0` は全 KV を VRAM に保持します）。`--kv-grow` とは排他です。 |
| `--kv-grow`, `--no-kv-grow` | `false` | 単一 GPU の CUDA VMM Elastic KV によるオンデマンド KV 拡張を有効化します。環境変数 `STRATA_KV_GROW` が設定されている場合はそちらが優先されます。 |
| `--io-timeout-secs <SECS>` | `600` | `0..86400`。`ACRD` ステージ TCP ソケットの送受信タイムアウト秒数です（`0` は既定値（600 秒））。 |

#### 投機ドラフト (`DFlash2` / `MTP`)・パック経路・EOS 制御 <a id="cli-drafting-pack"></a>

| オプション | 既定値 | 有効値と備考 |
|---|---|---|
| `--drafter <MODE>` | `auto` | `auto`、`dflash2`、`mtp`、`none`、`off`。GPU 投機ドラフタを選択します。無効化（`none` / `off`）時、またはネイティブの `DFlash2` / `MTP` ドラフタが未ロードのときは、`eff_max_draft = 0` により `eff_room = 1` となるため CPU `SuffixDrafter`（`STRATA_SUFFIX_DRAFT`）も動作しません。 |
| `--draft-model <PATH>`, `--dflash2 <PATH>` | 自動 | `DFlash2`（`.df2p` または `.gguf`）または外部 MTP `.gguf` の明示パスです。`--dflash2` は `--drafter mtp` と併用できません。 |
| `--draft-vocab <PATH>`, `--mtp-draft-vocab <PATH>` | 自動 | 縮小語彙 MTP ヘッド用の `draft_vocab.bin` パスを明示指定します。 |
| `--no-dflash2` | `false` | `DFlash2` による GPU ドラフトを無効化します。 |
| `--no-draft` | `false` | `DFlash2` と `MTP` の両 GPU ドラフトを無効化します（`eff_max_draft = 0` により `eff_room = 1` となるため、CPU `SuffixDrafter` も動作しません）。 |
| `--mtp <DIR>` | 自動 | 展開済み MTP ランタイムディレクトリ（`mtp_rt_*`）を指定します。`--drafter dflash2`、および `--drafter auto` 時の `--draft-model` とは併用できません。 |
| `--mtp-q4 <MODE>` | `none` | `none`、`proj`、`head`、`all`。ロード時に MTP の射影重み・ヘッド重みを `Q4_0` 量子化します。`--mtp <DIR>` を省略して自動抽出 MTP を使う場合は `--drafter mtp` の明示が必要です。 |
| `--mtp-max-t <N>` | `0` (自動) | `0` または `2..8`。MTP の投機ドラフト長の上限です（`0` はエンジン既定値）。`--mtp <DIR>` 省略時は同様に `--drafter mtp` の明示が必要です。 |
| `--max-drafts <N>` | `7` | `0..63`。1 ステップあたりの最大 GPU ドラフトトークン数です。`0` を指定すると投機ドラフト（`DFlash2`・`MTP`、および `eff_room = 1` 化により CPU `SuffixDrafter`）が無効になります。 |
| `--dflash-block <N>` | 未設定 | `1..64`。`--max-drafts` が未指定のときに `max_drafts = clamp(N - 1, 1, 7)` を設定します。 |
| `--draft-conf <FLOAT>` | `0.70` | `0.0..1.0`。`DFlash2` のドラフト採用信頼度しきい値です。`STRATA_DRAFT_CONF` より優先されます（`DFlash2` 専用）。 |
| `--draft-tap <MODE>` | `auto` | `auto`、`output`、`block-input`（`block_input`、`block`）。`DFlash2` 用の隠れ状態タップ取得位置を指定します。 |
| `--pack <DIR>` | 自動 | 既存の Strata ネイティブパックディレクトリを使用し、`auto_pack` をスキップします。 |
| `--ple-gguf <PATH>` | 自動 | 分割 PLE GGUF シャードのパスを明示指定します。 |
| `--cache-root <DIR>` | 自動 | `auto_pack` キャッシュ出力先ルートディレクトリを最優先で指定します。 |
| `--stop-eos`, `--no-stop-eos`, `--eos-ids <CSV>` | `--stop-eos` | EOS トークンでの停止を制御します。`--eos-ids` は追加の整数トークン ID を登録し `--stop-eos` を有効にします。 |
| `--trace-stage`, `--trace-stage-log <PATH>` | `false` / 未設定 | `accord up` のステージトレース互換用に受け付ける no-op フラグです。 |

### 2.2 Accord 管理の外側フラグ（`--` より前のみ） <a id="outer-flags"></a>

これらのフラグは `ACRD` セッション構成、層スライス、および認証境界を定義します。`accord up` が管理し、`--` より後に渡すとエラーで拒否されます。

| 外側フラグ | 既定値 | 役割と制約 |
|---|---|---|
| `--listen <ADDR>`, `--bind <ADDR>` | `127.0.0.1:30552` | ステージ TCP 待受アドレス（`HOST:PORT` または `tcp://HOST:PORT`）。 |
| `--worker-id <ID>`, `--island <ID>` | `strata.stage_0` | 応答側ピア ID（`--worker-id` が `--island` より優先されます）。 |
| `--allowed-initiator-id <ID>` | 未設定 | `ACRD` TCP 接続を特定の開始側ピア ID のみに制限します。 |
| `--secret-file <PATH>` | 未設定 | ステージ認証用の 32 バイト（64 文字 hex）HMAC 共有鍵ファイルパス。 |
| `--edge-kind <STR>`, `--allowed-initiator-roles <CSV>` | 未設定 | `accord up` が付与する接続メタデータ用外側フラグです。 |
| `--stage-id <N>` | `0` | `0..65535`。パイプラインステージ番号です。 |
| `--role <head\|stage\|tail>` | 自動（層範囲から `HEAD` / `STAGE` / `TAIL` を決定） | パイプラインロールです。`HeadOutput` 構成で最終層 `[LO..total_layers)` を担当する下流ワーカーへ `--role stage` を渡すと、出力ヘッド・ドラフタ・トークナイザの重複ロードを抑止します。 |
| `--head-output` | `false` | ステージ 0 で同一プロセス `HeadOutput` を有効化します（`--first-layer 0`、`end_layer < total_layers`、`--role head` が必須）。ステージ 0 が埋め込み・LM ヘッド・ネイティブ `DFlash2`/`MTP` ドラフトを担当します。 |
| `--model <PATH>`, `--slice <PATH>` | 必須 | 入力 `.gguf` モデルファイル（分割 GGUF の場合は先頭シャード）のパス。`--pack` 指定時も必須です。 |
| `--first-layer <LO>`, `--end-layer <HI>` | `0` / `n_layers` | このワーカーが担当する半開区間の層スライス `[LO..HI)`（`0 <= LO < HI <= total_layers`）。 |
| `--wire-quant <FMT>` | `q8_0` | `q8_0`（`q8`）、`bf16`、`f16`（`fp16`）、`f32`（`fp32`）。ステージ間通信の量子化形式です。 |
| `--tap-layers <CSV>` | 未設定 | 非出力ステージがワイヤ経由でエクスポートする隠れ状態タップ層番号の符号なし整数 CSV。 |
| `--plan-epoch <U64>` | `1` | `ACRD` ハンドシェイク時に照合する単調増加の実行プランエポック番号。 |
| `--manifest-id <HEX64>` | ゼロ埋め | 64 文字 hex の SHA-256 マニフェスト識別子。 |
| `--slice-sha256 <HEX64\|virtual>`, `--virtual-slice` | ゼロ埋め / `false` | 64 文字 hex のスライスダイジェスト、または仮想スライス時の `virtual` / `--virtual-slice`。 |
| `--draft-sha256 <HEX>` | 未設定 | `accord up` が渡すドラフトモデルのダイジェスト情報。 |
| `--devices <CSV>` | `[gpu_device]` | ステージ内マルチ GPU 層分割に使う重複なしの CUDA デバイス番号 CSV（`0..255`）。 |
| `--device-vram-budgets <CSV>` | 未設定 | デバイスごとの VRAM 上限バイト数 CSV。要素数は `--devices` と一致させます。 |
| `--device-splits <CSV>` | 自動 | 狭義単調増加の層分割境界 CSV（`1..4095`、`(first_layer, end_layer)` 内）。要素数は `devices.size() - 1` と一致させます。 |
| `--vram-budget-bytes <BYTES>` | `0` (未設定) | `accord up` から渡される単一 GPU 用 VRAM 予算バイト数（実効 VRAM マージン下限へ変換されます）。 |
| `--spill-budget-bytes <BYTES>` | `0` (未設定) | 起動時の `ResourceBox` ログに記録されるホストスピル予算メタデータ。 |
| `--backend <NAME>` | ビルド対象に依存 | `accord up` が渡す外側バックエンド名（`cuda` または `hip`）。 |

---

## 3. 環境変数リファレンス <a id="environment-variables"></a>

### 3.1 Accord および Expert Fabric 関連変数 (`ACCORD_*` / `STRATA_REMOTE_*`) <a id="env-accord-ep"></a>

| 環境変数 | 既定値 | 有効値と動作 |
|---|---|---|
| `ACCORD_REMOTE_EXPERTS` (フォールバック: `STRATA_REMOTE_EXPERTS`) | 未設定 | `ACRD` Expert Fabric ワーカー（`accord-engine-llamacpp --accord-expert-worker` など）が稼働する **1〜3 個**の `host:port` CSV。担当ステージがすべて VRAM に収まる場合は、接続を行わずに自動で無効化されます。 |
| `ACCORD_REMOTE_EXPERTS_SECRET` (フォールバック: `STRATA_REMOTE_EXPERTS_SECRET`) | 未設定 | Expert Fabric クライアント接続用の 64 文字 hex HMAC 共有鍵。再接続無効（`0`）時は接続確立直後に、有効時はクローズ時にメモリ上からゼロ消去されます。 |
| `ACCORD_REMOTE_EXPERTS_SECRET_FILE` (フォールバック: `STRATA_REMOTE_EXPERTS_SECRET_FILE`) | 未設定 | **1 行**（全ワーカー共通鍵）または **`N` 行**（`ACCORD_REMOTE_EXPERTS` の台数順）の 64 文字 hex 鍵ファイルパス。`host_keystore.json` は自動参照しません。 |
| `ACCORD_REMOTE_EXPERTS_QUANT` (フォールバック: `STRATA_REMOTE_EXPERTS_QUANT`) | `q8_0` | `q8_0`、`bf16`、`f16`、`f32`。Expert Fabric `ExpertLoad` / `ExpertEval` RPC（`op = 26..=27`）のワイヤ量子化形式。 |
| `ACCORD_REMOTE_EXPERTS_MAX_GIB` (フォールバック: `STRATA_REMOTE_EXPERTS_MAX_GIB`) | 未設定 (自動) | 非負浮動小数の GiB 上限、またはワーカー数と一致する `N` 要素 CSV。未設定/空は各ワーカーが通知する `max_ram_bytes` を使用し、`0` はリモートオフロードを無効化します（鍵ファイルの行番号ずれを防ぐため、位置ベース鍵解決の後に適用されます）。負数はエラーになります。 |
| `ACCORD_REMOTE_EXPERTS_TIMEOUT_S` (フォールバック: `STRATA_REMOTE_EXPERTS_TIMEOUT_S`) | `0` (`300` 秒) | Expert Fabric RPC のソケット I/O タイムアウト秒数（`0` は `accord-wire-c` 既定の `300` 秒）。 |
| `ACCORD_REMOTE_EXPERTS_RECONNECT_MAX` | `3` | 非負整数（`0..10` にクランプ）。トランスポート切断（`-3`）時のみ行う有界再接続回数（`100` / `300` / `1000` ms バックオフ、チャンク層ごとに上限）。`0` は即座に fail-closed とし、リモート prefill は欠損エキスパート 0 件時のみ復帰します。 |
| `ACCORD_EDGE_SECRET_FILE` | 未設定 | `--secret-file` 省略時に `accord-wire-c` がステージサーバー認証用として読むフォールバック鍵ファイル。 |
| `ACCORD_CLUSTER_SECRET` | 未設定 | 鍵ファイル未指定時に `accord-wire-c` が参照するフォールバック 64 文字 hex 共有鍵。 |
| `ACCORD_CACHE_DIR` | 未設定 | Accord 共通キャッシュルート。`--cache-root` と `STRATA_PACK_CACHE_DIR` が未設定のとき `<ACCORD_CACHE_DIR>/strata_packs` が使われます。 |
| `STRATA_REMOTE_EXPERTS_MODE` | `cold_tail` | `cold_tail`（低頻度テール側エキスパートをリモートへ配置）または `warm_split`（非 VRAM エキスパートをホスト RAM とリモートへ交互分散）。 |
| `STRATA_REMOTE_PREFILL` | `0` | `0` または `1`。`1` のときプロンプト prefill 中もサブチャンク単位でリモート常駐エキスパートへオフロードします。 |
| `STRATA_REMOTE_PREFILL_CHUNK` | `512` | リモート prefill のバッチトークン数。`[32, min(1024, worker_max_batch_tokens)]` にクランプされます。 |
| `STRATA_REMOTE_PARALLEL_LAYERS` | 未設定 (`off`) | `off`、`auto`、または `1..64`。複数層にわたってリモート RPC を非同期発行し通信遅延を隠蔽します。**`STRATA_REMOTE_DENSE_FROM_TIER` より優先されます。** |
| `STRATA_REMOTE_DENSE_FROM_TIER` | `-1` (無効) | `-1` または `0..64`。並列リモート発行の旧ティアしきい値です。`STRATA_REMOTE_PARALLEL_LAYERS` 設定時は無視されます。 |
| `STRATA_REMOTE_TURN_SWAP` | `0` (無効) | `0..65536`。ターン間でホスト RAM とリモートワーカー間のエキスパートを入れ替える最大ペア数。`> 0` かつ `STRATA_RAM_ADAPT` 未設定時は実効 `STRATA_RAM_ADAPT` を自動で `0` に固定します。 |
| `STRATA_REMOTE_TURN_SWAP_RATIO` | `1.25` | `>= 1.0` の浮動小数点数。`STRATA_REMOTE_TURN_SWAP` がリモート側エキスパートをホスト RAM へ昇格させる最小ヒット比率。 |
| `STRATA_REMOTE_EXPERTS_SKIP_LOAD` | `0` | `0` または `1`。事前ロード済みループバックテスト向けに `op = 26`（`ExpertLoad`）の重み転送を省略します。 |

### 3.2 メモリ階層・適応キャッシュ・KV・投機デコード関連変数 (`STRATA_*`) <a id="env-strata-engine"></a>

| 環境変数 | 既定値 | 有効値と動作 |
|---|---|---|
| `STRATA_PCIE_FAST_LINK` | `0` | `0` または `1`。ローカル実行時に高速リンク環境で PCIe GPU エキスパート転送割合を引き上げます。**リモート EP 有効時は自動抑止**され、`STRATA_PCIE_FRAC` 未設定時は `pcie_frac` が `0.35` に保たれます。 |
| `STRATA_PCIE_FRAC` | `0.35` | `0.0..1.0` の浮動小数点数。非 VRAM エキスパートのうち毎ステップ PCIe 経由で GPU へ送る割合です。**リモート EP 有効時も常に上書き適用される**ため、`cold_tail` リモート EP では絶対に `1.0` を設定しないでください。 |
| `STRATA_UNBUFFERED_LOAD` | `0` | `0` または `1`。ダイレクト（非バッファ）I/O でエキスパートを読み込みます。コールドテール転送後の GGUF ファイルマッピング自動解放は Windows 専用（`#if defined(_WIN32)`）です。**Windows 11 でリモート EP を使う場合は `1` を推奨します。** |
| `STRATA_KEEP_MAPPING` | `0` | `0` または `1`。`1` のとき実行中も GGUF のメモリマッピングを閉じずに保持します。 |
| `STRATA_NO_PIN_COMPLEMENT` | `0` | `0` または `1`。`1` のとき補完エキスパート用ホストバッファのページ固定を省略します。 |
| `STRATA_PROFILE_EMA_PATH` | 未設定 | 起動時に読み込み実行間で更新する永続 `ACRDEMA1` エキスパートルーティング EMA ヒートマップファイルのパス。 |
| `STRATA_RAM_ADAPT` | `12` (turn-swap 時は `0`) | 適応サイクルあたりの SSD からホスト RAM への最大エキスパート入れ替え数。ウォームな `STRATA_PROFILE_EMA_PATH` を使う場合は `0` にしてホスト RAM から SSD への退避を防ぎます。 |
| `STRATA_KV_GROW`, `STRATA_KV_GROW_INIT`, `STRATA_KV_GROW_STEP`, `STRATA_KV_GROW_FLOOR` | 未設定 / 自動 | 単一 GPU の CUDA VMM Elastic KV 制御（`STRATA_KV_GROW` は `--kv-grow` / `--no-kv-grow` を上書きし、`_INIT`・`_STEP`・`_FLOOR` で初期値・増分・下限を調整します）。 |
| `STRATA_PLE_IO` | `direct` | `direct` または `mmap`。層別埋め込み（PLE）テーブルのファイルアクセス方式。 |
| `STRATA_DRAFT_CONF` | `0.70` | `0.0..1.0` の浮動小数点数。`--draft-conf` 省略時の `DFlash2` 信頼度しきい値フォールバック。 |
| `STRATA_SUFFIX_DRAFT` | `3` | 整数（`0` で無効）。有効なネイティブドラフタ（`DFlash2` / `MTP`）と併用する CPU 接尾辞配列 n-gram ドラフタ（`SuffixDrafter`）を制御します。ネイティブドラフトが無効（`--drafter none`、`--no-draft`、`--max-drafts 0`）または未ロードの場合は、`eff_max_draft = 0` により `eff_room = 1` となるため `SuffixDrafter` も動作しません。 |
| `STRATA_PACK_CACHE_DIR`, `STRATA_PACK_DIR` | 未設定 | `STRATA_PACK_CACHE_DIR` は `auto_pack` キャッシュ先を指定します。`STRATA_PACK_DIR` は `auto_pack` 解決時に探索する既存パック先を指定します。 |

純粋に上流由来の調整項目や一般的なエンジンオプションは、上流の [`Niko1221/Strata`](https://github.com/Niko1221/Strata) ドキュメントを参照してください。

---

## 4. 運用上の注意点と設定例 <a id="pitfalls-and-examples"></a>

### 4.1 運用上の注意点 <a id="pitfalls"></a>

- `cold_tail` リモート EP 利用時に `STRATA_PCIE_FRAC=1.0` を設定しない: `STRATA_PCIE_FAST_LINK=1` はリモート EP 有効時に自動抑止されますが、`STRATA_PCIE_FRAC` は常に強制上書きされるため、`1.0` にすると非 VRAM 処理がすべて PCIe へ流れてリモートワーカーが使われなくなります。
- `STRATA_PACK_CACHE` ではなく `STRATA_PACK_CACHE_DIR` を使う: CLI の `cache_root` 解決が常に OS キャッシュまたは `ACCORD_CACHE_DIR` を先に選ぶため、`STRATA_PACK_CACHE` は参照されません。
- `ACCORD_REMOTE_EXPERTS_SECRET_FILE` を明示指定する: Expert Fabric ホスト機能は `host_keystore.json` を直接読み込みません。1 行（共通鍵）または `N` 行（ワーカー別鍵）の 64 文字 hex 鍵ファイルを渡してください。
- `STRATA_REMOTE_PARALLEL_LAYERS` は `STRATA_REMOTE_DENSE_FROM_TIER` より優先される: `STRATA_REMOTE_PARALLEL_LAYERS` を設定すると `STRATA_REMOTE_DENSE_FROM_TIER` は無視されます。
- Windows 11 でウォーム EMA とリモート EP を併用する際は `STRATA_UNBUFFERED_LOAD=1` と `STRATA_RAM_ADAPT=0` を使う: `STRATA_UNBUFFERED_LOAD=1` でコールドテール送信後の GGUF マップページを解放し、`STRATA_RAM_ADAPT=0` で `STRATA_PROFILE_EMA_PATH` に基づくホスト RAM 常駐エキスパートの SSD 退避を防ぎます。
- 自動抽出 MTP を調整するときは `--drafter mtp` を明示する: 既定の `--drafter auto` では `--mtp <DIR>` なしで `--mtp-q4` や `--mtp-max-t` を渡すとエラーになります。`auto_pack` による内蔵・GGUF MTP 自動抽出を使う場合は `--drafter mtp` を併記してください。
- 厳密な 1 トークン greedy 一致検証では `--drafter none`・`--no-draft`・`--max-drafts 0`（または `--max-window 1`）で投機ドラフトを無効化する: ネイティブドラフト（`DFlash2` / `MTP`）が無効または未ロードのときは `eff_max_draft = 0` により `eff_room = 1` となるため、CPU `SuffixDrafter`（`STRATA_SUFFIX_DRAFT`）も動作しません（ネイティブドラフトを有効にしたまま `SuffixDrafter` だけを止めたい場合のみ `STRATA_SUFFIX_DRAFT=0` を使います）。
- `HeadOutput` 構成で最終層を持つ下流ワーカーには `--role stage` を渡す: ステージ 0 が `--head-output` を使う場合、`[LO..total_layers)` を担当する下流ワーカーへ（`--` より前で）`--role stage` を指定し、出力ヘッド・ドラフタ・トークナイザの重複ロードを抑止してください。

### 4.2 設定例 <a id="examples"></a>

**(a) `accord up --` 経由の Stage PP エンジン調整**

```bash
accord up /srv/models/Qwen3.6-35B-A3B-Q4_0.gguf \
  -- --vram-margin 1728 --ram-keep-gib 16 --kv int8
```

**(b) Windows 11 でのウォーム EMA ルーティングプロファイル付き Expert Fabric ホスト起動**

（ワーカー側 `--accord-expert-worker` の既定ポート `30552` を使用します。別ポートを使う場合はワーカー起動時に `--listen` を揃えてください。）

```powershell
$env:ACCORD_REMOTE_EXPERTS = "192.0.2.21:30552,192.0.2.22:30552"
$env:ACCORD_REMOTE_EXPERTS_SECRET_FILE = "C:\Accord\ep_workers.secret"
$env:STRATA_UNBUFFERED_LOAD = "1"
$env:STRATA_PROFILE_EMA_PATH = "C:\Accord\qwen36_routing.ema"
$env:STRATA_RAM_ADAPT = "0"

accord up -c C:\Accord\cluster.toml -- --vram-margin 1728 --ram-keep-gib 16
```

**(c) 自動抽出された内蔵 MTP と `Q4_0` 量子化による投機ドラフト**

```bash
accord up /srv/models/Qwen3.6-35B-A3B-Q4_0.gguf \
  -- --drafter mtp --mtp-q4 all --mtp-max-t 4
```

---

<details>
<summary>ソースからのビルドと動作確認</summary>

1. [`X8Z-poker/Accord`](https://github.com/X8Z-poker/Accord) から `accord-wire-c` をビルドします。

```bash
cd /path/to/Accord
cargo build --release -p accord-wire-c
```

2. `accord-engine-strata` のリポジトリルートへ移動し、リポジトリツリーの外側にビルドディレクトリを指定して構成・ビルドします（CUDA の例）。

```bash
cd /path/to/accord-engine-strata
cmake -S engine -B /path/to/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DACCORD_STRATA_BUILD_TESTS=ON \
  -DACCORD_WIRE_C_INCLUDE_DIR=/path/to/Accord/crates/accord-wire-c/include \
  -DACCORD_WIRE_C_LIB=/path/to/Accord/target/release/libaccord_wire_c.a
cmake --build /path/to/build --target accord-engine-strata accord_strata_unit_tests accord_strata_auto_pack_test accord_strata_runtime_test accord_remote_reconnect_loopback_test -j
```

- HIP ビルド: `-DSTRATA_ENABLE_CUDA=ON` の代わりに `-DSTRATA_ENABLE_HIP=ON` を指定します。
- Windows MSVC: `ACCORD_WIRE_C_LIB` に `accord_wire_c.dll.lib` を指定し、`accord_wire_c.dll` を `accord-engine-strata.exe` と同じディレクトリに配置します。
- リモート Expert Fabric ワーカー: リモート側の CPU / GPU / DSP ノードでは `accord-engine-llamacpp` をビルドし、`accord-engine-llamacpp --accord-expert-worker` を起動します。

3. 単体テスト、ループバックテスト、およびランタイムプローブを実行します。

```bash
ctest --test-dir /path/to/build -R "accord_strata_|accord_remote_reconnect_loopback_test" --output-on-failure
cmake --build /path/to/build --target accord_turn_swap_loopback_test accord_remote_prefill_loopback_test
/path/to/build/accord_turn_swap_loopback_test /path/to/accord-engine-llamacpp
/path/to/build/accord_remote_prefill_loopback_test /path/to/accord-engine-llamacpp
/path/to/build/accord-engine-strata --accord-capabilities
/path/to/build/accord-engine-strata --accord-probe
/path/to/build/accord-engine-strata --help
```

- `accord_turn_swap_loopback_test` と `accord_remote_prefill_loopback_test` は `argv[1]`（`<path-to-accord-expert-worker>`）または `ACCORD_EXPERT_WORKER_EXE` の指定が必須です（未指定時は終了コード `2` で終了します）。`accord_remote_reconnect_loopback_test` は自己完結型であり、CTest に登録されています。

</details>

---

## 5. 関連ドキュメントとライセンス <a id="related-documents"></a>

- [AGENTS.md](AGENTS.md) — Accord フォークの差分境界と上流 `Strata` リポジトリガイド。
- [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) — 上流 `Niko1221/Strata` との差分一覧および同期チェックリスト。
- [`engine/src/accord/`](engine/src/accord/) — `Accord` ステージランタイム、`auto_pack`、CLI パーサ、Expert Fabric ホストのソースファイル。
- [LICENSE](LICENSE) — MIT License。
