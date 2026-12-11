# acp-duo

`acp-duo` は、1つの開発タスクを **計画 → 実装 → レビュー → 差し戻し** のループで実行する Python 製 ACP Orchestrator です。

- **Lead**: Codex (`codex-acp` 経由、既定では `gpt-6.2-sol`) が計画とレビューを担当
- **Sidekick**: Devin CLI (`devin acp`、既定では `swe-2-1-medium`) が実装とテストを担当
- `acp-duo` 自身も ACP Agent なので、Devin Desktop / Zed などから 1 つのエージェントとして使えます
- エディタなしでも `duo run` で実行できます

## アーキテクチャ

```text
[Devin Desktop / Zed]  or  [duo run]
        │ ACP (stdio, JSON-RPC)
        ▼
  DuoAgent ── Pipeline（状態機械）
        │
        ├─ lead     → codex-acp
        └─ sidekick → devin acp
```

Orchestrator は上流エディタに対して ACP Agent、下流の Codex / Devin に対して ACP Client として振る舞います。下流エージェントはどちらも子プロセスです。

## 必要環境

- Python 3.12+
- uv
- Node.js / npx（Codex 側を既定コマンドで使う場合）
- Devin CLI
- git 管理された作業ディレクトリ

依存インストール:

```bash
uv sync
```

## 設定

`duo.toml.example` をコピーします。

```bash
cp duo.toml.example duo.toml
```

既定値:

```toml
max_rounds = 3
stage_timeout_sec = 900
inactivity_timeout_sec = 180
permission_timeout_sec = 120
permission = "ask"              # ask | allow-edits | deny
allow_dirty = false

[lead]
command = ["npx", "-y", "@agentclientprotocol/codex-acp@2.13.0"]
model = "gpt-6.2-sol"
env = { npm_config_min_release_age = "2" }

[sidekick]
command = ["devin", "acp", "--model", "swe-2-1-medium"]
model = "swe-2-1-medium"
```

モデル ID は **完全一致** でのみ適用します。環境によって公開される ID が違う可能性があるため、実モデルで使う前に必ず `doctor` を実行してください。

```bash
uv run duo doctor --cwd /path/to/repo
```

Desktop アプリから起動すると `PATH` が短いことがあります。`devin` や `npx` が見つからない場合は `command` を絶対パスにしてください。

## 使い方

### ヘッドレス実行

```bash
uv run duo run "小さいタスクの説明" --cwd /path/to/repo --allow-dirty
```

主なオプション:

```text
--max-rounds 3
--lead-model gpt-6.2-sol
--sidekick-model swe-2-1-medium
--permission ask|allow-edits|deny
--timeout-stage 900
--config /path/to/duo.toml
--json
```

終了コード:

- `0`: レビュー approve
- `1`: 差し戻し上限に到達
- `2`: 設定・起動・実行エラー
- `3`: 認証エラー
- `130`: キャンセル

### ACP Agent として実行

```bash
uv run duo acp --config /path/to/acp-duo/duo.toml
```

Devin Desktop のカスタムエージェント例:

```json
{
  "command": "uv",
  "args": ["run", "--project", "/path/to/acp-duo", "duo", "acp", "--config", "/path/to/acp-duo/duo.toml"]
}
```

### 実行履歴

実行ログは `<repo>/.duo/runs/<run_id>/` に保存されます。

```bash
uv run duo runs list --cwd /path/to/repo
uv run duo runs show <run_id> --cwd /path/to/repo
uv run duo runs show <run_id> --events --cwd /path/to/repo
```

主なファイル:

- `events.jsonl`: 下流エージェントの ACP session_update、permission、stderr
- `round-0-plan.md` / `round-N-implement.md` / `round-N-review.md`
- `round-N-diff.patch` / `implementation.diff`
- `summary.json`

## 動作仕様の要点

- Lead と Sidekick は 1 run につきそれぞれ 1 ACP セッションを使い回します
- Lead には read-only 指示を出し、write/delete/move 系の permission は拒否します
- 実装後は開始時 HEAD との `git diff` をレビューに渡します。untracked file も pseudo-diff に含めます
- レビュー出力は JSON を期待します:
  `{"verdict":"approve|revise","issues":[{"file":"path","detail":"..."}]}`
- JSON が壊れていた場合は 1 回だけ JSON-only 再出力を要求し、それでも失敗したら `revise` 扱いにします
- 200KB を超える diff はレビュー入力上では切り詰めます（完全版は artifact に保存）
- 未コミット変更がある場合は既定で停止します。`.duo/` 配下は dirty 判定と diff から除外します

## テスト

既定のテストは実 API を呼びません。`tests/fake_agent.py` を子プロセスとして使います。

```bash
uv run pytest
uv run ruff check src tests
```

実エージェントを使う手動 E2E は、課金・モデル呼び出しが発生し得るため既定で skip されます。

```bash
DUO_E2E=1 uv run pytest tests/test_e2e_real.py
```

## v1 の制約

- 1 タスク直列のみ。並列タスクは扱いません
- Devin Cloud session の操作はしません
- 下流エージェントへ fs / terminal capability は提供しません。各エージェントが自分のツールで作業します
- モデル候補の形はエージェント実装依存です。`doctor` で実際の候補を確認してください
