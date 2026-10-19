# ADK Cloud Run実行調査の詳細手順

Cloud Logging、Agent Engine Sessions、Cloud Trace、GCSを照合し、依頼から成果物生成までを再構成する。ADK 2.8.0で確認した形式を基にしているため、別バージョンではフィールドやパスを実データで確認する。

## 調査で区別すること

| 確認対象 | 主に使う証拠 | 分かること |
| --- | --- | --- |
| HTTPリクエスト・起動・例外 | Cloud Logging | リビジョン、開始時刻、所要時間、バックエンド、エラー |
| 会話とエージェントの判断 | Agent Engineのセッションイベント | ユーザー依頼、調査依頼、検証結果、生成仕様、最終回答 |
| 呼び出し順序と処理時間 | Cloud Trace | 親子エージェント、モデル・ツールごとの時間、復帰処理 |
| 保存された成果物 | GCS | JSON仕様とPPTXの存在・バージョン |

「HTTP 200」「ツールの生成成功」「依頼の充足」「情報の裏付け」は別々に評価する。

## 1. 対象とローカル実装を確認する

対象リポジトリのルートで実行する。環境変数はユーザーが指定したデプロイコマンドや設定から埋める。以下の値は公開用の例であり、実在する調査対象ではない。

```sh
# このスキルの絶対パスを指定する。
export INVEST_SKILL_DIR="/path/to/investigate-adk-cloud-run"
export INVEST_PROJECT=example-project
export INVEST_PROJECT_NUMBER=123456789012
export INVEST_REGION=asia-northeast1
export INVEST_SERVICE=powerpoint-agent
export INVEST_ENGINE=1234567890123456789
export INVEST_BUCKET=gs://example-artifacts
export INVEST_APP=powerpoint
export INVEST_USER=user
# 調査データはリポジトリ外に保存する。
export INVEST_OUT="$(mktemp -d /tmp/powerpoint-investigation.XXXXXX)"
echo "$INVEST_OUT"

gcloud auth list --format='value(account,status)'
gcloud run services describe "$INVEST_SERVICE" \
  --project="$INVEST_PROJECT" --region="$INVEST_REGION" \
  --format='json(status.url,status.latestReadyRevisionName,spec.template.metadata,spec.template.spec.containers[].image)' \
  > "$INVEST_OUT/service.json"

git status --short
cat adk/slide/powerpoint/agent.py
cat adk/slide/powerpoint/_retry_blank_stop_plugin.py
cat adk/slide/powerpoint/_pptx_renderer.py
cat adk/slide/pyproject.toml
```

ローカル実装は、エージェント構成、調査予算、出典ルール、復帰プラグイン、保存方法を理解するために読む。現在の作業ツリーとデプロイ済みコードが同一とは限らない。リビジョン・イメージと実行ログを併記し、同一性を確認できない場合はその制約を残す。

gcloudが設定ディレクトリにログや認証DBを書けず失敗する場合は、実行環境の権限を確認する。認証ファイルの内容やアクセストークンを出力しない。

## 2. Cloud Loggingで実行時間帯を特定する

日付と時間帯は調査対象に合わせる。APIに渡す時刻はUTCで、報告時に日本時間へ変換する。以下は2026-10-18 11:30〜12:20 JSTの例。

```sh
export INVEST_START=2026-10-18T02:30:00Z
export INVEST_END=2026-10-18T03:20:00Z

gcloud logging read \
  "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"$INVEST_SERVICE\" AND timestamp>=\"$INVEST_START\" AND timestamp<\"$INVEST_END\"" \
  --project="$INVEST_PROJECT" --order=asc --limit=10000 --format=json \
  > "$INVEST_OUT/logs.json"
```

取得件数が上限に達した場合は、時間帯を分割して再取得する。巨大なJSONや全文ログを一度に表示せず、まず対象を絞る。

```sh
python3 - <<'PY'
import json, os
from pathlib import Path

rows = json.loads((Path(os.environ['INVEST_OUT']) / 'logs.json').read_text())
print('entries:', len(rows))
for row in rows:
    text = row.get('textPayload', '')
    http = row.get('httpRequest', {})
    if (
        '/run_sse' in http.get('requestUrl', '')
        or 'New session created' in text
        or 'empty candidates' in text
        or row.get('severity') == 'ERROR'
    ):
        print(row.get('timestamp'), row.get('resource', {}).get('labels', {}).get('revision_name'))
        print(text or {k: http.get(k) for k in ('requestUrl', 'status', 'latency')})
        print('HTTP trace:', row.get('trace'))
PY
```

確認する項目：

- `/run_sse` の開始時刻、HTTP status、latency。
- `New session created` のセッションID。
- 使用モデルとバックエンド（例：`GoogleLLMVariant.GEMINI_API`）。
- 500、空応答、再試行、例外の時刻と内容。
- 起動ログのセッション・artifactサービス設定と、DevServerへのフォールバック。

HTTP 200でも、SSE開始後にモデルや子エージェントが失敗することがある。イベントと最終的なツール結果まで確認する。

## 3. セッションとトレースを取得する

同梱の [scripts/collect.py](../scripts/collect.py) を実行する。Python 3.10以降の標準ライブラリと既存のgcloud認証を使い、リモートデータを読み取る。トークンはメモリ内で利用し、API失敗時は非ゼロ終了する。

初回はセッション一覧と指定時間帯のトレースを取得する。対象セッションIDを特定した後、`INVEST_SESSIONS` を指定して再実行するとイベントも取得できる。

```sh
python3 "$INVEST_SKILL_DIR/scripts/collect.py"
# sessions.jsonのdisplayName、createTime、userIdを必要な範囲で読む。

# セッション一覧のdisplayName、createTime、userIdとログを照合して指定する。
export INVEST_SESSIONS=1111111111111111111,2222222222222222222
python3 "$INVEST_SKILL_DIR/scripts/collect.py"
```

セッション一覧・イベント・トレースは、いずれも `nextPageToken` がなくなるまで取得する。トレースは要求したpageSizeより少ない件数でも次ページがあることがある。

403の場合はAPI・IAM・実行アカウントを確認する。調査のためにサービス公開設定やIAMを変更しない。トレースが見つからなければ時間帯とページング、取り込みの遅延を確認し、空の検索結果だけで「記録なし」と断定しない。

## 4. セッションから処理の流れを再構成する

`events-<session ID>.json` の `sessionEvents` を `timestamp` 順で読む。

| フィールド | 読み方 |
| --- | --- |
| `author` | user、親エージェント、検索担当、URL検証担当の区別 |
| `invocationId` | 同じ実行に属するイベントをまとめるキー |
| `content.parts[].functionCall` | ツール名と引数。`create_powerpoint` には最終DeckSpecが入る |
| `content.parts[].functionResponse` | 調査結果、エラー結果、生成成功とartifact名 |
| `content.parts[].text` | 依頼、調査報告、最終回答 |
| `rawEvent.nodeInfo` | ノードの経路 |
| `rawEvent.finishReason / errorCode / errorMessage` | STOP、モデルエラーなど |
| `actions / rawEvent.actions` | artifact更新など。保存形式によって両方を確認する |

注意点：

- `search_researcher` の本文と、親に返った同名のfunctionResponseは同じ結果を含む。二重に調査回数へ数えない。
- イベント時刻だけでモデル呼び出しの終了時刻を推定しない。所要時間はトレースで確認する。
- 検索担当が列挙した検索クエリは自己申告。取得できれば `grounding_metadata.web_search_queries` と照合する。
- URL検証結果は「取得成功」と「その主張を支持」を分けて読む。アクセス失敗だけでは元の主張が誤りとは言えない。
- 取得不可の理由をモデルがcrawler blockなどと説明していても、HTTP等の証拠がなければその説明は確定扱いにしない。
- 生成仕様の各bullet・key_messageと、検証結果・sourcesを照合する。関連URLがあるだけでは出典監査を満たさない。
- 最終回答の成功宣言に加え、`create_powerpoint` の `status=success` とGCS保存を確認する。

## 5. セッションに対応するADK内部トレースを探す

Cloud Runリクエストログのtrace IDと、ADKのinvocationのtrace IDが別になる場合がある。HTTP trace IDの直接取得が404でも、ADK内部トレースが存在しないとは限らない。

時間帯で取得した `traces.json` の各spanのlabelsから、次の値を探す。

- `gcp.vertex.agent.session_id` または `gen_ai.conversation.id`
- `gcp.vertex.agent.invocation_id`
- `gen_ai.agent.name`
- `service.name`、`faas.name`、`faas.version`

セッションIDとinvocation IDを照合し、該当traceのspanをstartTime順で読む。

| span名の例 | 確認事項 |
| --- | --- |
| `invocation` | 実行全体の開始・終了 |
| `invoke_agent <name>` | エージェント実行の階層 |
| `call_llm` | ADKが記録したモデル入出力 |
| `generate_content <model>` | GenAI計装のモデル呼び出し、finish理由、エラー |
| `execute_tool search_researcher / url_reader` | 調査依頼と応答、待ち時間 |
| `execute_tool adk_handle_model_error` | 空STOPなどからの復帰、retry_count |
| `execute_tool create_powerpoint` | レンダリングとartifact保存の時間・結果 |

内容を追う際は `gcp.vertex.agent.llm_request`、`gcp.vertex.agent.llm_response`、`gcp.vertex.agent.tool_call_args`、`gcp.vertex.agent.tool_response` を読む。レスポンスのgrounding metadataも確認する。メッセージ内容のキャプチャが有効な場合に読めるが、設定や属性サイズによって欠落・切り詰めがあり得る。

`call_llm` と `generate_content` は重なる計装なので、合算してモデル呼び出し数・トークン数を数えない。内包するspanの所要時間も足し合わせない。トークンを報告する場合は、採用した計装層、欠落の可能性、課金量そのものではないことを明記する。

コンソールの確認先：

```text
https://console.cloud.google.com/traces/list?project=<PROJECT_ID>&tid=<ADK_TRACE_ID>
```

## 6. GCSの成果物を確認する

このPowerPoint Agentの保存パスは `<app>/<user>/<session>/decks/<deck ID>/<artifact名>/<version>`。実際にはセッションのfunctionResponseに出たartifact名を基準にする。

```sh
export INVEST_SESSION=1111111111111111111
gcloud storage ls --recursive \
  "$INVEST_BUCKET/$INVEST_APP/$INVEST_USER/$INVEST_SESSION/" \
  > "$INVEST_OUT/gcs-objects.txt"
```

バケット全体が大きい場合は、対象sessionのprefixに絞る。`gcloud storage ls --format=json` は検証時のCLIでは利用できなかった。通常の一覧出力を保存すれば存在確認ができる。

JSON仕様とPPTXが両方存在し、ツール結果のversionと一致するか確認する。GCS上の存在確認は、スライドの見た目や内容の正しさの検証とは別。

## 7. 調査結果をまとめる

実行ごとに以下を記録する。

1. 元の依頼、session ID、invocation ID、ADK trace ID、リビジョン。
2. 開始・終了・全体時間。UTCと報告用タイムゾーンを明記。
3. 検索→URL検証→追加調査→復帰→生成の流れと各所要時間。
4. エラーがどのエージェントで発生し、何が返され、その後どう続行したか。
5. 成果物名、version、枚数、JSON仕様とPPTXの保存確認。
6. 依頼への充足度、未検証の主張、出典不一致。生成成功とは分けて評価。
7. 証拠へのリンクと、取得できなかったデータ・判断の限界。

調査データにはプロンプトやモデル応答が含まれる。`INVEST_OUT` はGitに追加せず、必要な証拠だけ適切な場所に保管する。`/tmp` のファイルは永続保存用ではない。

## Dev UIのトレースが404の場合

`/dev/apps/<app>/debug/trace/session/...` の404と、Cloud Traceへの記録有無は別に確認する。起動ログに `DevServer not found, falling back to ApiServer` やデバッグ・評価エンドポイント無効の記録がある場合は、その情報を根拠として報告し、Cloud Trace APIでも照合する。

## 参照

- [Agent Engine Sessionsの管理API](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/sessions/manage-sessions-api)
- [Cloud Trace API: projects.traces.list](https://docs.cloud.google.com/trace/docs/reference/v1/rest/v1/projects.traces/list)
