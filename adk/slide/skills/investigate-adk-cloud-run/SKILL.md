---
name: investigate-adk-cloud-run
description: Cloud RunにデプロイしたGoogle ADKエージェントの実行を、Cloud Logging・Agent Engine Sessions・Cloud Trace・GCSから調査する。直近の実行内容、調査やツールの呼び出し順序、失敗からの復帰、生成物と出典の裏付けを理解したいときに使う。
---

# ADK Cloud Run実行調査

依頼から成果物までを証拠で再構成し、HTTPの成功、生成処理の成功、依頼の充足、情報の裏付けを分けて報告する。

## 対象の確定とデータ取得

1. ユーザーのデプロイコマンドや設定からproject、region、Cloud Run service、session service URI、artifact service URIを確認する。対象の時間帯とタイムゾーンを決める。ローカルのエージェント・ツール・プラグイン実装も読むが、デプロイ済みコードとの一致は別に確認する。
2. [詳細手順](references/workflow.md)を読み、既存のgcloud認証でサービス情報と対象時間帯のログを取得する。ログからsession IDと実行時間を特定する。
3. 同梱の `scripts/collect.py` を実行し、Agent Engineのセッション一覧・対象イベントとCloud Traceを取得する。必要な環境変数と実行例は詳細手順にある。既存認証を利用し、サービス設定やIAMを変更する作業はこの調査に含めない。
4. セッションのartifact名とversionを基に、対象sessionのGCS prefixで保存を確認する。Agent Engine Sessions・GCS以外の構成なら、設定された保存先へ読み取り手段を合わせ、同梱スクリプトを無理に使わない。

取得データはリポジトリ外に保存する。生の会話・トレースや環境固有の識別子を、この公開用スキルへ書き込まない。

## 照合の要点

- セッションの `invocationId` と、spanの `gcp.vertex.agent.invocation_id` を照合する。session IDは `gcp.vertex.agent.session_id` または `gen_ai.conversation.id` でも探す。Cloud RunのHTTP trace IDとADK内部のtrace IDが別になる場合がある。
- functionCallの依頼、子エージェントの結果、functionResponse、次の判断を順に読む。子の本文と親に返る同じ結果を二重に数えない。時間はイベント時刻の差だけで推定せずspanの開始・終了から求める。
- 500、空STOP、`NO_CANDIDATES` などがどこで起き、何を親に返し、その後どの処理で続行したかを追う。HTTP 200や最後の成功文だけで完了扱いにしない。
- 検索担当の出典と、URL検証の取得状況・支持された主張、生成仕様のsourcesを照合する。アクセス成功は主張の検証成功と同義ではない。取得失敗理由や検索クエリがモデルの自己申告しかない場合は明記する。
- `call_llm` と `generate_content` は計装が重なる。呼び出し数やトークンを合算せず、集計層を明示する。親子spanの時間も合算しない。
- APIの全ページ取得と、内容キャプチャ・属性切り詰め・取り込み遅延の限界を確認する。データがないことと、その処理が起きなかったことを区別する。

## 報告

各実行について、元の依頼、日時・所要時間、リビジョン、session/invocation/ADK trace ID、調査とツールの流れ、エラーと復帰、成果物の保存結果を示す。依頼に届かなかった部分や未検証の断定も、生成成功とは分けて説明する。

観測事実と推測を区別し、証拠へのリンクと取得できなかった情報を添える。公開向けレポートを求められた場合は、共有範囲に合わせて会話内容と識別子を省くか匿名化する。
