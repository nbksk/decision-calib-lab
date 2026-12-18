# Decision Calibration Lab

日本語の短文から広告・PRに関する判断を求めたとき、出力確率と実際の陽性率はどの程度一致するか。Gemini Decision 2 と Gemini 3.5 Flash-Lite を、確率校正、言い換え、長文中の位置の3点から比較した実験です。

[分析レポート](results/report.md) ・ [測定値と集計表](results/metrics/extended-20261218/) ・ [図](results/figures/extended-20261218/)

| 実験 | 入力 | 測定するもの |
|---|---|---|
| A | ラベル付き240件 | ECE、Brier、AUROC、しきい値と確率補正の5分割交差検証 |
| B | 境界例18件、肯定・反転25ペア | 反転をそろえた確率のばらつき、一括提示と個別提示の違い |
| C | Aの240件を先頭・中央・末尾に80件ずつ固定 | ノイズなし、1K、10K、50K、100Kでの確率変化と識別性能 |

短文は架空の店・商品・人物を用いた合成データです。Aの正解は提供元との関係を基準にしています。判定者は1名で、easyの80件は未レビューです。Bは宣伝意図を質問し、正解ラベルは使いません。実サービスで確率を表示する場合は、利用先のデータで補正器を再学習・検証してください。

## セットアップ

Python 3.11以上、Git、makeを使います。検査にはPython 3.12とNode.jsを使用しました。以下はmacOSまたはLinux向けです。リポジトリのルートから実行してください。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
export PYTHONPATH=src
make check
```

図と集計だけなら依存関係は `python -m pip install -e '.[report]'` で足ります。

## 公開CSVから再集計する

セットアップ後はネットワーク、Google Cloudの設定、認証情報は不要です。

```sh
python -m scripts.public_report
```

`results/metrics/extended-20261218/` を読み、`results/rebuilt/report.md` とPNG 8枚を作ります。Aの検証側の確率からECE・Brier・AUROCを再計算し、Bの整合度とCの長さ別指標を掲載します。補正器を再学習せず、公開済みの交差検証予測を使用します。Bの箱ひげ図には反転補正後の五数要約 `B_box.csv` を使用します。信頼性と誤り件数の図は見比べやすいように各2枚に分けます。手書きの考察を含む分析レポートは上書きしません。生のAPI応答と認証・課金記録は含みません。

## 自分のプロジェクトで再実行する

**実際の推論には料金が発生します。** 自分の課金可能なGoogle Cloudプロジェクト、両モデルとDecisions API（Preview）の利用権限、利用サービスの設定、実行用サービスアカウントとその権限、なりすまし用の権限が必要です。モデルの提供状況と料金は実行前に確認してください。

1. `cp .env.example .env` の後、プロジェクトIDと同じプロジェクトに属する実行用サービスアカウントを指定します。SDKにはローカルのApplication Default Credentials（ADC）を使います。秘密鍵やトークンをファイルに書かないでください。
2. Google Cloud CLIで自分のアカウントにログイン済みの環境で、下記のように設定します。ADCのログインはローカルの既定認証を更新します。既に対象アカウントへのなりすましADCがあればログイン行は省略してください。

```sh
set -a
source .env
set +a
export GOOGLE_CLOUD_QUOTA_PROJECT="$GOOGLE_CLOUD_PROJECT"
gcloud auth application-default login --impersonate-service-account="$RUNNER_SERVICE_ACCOUNT"
python -m scripts.check_env
```

3. まず送信しない見積もりを確認します。最初のコマンドはBの一括比較、次はA・B個別・Cの全条件です。

```sh
python -m decision_calib_lab.runners.run_exp_b --run-id batch-reference --dry-run
python -m decision_calib_lab.runners.extended --run-id replication --dry-run
```

4. 課金を了承した場合のみ次を実行します。最後のコマンドは新しいローカルログからの集計です。Bの一括比較は `batch-reference` を参照します。公開済みの集計と混ざらないよう新規の実行名を使います。

```sh
python -m decision_calib_lab.runners.run_exp_b --run-id batch-reference --live
python -m decision_calib_lab.runners.extended --run-id replication --live
python -m scripts.extended_metrics --run-id replication
```

2026年12月の条件では一括36件と拡張3,780件で約2,700円、うち長文実験が約2,663円でした（1 USD＝163円、成功分の推定）。コードのローカル予約上限は5,000円です。未精算の予約も計上します。Google Cloud全体の課金上限を保証する機能ではありません。429や中断があれば記録と費用を確認してから同じ実行名で再開してください。結果不明の送信を自動再送しません。

## データとライセンス

長文ノイズは青空文庫の夏目漱石『[吾輩は猫である](https://www.aozora.gr.jp/cards/000148/card789.html)』と『[坊っちゃん](https://www.aozora.gr.jp/cards/000148/card752.html)』から作成しました。日本で著作権保護期間が満了した作品です。ルビや注記、底本情報、広告や判定対象に近い話題を含む段落を除きました。診断用の8件は公開済みのAと選択肢から構成した独立のテスト用標本です。

ソフトウェアは [MIT License](LICENSE) です。青空文庫由来の作品本文については上記の出典を参照してください。
