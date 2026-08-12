# LLMオンボーディングサマリー

> `gcnet_jax` リポジトリに新しく参加するLLMエージェント向けの初期資料。
> 記載は 2026-08-12 時点のチェックアウト内容に基づく。
> 各項目の末尾に `確認済み` / `未検証` / `推定` を付す。

## 1. プロジェクト概要と目的

- **プロジェクト名称・領域:** `gcnet-jax` — セマンティックセグメンテーション（リアルタイム）モデルのJAX移植。
  対象論文は **GCNet: Golden Cudgel Network for Real-Time Semantic Segmentation** (CVPR 2025,
  [arXiv:2503.03325](https://arxiv.org/abs/2503.03325), 公式実装 [gyyang23/GCNet](https://github.com/gyyang23/GCNet))。`確認済み`
  - ⚠️ 同名の別モデルが複数存在する（Global Context Network / GC-Net stereo など）。**本リポジトリは Golden Cudgel Network のみを扱う。** `確認済み`
- **最終成果物:** OpenMMLab (`mmcv`/`mmengine`/`mmseg`) に一切依存せず、
  (a) 公式学習済みチェックポイントをロードでき、(b) 公式実装と数値的に等価な推論を行い、
  (c) JAX/Optax で学習でき、(d) ONNX を生成できる Python パッケージ `gcnet_jax`。`確認済み`
- **ビジネス背景・価値:** 公式実装は OpenMMLab スタックに強く結合しており、
  依存の重さ・Python/PyTorch バージョン固定・ONNX 化の困難さが実利用の障壁になる。
  本実装はそれらを排し、JAX 単体で学習から ONNX 出力までを完結させる。`推定`（リポジトリ内に明示的な要求定義書はない）
- **現時点の進捗サマリ:** 全機能実装済み・検証済み。`uv run pytest` → **83 passed**、`uv run ruff check .` → clean。`確認済み`
  - 構造的同等性: S/M/L 全変種で公式 `state_dict` とキー・形状・**出現順序**まで完全一致（差分0）
  - 数値等価性: 公式PyTorch参照実装（`strict=True` ロード）との max abs diff `6.2e-06`〜`1.05e-05`、argmax一致率 `1.0`
  - ONNX: ONNX Runtime CPU と JAX の max abs diff `7.9e-06`、実画像出力は画素完全一致
  - **未実施:** Cityscapes val の mIoU 再評価、および 120k iteration の完全学習（データセット未取得・jaxlib は CPU 版）`確認済み`

## 2. クリティカルな要求・制約

「壊してはいけない」ライン。変更時は必ず該当テストで確認すること。

- **`nn.ReLU(inplace=True)` のエイリアシングを絶対に外さない。** 公式 backbone は
  `comp_c = self.compression_1(self.relu(x_s))` → `x_s = x_s + self.down_1(self.relu(x_d))` と書くが、
  in-place のため `x_s`/`x_d` 自体が ReLU 済みに書き換わってから残差加算に入る。
  この副作用を落とすと学習済み重みで argmax 一致率が 0.09〜0.67 まで崩壊する（実測）。
  実装箇所は `src/gcnet_jax/model.py::forward_backbone` のコメント付きブロック。`確認済み`
- **パラメータ辞書のキーは公式 `state_dict` キーと1文字も違えない。** これが恒等写像でのチェックポイント
  取り込みと「集合比較による同等性検証」を成立させている。命名の単一真実源は `src/gcnet_jax/structure.py`。`確認済み`
- **テンソル配置は NCHW（活性化）/ OIHW（カーネル）を維持する。** 転置を入れない。`確認済み`
- **`src/gcnet_jax/` 配下に `mmcv`/`mmengine`/`mmseg` を import しない。**
  また `torch` を名指ししてよいのは `torch_import.py::import_torch()` のみ（遅延 import）。
  `tests/test_dependency_boundary.py` が AST 走査＋サブプロセス検証で強制している。`確認済み`
- **forward は演算バックエンド protocol に対して1度だけ書く。** JAX 用と ONNX 用に別実装を作らない
  （`src/gcnet_jax/backend.py` の `Backend` protocol、`JaxBackend` と `onnx/backend.py::OnnxBackend`）。`確認済み`
- **`temp/` は git 追跡外。** 学習済み重み・データセット・生成物・作業記録はすべてここに置く。
  `.gitignore` のディレクトリ規則は先頭 `/` でルート限定にすること（`data/` と書くと
  `src/gcnet_jax/data/` まで除外してしまう事故が実際に発生した）。`確認済み`
- **乱数重みでの検証を「学習済みでの検証」と混同しない。** 未学習BN（running_var=1）では活性値が
  ブロック段数に対して幾何級数的に増大するため、絶対誤差での比較は無意味になる。`確認済み`

## 3. 参照すべき合意済み資料

| 種別 | ファイル/リンク | 概要・用途 |
|------|------------------|------------|
| 要求定義書 | `temp/workdoc_Aug12-2026_gcnet_jax_port.md` 第0章 | ユーザー指示の原文要素 G1〜G12 と、その解釈（作業要件）の対応表 |
| 要件定義書 | `temp/docs/PAPER_CONTRACT.md` / `temp/workdoc_...md` 第1〜2章 | 論文・公式実装との設計契約（モジュール木、`state_dict` 接頭辞、GCBlock 再パラメータ化の数式、in-place ReLU の節）と本実装の設計方針 D1〜D6 |
| WBS / 進捗 | `temp/workdoc_Aug12-2026_gcnet_jax_port.md` 第4章・第6章・第8章 | フェーズ別の原子的チェックリスト（全38項目完了）、作業記録、DoD 15項目の判定結果 |
| テスト資産 | `tests/`（11ファイル / 83テスト） | `test_torch_parity.py` が同等性検証の中核。ほかに structure / official_state_dict / reparameterization / losses / checkpoint / train_smoke / dependency_boundary / onnx_export / transforms / dataset |
| 既知課題リスト | `temp/workdoc_...md` 第8.1章・第10章 | 未実施事項（Cityscapes mIoU 未評価、CPU のみ）とサブエージェント報告の追補 |
| リポジトリ入口 | `README.md` | 目的・クイックスタート・検証結果サマリ。最初に読む |
| チェックポイント対応表 | `temp/docs/CHECKPOINT_MAPPING.md` | 恒等キー設計、`params`/`state` 分割、制限付き Unpickler、`.gcjax.npz` 形式 |
| ONNX 契約 | `temp/docs/ONNX_CONTRACT.md` | 入出力契約、前処理、opset とオペレータ対応、静的形状の制約 |
| 学習レシピ | `temp/docs/TRAINING.md` | OHEM/SGD/PolyLR、拡張チェーン、Cityscapes 配置、`gcnet-train` の使い方 |
| 検証結果 | `temp/docs/RESULTS.md` | 全実測値（構造一致・PyTorch照合・ONNX照合・実画像・環境） |
| 公式仕様抽出 | `temp/notes/official_spec.md` | 公式リポジトリから抽出した実装仕様（2400行超、公式ソース全文付き） |
| 公式リポジトリ（clone） | `temp/reference/GCNet/` | 一次資料。`mmsegmentation/mmseg/models/backbones/gcnet.py` ほか |
| PyTorch 参照実装 | `reference_torch/gcnet_torch_reference.py` | mmcv 非依存の単一ファイル移植。数値照合の基準線（検証専用、パッケージからは参照しない） |

> ⚠️ `temp/` 配下は git 管理外のため、**別マシンでクローンしただけでは存在しない**。
> 必要なら公式リポジトリの再 clone と重みの再取得から行うこと（手順は `temp/notes/weights.md`、
> ただしこれ自体も `temp/` 配下）。`確認済み`

## 4. タスク境界（任せること / 任せないこと）

### 任せるタスク

- テストの追加・拡充（特に境界条件、非8の倍数入力、バッチサイズ>1）
- 新しい ONNX 解像度・変種でのエクスポートと検証（`gcnet-export-onnx` / `gcnet-validate onnx`）
- CLI のオプション追加、ログ・エラーメッセージ改善
- ドキュメントの更新（ただし §7 の配置ルールに従うこと）
- CUDA 版 jaxlib 導入と GPU 上での再検証（現状 CPU のみ）
- Cityscapes データ取得後の mIoU 評価スクリプト整備
- 性能最適化（NHWC 経路の検討など）。ただし数値等価性テストが緑であることが必須

### 任せないタスク

- **数値等価性テストの許容誤差を緩めること。** 閾値超過は実装バグの兆候であり、原因究明が先。
  過去に一度、tiny config での絶対誤差評価が問題になったが、これは未学習重みのスケール由来と
  ブロック単位の差分で切り分けたうえで入力スケールを調整した（`tests/test_reparameterization.py` のコメント参照）
- **`structure.py` のキー命名の変更。** 公式 `state_dict` との同一性が壊れる
- **`model.py::forward_backbone` の ReLU 適用順の「整理」。** §2 の理由により禁止
- **公式チェックポイント（`temp/weights/*.pth`, 計約1.6GB）の git への追加**
- 学習済み重みの再配布、および公式リポジトリのライセンス表記（`NOTICE.md`）の削除
- `git commit` / `git push` の独断実行（ユーザーの明示指示があるときのみ）

## 5. インタラクション方針

- **回答スタイル:** 日本語。結論を先に、根拠となる実測値・ファイルパスを併記する。
- **回答手順:** 前提の確認 → 実測・検証 → 結論。推測と実測を必ず区別する。
- **コード内のコメント・docstring は英語。** UI 文字列やユーザー向け説明は日本語。`確認済み`（既存コードの慣行）
- **禁止事項・注意:**
  - 未検証の数値を検証済みとして提示しない。数値を書くときは再現コマンドを添える
  - 乱数重みでの結果を学習済み重みの結果として提示しない
  - 「テストが通ったので正しい」と述べる前に、そのテストが実質的な検証力を持つか確認する
    （循環テスト＝自分が生成したものを自分で読み戻すだけのテストに注意）
- **秘匿情報の扱い:** 本リポジトリに認証情報はない。公開データ・公開モデルのみを扱う。

## 6. 試行タスク（オンボーディング演習）

1. **構造同等性を自分で再現する。**
   `uv run gcnet-validate structure --variant all` を実行し、S/M/L それぞれで
   `missing=0 / unexpected=0 / shape_mismatch=0 / order_matches=true`、
   かつ `deploy_params` が 9,208,326 / 34,206,438 / 45,162,150 になることを確認する。
   （`temp/weights/*.pth` が必要。無い場合は checkpoint 比較部分がスキップされる）
2. **in-place ReLU の影響を実験で確かめる。**
   `src/gcnet_jax/model.py::forward_backbone` の stage 4/5 を「素直な」非 in-place 版
   （`comp = conv_bn(be, be.relu(x_s), ...)` と書いて `x_s` は元のまま残す）に一時的に書き換え、
   `uv run gcnet-validate torch-parity --variant s` を実行して argmax 一致率が崩れることを観測し、
   **必ず元に戻す**。§2 の制約が経験として理解できる。
3. **新しい解像度で ONNX を出して検証する。**
   `uv run gcnet-export-onnx --weights temp/weights/gcnet_s_cityscapes.pth --variant s
   --out temp/artifacts/try_256x512.onnx --input-shape 1,3,256,512` を実行し、
   出力される `max_abs_diff` / `argmax_agreement` を報告する。
   argmax が 1.0 未満になった場合、不一致画素の上位2クラスのロジット差を測り、
   「同点の丸め差」か「実装差」かを切り分けること。

## 7. 運用ルール・変更管理

- **ドキュメント更新時の記載ルール:**
  - **`docs/` 配下にはオンボーディング文書（本ファイル）以外を置かない。**
    設計契約・検証結果・作業書などの作業文書はすべて `temp/` 配下に置く。`確認済み`（ユーザー指示）
  - 作業書は `temp/workdoc_<Mon><DD>-<YYYY>_*.md` 形式で作成し、
    作業内容と DoD を先に定義してから着手する。
  - 数値を書くときは必ず再現コマンドを併記し、`確認済み` / `未検証` / `推定` を区別する。
  - コード内のコメント・docstring は英語、ユーザー向け文書は日本語。
- **TBD の扱い:** 未確認事項は `未確認` と明記し、次に当たるべき一次資料を併記する。断定しない。
  未実施の検証は必ず明示する（本プロジェクトでは Cityscapes mIoU 未評価を
  `README.md` と `temp/docs/RESULTS.md` の双方に記載している）。
- **レビュー/承認フロー:** リポジトリ内に規定なし。`未確認`（ユーザーに確認すること）。
  現状 `git commit` は未実施で 60 ファイルが staging 済み。コミット/プッシュはユーザーの明示指示があるときのみ。
- **その他の運用ルール:**
  - 変更時の必須確認は `uv run pytest` と `uv run ruff check .` の両方が緑であること。
    モデル計算に触れた場合は追加で `uv run gcnet-validate torch-parity --variant all`。
  - `.gitignore` にディレクトリを追加するときは先頭 `/` でルート限定にする（§2 参照）。
  - 大きなバイナリ（重み・ONNX・npz・データセット）は追跡しない。`git ls-files` に 1MB 超が出たら誤りを疑う。

---

### 付録: 参考情報

**主要リポジトリ/ディレクトリ**

```
src/gcnet_jax/
  config.py      設定と S/M/L プリセット、Cityscapes 定数
  structure.py   ★ グラフ記述とパラメータ名の単一真実源
  params.py      パラメータ列挙・初期化・state_dict 相互変換
  backend.py     ★ 演算バックエンド protocol と JaxBackend
  model.py       ★ バックエンド非依存の forward（in-place ReLU 再現箇所）
  reparam.py     GCBlock 再パラメータ化（学習形 → 単一3x3）
  checkpoint.py  .gcjax.npz コンテナ（pickle 非依存）
  torch_import.py 公式 .pth 読み込み（制限付き Unpickler、torch の唯一の窓口）
  losses.py      jit 可能な OHEM cross entropy
  metrics.py     混同行列 / mIoU
  train.py       Optax SGD + PolyLR、学習ループ、学習ckpt
  inference.py   前処理・後処理・可視化
  data/          Cityscapes データセットと mmseg 互換拡張（numpy/OpenCV のみ）
  onnx/          OnnxBackend と ModelProto 生成
  cli/           7つの CLI エントリポイント
reference_torch/ 検証専用 PyTorch 参照実装（パッケージからは import しない）
configs/         S/M/L の JSON 設定
tests/           83テスト
temp/            ★ git 管理外。重み・データ・生成物・作業文書・公式リポジトリ clone
```

**代表的なコマンド** （`just --list` に同等のレシピあり）

| 目的 | コマンド |
|---|---|
| 環境同期 | `uv sync --extra torch` |
| テスト | `uv run pytest -q` |
| Lint | `uv run ruff check .` |
| 構造検証 | `uv run gcnet-validate structure --variant all` |
| 公式PyTorchとの数値照合 | `uv run gcnet-validate torch-parity --variant all` |
| 重み取り込み | `uv run gcnet-import-ckpt --weights <pth> --variant s --out <npz> --deploy` |
| 再パラメータ化 | `uv run gcnet-reparam --weights <npz> --out <npz>` |
| ONNX 生成 | `uv run gcnet-export-onnx --weights <npz|pth> --out <onnx> --input-shape 1,3,1024,2048 --argmax` |
| ONNX 推論 | `uv run gcnet-infer-onnx --onnx <onnx> --image <png> --out <png> --overlay <png>` |
| JAX 推論 | `uv run gcnet-infer-jax --weights <npz|pth> --image <png> --out <png>` |
| 学習 smoke | `uv run gcnet-train --smoke --work-dir temp/artifacts/smoke` |
| Cityscapes 学習 | `uv run gcnet-train --variant s --data-root ./data/cityscapes --work-dir ./work_dirs/gcnet-s` |

**依存ライブラリ**（`pyproject.toml`、Python >= 3.12）

- 実行時: `jax`, `optax`, `numpy`, `opencv-python-headless`, `pillow`, `onnx`, `onnxruntime`
- optional extra `torch`: `torch`（公式 `.pth` 読み込みと数値照合のみ。JAX 実行時には不要）
- dev group: `pytest`, `ruff`

**環境（検証時）**

Python 3.12 / jax 0.11.0 (CPU) / optax 0.2.8 / onnx 1.22 / onnxruntime 1.28 / torch 2.13 / Linux。
GTX 1070 は存在するが CUDA 版 jaxlib 未導入のため未使用。`確認済み`

**ライセンス**

本リポジトリは MIT。GCNet 公式実装は MIT、同梱 mmsegmentation は Apache-2.0。
`reference_torch/` は公式実装の派生物であり検証専用。詳細は `NOTICE.md` / `reference_torch/NOTICE.md`。`確認済み`

**連絡先/責任者:** `未確認`（`pyproject.toml` の author は yuki-inaho / yoshikawa@inaho.co）
