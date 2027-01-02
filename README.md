# IEM Designer

マルチドライバ IEM（In-Ear Monitor）の **3D シェル内配置・音導管設計・精密音響シミュレーション・パッシブクロスオーバー最適化・FR 自動再現** を一体化したデスクトップ設計スタジオです。  
PySide6 + OpenGL + OpenCASCADE (`gmsh`) + NumPy / SciPy / Pydantic + C++20 ネイティブカーネルで構築されています。

## 主な機能

### 1. 3D シェル & レイアウト（Fusion ライク UI）
- **スムーズ CAD 読込**: OpenCASCADE (`gmsh`) による `.step` / `.stp` / `.stl` テッセレーション（日本語 `\X2\...\X0\` ソリッド名対応・同梱テンプレート `assets/templates/IEM.step` 自動ロード）。
- **直感的な操作**: 右上 ViewCube・ドラッグ回転・パン・透視切替、右クリック / `M` キーでの 3 軸移動＆回転パネル。
- **88 種ドライバのリアル 3D メッシュ**: Knowles / Sonion / Bellsing の BA、DD（背面ネオジムマグネット含む）、Planar、EST、BCD を形状反映して描画。
- **複数選択 & Way 管理**: `Ctrl + クリック` による複数選択、Way の共有・分離（`Merge A` / `Merge B` / `Direct`）、ドライバ隣接クラスタ配置。
- **動的ポート分散 & 障害物回避音導管**: ノズル出力面（3D モデル平面クリック選択可）への動的ポート割り当て、障害物を避ける柔軟ベジェ曲線音導管。
- **マルチ OBB 干渉判定 & 高速自動配置**: DD 背面マグネットや回転済み BA を含む精密な干渉チェックと、C++20 ネイティブカーネルによる位置・回転の全体最適化で、壁・ドライバ・音導管の干渉を避けつつ音導管を短くする自動配置。

### 2. 精密音響・回路シミュレーション
- **Zwikker-Kosten 1D 伝送線路**: ベッセル関数ベースの粘性・熱境界層損失、温度・気圧補正、段差イナータンス、Knowles ダンパー＋BA 振動板共振減衰。
- **有限ドライバ音響出力インピーダンス & カプラ**: IEC 60318-4 (711) / B&K 5128 多空洞カプラ、挿入深度・イヤーチップ密閉リーク、2 mm スパウト基準正規化。
- **Y 字合流ジャンクション & ヘルムホルツノッチ**: テブナン等価回路による N 分岐音響合流と、位置指定可能なサイドブランチ共鳴ノッチ。
- **DD デュアルキャビティ連成モデル**: フロント室・リア室・前後ベント・背面チューニング紙・吸音材充填率（等温化による実効容積拡大）を振動板と連成計算し、3D シェル正味容積の自動反映にも対応。
- **パッシブ回路 & 負荷**: 直列/並列 RLC、Zobel (`Rz/Cz`)、Notch (`Rn/Ln/Cn`)、ケーブル寄生成分 (`Rcab`/`Lcab`)、アンプ出力インピーダンス (`Zout`) 負荷。

### 3. FR 自動再現 & 3D 協調設計
- **実在パッシブ最適化**: デフォルトで仮想ゲイン OFF（`0 dB`）・最小インピーダンス下限（`6.0 Ω`）を設定し、実装可能な回路値のみを探索。
- **素子選択 & E12/E24 スナップ**: 使用する素子（R/C/L・Zobel・Notch 等）の限定、標準系列スナップ、Undo 復元。
- **内径・音導管長連動の 3D 協調最適化**: FR 再現と 3D レイアウトのノズルポート上限・実長同期を統合。
- **ドライバ構成推薦**: 目標 FR に対して 42 種プリセットから推奨構成を提案。

### 4. 検証・仮想試聴・エクスポート
- **設計診断**: Zout スイープ、Zobel 自動設計、装着深度・リーク感度、モンテカルロ公差解析、L/R 音像ズレ診断、3D プリント DFM 診断（曲げ半径・チューブ間隔）。
- **複素 FIR 仮想試聴**: 位相・群遅延を保存したピンクノイズ試聴（IEM vs Flat）。
- **各種エクスポート**: ガイド STL、Fusion 360 スクリプト、SPICE ネットリスト (`.cir`)、BOM (`.csv`)、REW 互換 FR/Phase/Z (`.txt`)、スタンドアロン HTML 設計レポート。

## セットアップ & 起動

```powershell
git clone https://github.com/B234340/iem-designer.git
cd iem-designer

python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

起動:

```powershell
iem-designer
# または
.venv\Scripts\python.exe -m iem_designer
```

（任意）C++20 ネイティブ高速化カーネルのビルド（未ビルド時は自動的に Python フォールバックで動作）:

```powershell
.venv\Scripts\python.exe native\build_native.py
```

## テスト

```powershell
.venv\Scripts\pytest.exe -q
```

## ドキュメント

- [ユーザーガイド (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md) — 操作手順、3D ビュー操作、DD キャビティ設定、FR 自動再現、3D プリント製作ガイド
- [アーキテクチャ (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md) — ディレクトリ構成、計算パイプライン、3D 配置エンジン、ネイティブ高速化、テスト構成
