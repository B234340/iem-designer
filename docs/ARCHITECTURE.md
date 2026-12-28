# IEM Designer アーキテクチャ

## 1. ディレクトリ構成

```text
iem-designer/
├─ assets/
│  ├─ drivers/          # 42種ドライバの内蔵 FR / Z テーブル
│  └─ templates/        # 起動時テンプレートシェル (IEM.step)
├─ docs/                # ユーザーガイド・アーキテクチャ文書
├─ native/
│  ├─ iem_fast_core.cpp # C++20 高速化カーネル（Zwikker-Kosten / 自動配置 / 面選択）
│  └─ build_native.py   # ネイティブ DLL ビルドスクリプト
├─ src/iem_designer/
│  ├─ models/           # Pydantic データモデル（project, driver, acoustic, crossover, shell）
│  ├─ data/             # ドライバ・ダンパー・ターゲットカーブ・プリセット定義
│  ├─ engine/           # 音響・回路・最適化・3Dレイアウト・検証・出力エンジン
│  └─ ui/               # PySide6 / pyqtgraph / OpenGL デスクトップ UI
└─ tests/               # pytest テストスイート (23 ファイル / 110 テスト)
```

## 2. 音響・電気シミュレーションの計算パイプライン

`engine/synthesizer.py` の `simulate_project()` は、各有効チャンネルに対して次の順で複素応答を計算します。

1. **ドライバ基準特性**:
   - `driver_impedance()`: 内蔵テーブル / 外部ファイル（位相アンラップ補間または Hilbert 最小位相復元）/ 解析 RLC モデル。
   - `base_driver_response()`: 同様に基準複素音圧 $P_{\text{base}}(f)$ を生成。
2. **ダンピング & キャビティ連成**:
   - BA + Knowles ダンパー時は `_damp_ba_resonance_db()` で振動板共振ピークを減衰（最小位相再構成＋インピーダンス側も減衰）。
   - `acoustics.evaluate_dd_cavity_coupling()` が有効な場合、DD の前後室・前後ベント・背面紙・吸音材を連成計算し、`z_d` のモーショナル成分と FR 伝達関数を変調。
   - `acoustics.evaluate_vent_transfer()` で従来の単一フロント/リアベント伝達関数を乗算。
3. **電気回路 & 負荷**:
   - `circuit.evaluate_channel_circuit()`: 直列/並列 RLC + Zobel + Notch から伝達関数 `h_elec` とチャンネル入力インピーダンス `z_ch` を算出。
   - 全チャンネルのアドミタンスを合算し、アンプ `Zout` + ケーブル `Rcab` / `Lcab` による電圧分圧 `h_src` を計算。
4. **音響伝送線路 & 合流**:
   - `Direct` 経路: `acoustics.evaluate_acoustic_path()`（Zwikker-Kosten 1D TMM、有限ドライバ音響出力インピーダンス、2 mm スパウト基準正規化、IEC 711 / B&K 5128 カプラ）。
   - `Merge A` / `Merge B` 経路: `acoustics.solve_merged_junction()`（N 分岐テブナン等価回路による共有ノズル音響合流）。
   - `build_branch_abcd()` はダンパーおよびヘルムホルツノッチを `position_ratio` に基づき空間的に挿入。
5. **合成 & 出力指標**:
   - 複素音圧を合算し、SPL・位相・群遅延・総インピーダンス・電流・電力・ヘッドルーム余裕を算出。

## 3. 3D レイアウト・干渉判定・自動配置エンジン

- **`engine/cad_tessellator.py`**: `gmsh` (OpenCASCADE) を用いたスムーズな STEP/STL メッシュ化とキャッシュ管理。
- **`ui/driver_meshes.py`**: BA / DD / Planar / EST / BCD の形状を反映した OpenGL メッシュ生成。
- **`engine/layout.py`**:
  - `pick_mesh_plane()`: レイキャスト＋共面パッチ平均によるノズル出力面の平面検出。
  - `pack_nozzle_bores()` / `build_nozzle_port_specs()`: Way 共有グループを考慮した動的ノズルポート分散。
  - `_driver_solid_obbs()`: DD 背面ネオジムマグネットを含むマルチ OBB 干渉判定。
  - `route_flexible_bore_curve()`: 障害物回避付きの柔軟ベジェ音導管生成。
  - `auto_pack_drivers_checked()`: C++20 カーネル＋大型ドライバ候補に対するバックトラック探索による自動配置。
  - `estimate_internal_cavity_volume_mm3()`: 実メッシュの符号付き四面体和（肉厚係数 `0.62`）から搭載ドライバ（DD は円筒）と音導管体積を差し引いて正味リア容積を算出。

## 4. C++20 ネイティブ高速化カーネル

- `native/iem_fast_core.cpp` は以下のホットパスをネイティブ実装し、`engine/native_accel.py` から `ctypes` で呼び出します。
  - Zwikker-Kosten 伝送線路 ABCD 計算
  - キャビティ高さマップ構築・レイキャスト平面検出
  - 自動配置の候補探索（Top-K / バックトラック支援）
- DLL が存在しない環境では、同一 API の NumPy/SciPy Python 実装へ自動的にフォールバックします。

## 5. 主なテスト構成 (`tests/`)

- **音響・物理**: `test_acoustics.py`, `test_acoustics_advanced.py`, `test_precision_physics.py`（DD デュアルキャビティ連成・メッシュ容積推定・Project Resonator 位相検証含む）
- **回路・最適化・再現**: `test_circuit.py`, `test_optimizer.py`, `test_replicator.py`, `test_replicator_peaks.py`, `test_peq.py`
- **3D レイアウト・CAD・高速化**: `test_layout.py`, `test_cad_tessellator.py`, `test_native_accel.py`, `test_v2_cad_and_sweep.py`
- **UI・出力・診断**: `test_fusion_ui.py`, `test_extensions_ui.py`, `test_exporters.py`, `test_advanced_sim.py`, `test_v2_diagnostics_audition.py`, `test_v2_recommend_and_report.py`
