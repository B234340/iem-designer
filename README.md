# IEM Designer

Multi-driver In-Ear Monitor (IEM) acoustic, passive crossover, measurement analysis, Auto-PEQ, and Autodesk Fusion shell template layout designer built with Python, PySide6, pyqtgraph, NumPy, SciPy, and Pydantic.

## Features

1. **Drivers & Bore (`1. Drivers & Bore`)**
   - 11 built-in DD / BA / EST / Planar presets with approximate package sizes.
   - Custom per-driver measured FR / Z CSV assignment.
   - Passive RLC ladder crossover + **Zobel** (`Rz/Cz`) + **Notch** (`Rn/Ln/Cn`) networks.
   - Multi-segment cylindrical sound bore editor (lossy 1D TMM solver + IEC 711 coupler load) and Knowles damper lookup.
   - Real-time total bore length and ideal `λ/4` resonance calculation.

2. **Optimize & Circuit (`2. Optimize & Circuit`)**
   - Automatic crossover optimizer targeting `Harman IE 2019v2`, `IEF Neutral`, or `Flat` via bounded nonlinear least squares.
   - Optional **E12 / E24** standard component snapping and Undo restore.
   - Live QPainter electrical schematic view.
   - **SPICE (`.cir`)** netlist and **BOM (`.csv`)** export.

3. **Measure & PEQ (`3. Measure & PEQ`)**
   - Amplifier output impedance (`Zout`) loading simulation.
   - Multiple REW / AutoEQ / CSV / TSV measurement overlays with 1/N-octave smoothing.
   - Real-time target RMSE and 5-band average deviation summary.
   - **Auto-PEQ** generator with Equalizer APO output and plot overlay.
   - REW-compatible simulated FR/Phase/Impedance export (`.txt`).

4. **3D Shell & Layout (`4. 3D Shell & Layout`)**
   - Bundled Fusion template shell (`assets/templates/IEM.step`: `本体` + `フェイスプレート`) auto-loaded at startup.
   - Kernel-free `.step` / `.stp` and `.stl` loader with Japanese `\X2\...\X0\` solid name decoding and nozzle diameter detection.
   - XY / XZ / YZ 3-view orthographic projection with driver bounding boxes and bore routing lines.
   - Automated 3D driver collision check, shell bounding-box containment check, and physical bore length calculation.
   - One-click bore length sync back to the acoustic simulation.
   - Binary **Guide STL** export (driver boxes + sound bore tubes) for Fusion 360 placement/boolean workflows.
   - **Interactive 3D View** (mouse drag rotate, right-drag pan, wheel zoom, Iso/Top/Front/Side presets) with collision highlighting.

## Additional Features

- **Vent & Helmholtz Resonator (`front` / `back`)** and **Y-Merge Shared Exit Nozzle (`Merge A` / `Merge B`)** acoustic modeling.
- **A/B Design Comparison**: save `Snapshot A` and inspect overlay + `A/B Diff (Current - Snapshot A dB)`.
- **Japanese / English UI Switch** (`言語 / Language` menu, defaults to Japanese).
- **Drag & Drop Import**: drop `.step`/`.stl`, `.iem.json`, or `.csv`/`.txt` directly onto the window.
- **Virtual Audition**: minimum-phase FIR rendering of pink noise (`Play Pink (IEM)` / `Play Pink (Flat)`).
- **Auto Polarity Search & Monte Carlo Tolerance**: exhaustive phase check + P05–P95 spread band overlay.
- **IEM Replicator & Driver Recommender**: fit RLC/bore/Knowles damper to target FR and suggest top 3 driver architectures from 42 presets.
- **Curved Bezier Bores, Auto-Pack, Cavity Vol & Fusion 360 Script**: collision-free packing and ready-to-run `adsk.fusion` script export.
- **Log-Sweep Deconvolution & L/R Match**: Farina sweep utilities and left/right deviation grading.
- **Standalone HTML Design Report**: embedded SVG FR/Z plots, SMD-annotated BOM, target error stats, and 3D layout audit.

## Setup & Launch

```powershell
cd C:\Users\OU\.gemini\antigravity\scratch\iem-designer
.venv\Scripts\python.exe -m iem_designer
```

Or run the installed entry point:

```powershell
.venv\Scripts\iem-designer.exe
```

## Tests

```powershell
.venv\Scripts\pytest -v
```
