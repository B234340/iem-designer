"""Standalone offline HTML design report generator (with embedded SVG plots & SMD BOM)."""

import html
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import numpy as np

from iem_designer.data.targets import get_target_curve
from iem_designer.models.project import IEMProject

from .diagnostics import ToleranceResult
from .io_measurements import find_measurement_file_problems
from .layout import LayoutAuditResult
from .synthesizer import SimulationResult, compute_target_error_stats


def _svg_line_path(
    xs: np.ndarray,
    ys: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    w: float,
    h: float,
    pad: float = 36.0,
) -> str:
    pw = w - 2.0 * pad
    ph = h - 2.0 * pad
    pts = []
    for x, y in zip(xs, ys):
        px = pad + ((float(x) - x_min) / max(x_max - x_min, 1e-9)) * pw
        py = pad + (1.0 - (float(y) - y_min) / max(y_max - y_min, 1e-9)) * ph
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _render_fr_svg(
    sim: SimulationResult,
    target_db: Optional[np.ndarray],
    tol: Optional[ToleranceResult],
) -> str:
    w, h, pad = 760, 260, 38
    logf = np.log10(sim.freqs)
    x_min, x_max = float(logf[0]), float(logf[-1])
    y_min = float(np.min(sim.total_spl_db)) - 6.0
    y_max = float(np.max(sim.total_spl_db)) + 6.0
    if y_max - y_min < 25.0:
        y_min, y_max = y_max - 25.0, y_max + 2.0

    elems = [
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="width:100%;background:#0f172a;border-radius:8px;">'
    ]
    for fq, lbl in [(20, "20"), (50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1k"), (2000, "2k"), (5000, "5k"), (10000, "10k"), (20000, "20k")]:
        px = pad + ((np.log10(fq) - x_min) / (x_max - x_min)) * (w - 2 * pad)
        elems.append(f'<line x1="{px:.1f}" y1="{pad}" x2="{px:.1f}" y2="{h-pad}" stroke="#1e293b" stroke-width="1"/>')
        elems.append(f'<text x="{px:.1f}" y="{h-12}" fill="#94a3b8" font-size="10" text-anchor="middle">{lbl}</text>')

    if tol is not None:
        tlf = np.log10(tol.freqs)
        upper = _svg_line_path(tlf, tol.p95_db, x_min, x_max, y_min, y_max, w, h, pad)
        lower = _svg_line_path(tlf[::-1], tol.p05_db[::-1], x_min, x_max, y_min, y_max, w, h, pad)
        elems.append(f'<polygon points="{upper} {lower}" fill="#38bdf8" fill-opacity="0.18"/>')

    if target_db is not None:
        tp = _svg_line_path(logf, target_db, x_min, x_max, y_min, y_max, w, h, pad)
        elems.append(f'<polyline points="{tp}" fill="none" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="5,4"/>')

    fp = _svg_line_path(logf, sim.total_spl_db, x_min, x_max, y_min, y_max, w, h, pad)
    elems.append(f'<polyline points="{fp}" fill="none" stroke="#f8fafc" stroke-width="2.4"/>')
    elems.append(f'<text x="{pad}" y="20" fill="#e2e8f0" font-size="12" font-weight="bold">Frequency Response (dB SPL)</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def _render_z_svg(sim: SimulationResult) -> str:
    w, h, pad = 760, 190, 38
    logf = np.log10(sim.freqs)
    x_min, x_max = float(logf[0]), float(logf[-1])
    y_min, y_max = 0.0, max(float(np.max(sim.total_impedance_ohm)) * 1.15, 25.0)
    elems = [
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="width:100%;background:#0f172a;border-radius:8px;">'
    ]
    zp = _svg_line_path(logf, sim.total_impedance_ohm, x_min, x_max, y_min, y_max, w, h, pad)
    elems.append(f'<polyline points="{zp}" fill="none" stroke="#38bdf8" stroke-width="2.2"/>')
    elems.append(f'<text x="{pad}" y="20" fill="#e2e8f0" font-size="12" font-weight="bold">Impedance Magnitude (Ω) — Min {sim.min_impedance_ohm:.1f} Ω</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def export_design_report_html(
    project: IEMProject,
    sim_result: SimulationResult,
    output_path: Union[str, Path],
    target_name: Optional[str] = None,
    target_offset_db: float = 100.0,
    tolerance_res: Optional[ToleranceResult] = None,
    layout_audit: Optional[LayoutAuditResult] = None,
) -> Path:
    """Export a self-contained offline HTML engineering specification report."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    tgt_db = get_target_curve(target_name, sim_result.freqs, offset_db=target_offset_db) if target_name else None
    stats = compute_target_error_stats(sim_result.freqs, sim_result.total_spl_db, tgt_db) if tgt_db is not None else None

    bom_rows = []
    for ch in project.channels:
        if not ch.enabled:
            continue
        lbl = html.escape(ch.label)
        pol_tag = "[-]" if ch.invert_polarity else "[+]"
        data_tag = f"（{ch.driver.data_status_label}）" if ch.driver.data_status_label else ""
        bom_rows.append(f"<tr><td>{lbl}</td><td>Driver {pol_tag}</td><td>{html.escape(ch.driver.name)}</td><td>{ch.driver.pkg_length_mm:.1f}×{ch.driver.pkg_width_mm:.1f}×{ch.driver.pkg_height_mm:.1f} mm{data_tag}</td></tr>")
        if ch.driver.needs_step_up_transformer:
            bom_rows.append(f"<tr><td>{lbl}</td><td>昇圧トランス</td><td>{html.escape(ch.driver.name)} 用 {ch.driver.transformer_size_label or '（寸法はメーカー資料で確認）'}</td><td>別部品{'' if ch.driver.transformer_size_mm else '・寸法未登録のため3D配置には含まれない'}</td></tr>")
        xo = ch.crossover
        if xo.enabled:
            if xo.series_r_ohm > 0:
                bom_rows.append(f"<tr><td>{lbl}</td><td>Rs</td><td>{xo.series_r_ohm:.3g} Ω</td><td>SMD 0402 / 0603 (1%)</td></tr>")
            if xo.series_c_uf:
                bom_rows.append(f"<tr><td>{lbl}</td><td>Cs</td><td>{xo.series_c_uf:.3g} µF</td><td>MLCC 0603 / 0805 (C0G/X7R)</td></tr>")
            if xo.series_l_mh:
                bom_rows.append(f"<tr><td>{lbl}</td><td>Ls</td><td>{xo.series_l_mh:.3g} mH</td><td>SMD Wirewound</td></tr>")
            if xo.shunt_r_ohm:
                bom_rows.append(f"<tr><td>{lbl}</td><td>Rp</td><td>{xo.shunt_r_ohm:.3g} Ω</td><td>SMD 0402 / 0603 (1%)</td></tr>")
            if xo.shunt_c_uf:
                bom_rows.append(f"<tr><td>{lbl}</td><td>Cp</td><td>{xo.shunt_c_uf:.3g} µF</td><td>MLCC 0603 / 0805 (C0G/X7R)</td></tr>")
            if xo.shunt_l_mh:
                bom_rows.append(f"<tr><td>{lbl}</td><td>Lp</td><td>{xo.shunt_l_mh:.3g} mH</td><td>SMD Wirewound</td></tr>")
            if xo.zobel_r_ohm and xo.zobel_c_uf:
                bom_rows.append(f"<tr><td>{lbl}</td><td>Zobel</td><td>{xo.zobel_r_ohm:.3g} Ω + {xo.zobel_c_uf:.3g} µF</td><td>SMD RC across driver</td></tr>")
            if xo.notch_l_mh and xo.notch_c_uf:
                rn_txt = f"{xo.notch_r_ohm:.3g} Ω + " if xo.notch_r_ohm else ""
                bom_rows.append(f"<tr><td>{lbl}</td><td>Notch</td><td>{rn_txt}{xo.notch_l_mh:.3g} mH + {xo.notch_c_uf:.3g} µF</td><td>Series RLC trap</td></tr>")
        if ch.acoustic.damper_resistance_ohm > 0:
            bom_rows.append(f"<tr><td>{lbl}</td><td>Damper</td><td>{html.escape(ch.acoustic.damper_name)} ({ch.acoustic.damper_resistance_ohm:.0f} Ωa)</td><td>Knowles BF/ED mesh</td></tr>")
        for idx, seg in enumerate(ch.acoustic.tubes, start=1):
            bom_rows.append(f"<tr><td>{lbl}</td><td>Tube #{idx}</td><td>{seg.length_mm:.1f} mm × Ø{seg.inner_diameter_mm:.2f} mm</td><td>Silicone / Acoustic Bore</td></tr>")
        hn = ch.acoustic.helmholtz_notch
        if hn.enabled:
            bom_rows.append(f"<tr><td>{lbl}</td><td>Helmholtz Notch</td><td>Neck Ø{hn.neck_diameter_mm:.2f}×{hn.neck_length_mm:.2f} mm, {hn.cavity_volume_mm3:.1f} mm³</td><td>Side-branch @ {hn.position_ratio:.2f}</td></tr>")
        dc = ch.acoustic.dd_cavity
        if dc.enabled:
            bv_s = f"Ø{dc.back_vent_diameter_mm:.2f}×{dc.back_vent_length_mm:.1f} mm ({dc.back_vent_damping_ohm:.0f} Ωa)" if dc.back_vent_enabled else "Sealed"
            fv_s = f"Ø{dc.front_vent_diameter_mm:.2f}×{dc.front_vent_length_mm:.1f} mm ({dc.front_vent_damping_ohm:.0f} Ωa)" if dc.front_vent_enabled else "Sealed"
            bom_rows.append(
                f"<tr><td>{lbl}</td><td>DD Cavity</td>"
                f"<td>Back {dc.back_volume_mm3:.0f} mm³ [{bv_s}] / Front {dc.front_volume_mm3:.0f} mm³ [{fv_s}]</td>"
                f"<td>Paper {dc.rear_tuning_paper_ohm:.0f} Ωa, Absorber {dc.absorber_fill_ratio*100:.0f}%</td></tr>"
            )
        vt = ch.acoustic.vent
        if vt.enabled:
            bom_rows.append(f"<tr><td>{lbl}</td><td>Vent ({html.escape(vt.vent_type)})</td><td>Ø{vt.vent_diameter_mm:.2f}×{vt.vent_length_mm:.2f} mm, {vt.cavity_volume_mm3:.0f} mm³</td><td>Damp {vt.damping_ohm:.0f} Ωa</td></tr>")
    if project.shared_nozzle.enabled:
        sn = project.shared_nozzle
        bom_rows.append(f"<tr><td>Shared</td><td>Shared Nozzle</td><td>{sn.length_mm:.1f} mm × Ø{sn.inner_diameter_mm:.2f} mm</td><td>Merged exit (Damp {sn.damper_resistance_ohm:.0f} Ωa)</td></tr>")

    stats_html = ""
    if stats:
        band_rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v:+.2f} dB</td></tr>" for k, v in stats["band_means_db"].items())
        stats_html = f"""
        <h2>Target Deviation ({html.escape(target_name or '')})</h2>
        <p>RMSE: <b>{stats['rmse_db']:.2f} dB</b> | Max |Err|: <b>{stats['max_abs_error_db']:.2f} dB</b> | Min |Z|: <b>{sim_result.min_impedance_ohm:.1f} Ω</b> | Peak SPL: <b>{sim_result.peak_spl_db:.1f} dB</b></p>
        <table><tr><th>Band</th><th>Mean Bias</th></tr>{band_rows}</table>
        """

    file_problems = find_measurement_file_problems(project)
    files_html = ""
    if file_problems:
        files_html = (
            '<p style="background:#b45309;color:#fff;padding:8px 12px">⚠ 次の測定ファイルを使えないため、'
            "ドライバの内蔵データで計算しています。<br>" + "<br>".join(html.escape(p) for p in file_problems) + "</p>"
        )

    audit_html = ""
    if layout_audit is not None:
        warn_txt = "OK (no collisions / bounds issues)" if not layout_audit.warnings else "<br>".join(html.escape(w) for w in layout_audit.warnings)
        audit_html = f"<h2>3D Layout Audit</h2><p>{warn_txt}</p>"

    tol_html = ""
    if tolerance_res is not None:
        tol_html = f"<p><b>Monte Carlo Tolerance ({tolerance_res.n_runs} runs):</b> P05–P95 max spread = {tolerance_res.max_spread_db:.2f} dB (mean {tolerance_res.mean_spread_db:.2f} dB)</p>"

    doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>IEM Design Report — {html.escape(project.name)}</title>
<style>
  body {{ font-family: "Segoe UI", sans-serif; background: #0b1220; color: #e2e8f0; margin: 28px auto; max-width: 840px; padding: 0 18px; }}
  h1, h2 {{ color: #93c5fd; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 24px; }}
  th, td {{ border: 1px solid #334155; padding: 6px 10px; text-align: left; font-size: 13px; }}
  th {{ background: #1e293b; }}
  .meta {{ color: #94a3b8; font-size: 13px; }}
</style>
</head>
<body>
  <h1>IEM Design Specification — {html.escape(project.name)}</h1>
  <p class="meta">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Coupler: {html.escape(project.coupler.coupler_type)} ({project.coupler.insertion_depth_mm:.1f} mm) | Temp: {project.environment.temperature_c:.1f} °C | Zout: {project.source_impedance_ohm:.2f} Ω | Cable R: {project.cable.resistance_ohm:.2f} Ω</p>
  {files_html}
  {_render_fr_svg(sim_result, tgt_db, tolerance_res)}
  {tol_html}
  <br>
  {_render_z_svg(sim_result)}
  {stats_html}
  <h2>Bill of Materials (Recommended SMD Sizes)</h2>
  <table><tr><th>Channel</th><th>Part</th><th>Value</th><th>Package / Spec</th></tr>{"".join(bom_rows)}</table>
  {audit_html}
</body>
</html>
"""
    target.write_text(doc, encoding="utf-8")
    return target
