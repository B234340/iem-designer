"""Acoustic, electrical, optimization, PEQ, layout, and exporter engine."""

from .acoustics import (
    air_properties,
    coupler_load_admittance,
    evaluate_acoustic_path,
    evaluate_shared_nozzle_transfer,
    evaluate_vent_transfer,
    solve_merged_junction,
    vent_helmholtz_hz,
)
from .audition import (
    design_complex_iem_fir,
    design_minimum_phase_fir,
    generate_pink_noise,
    play_wav_async,
    render_audition_wav,
    stop_playback,
)
from .circuit import driver_impedance, evaluate_channel_circuit, snap_to_e_series
from .diagnostics import PolarityCandidate, ToleranceResult, find_optimal_polarities, run_monte_carlo_tolerance
from .exporters import export_bom_csv, export_simulation_fr_txt, export_spice_netlist
from .io_measurements import (
    load_cad_template_summary,
    load_fr_file,
    load_step_summary,
    load_stl_summary,
    smooth_fr,
)
from .layout import (
    LayoutAuditResult,
    audit_driver_layout,
    auto_pack_drivers,
    bezier_curve_length_mm,
    compute_bezier_bore_points,
    estimate_internal_cavity_volume_mm3,
    export_fusion360_script,
    export_layout_guide_stl,
)
from .measurement_capture import compute_lr_matching, deconvolve_sweep_to_fr, generate_log_sweep
from .optimizer import OptimizationResult, optimize_crossover_to_target
from .peak_sculpting import (
    DetectedPeak,
    PeakEditSpec,
    PeakSculptResult,
    RegionEditSpec,
    build_sculpted_target_fr,
    detect_fr_peaks,
    reoptimize_for_peak_edits,
)
from .peq import PEQBand, evaluate_peq_response_db, fit_peq_to_target, format_equalizer_apo
from .replicator import (
    ReplicationResult,
    recommend_driver_architecture,
    replicate_iem_from_fr,
    snap_to_knowles_damper,
)
from .report import export_design_report_html
from .synthesizer import (
    SimulationResult,
    base_driver_response,
    compute_target_error_stats,
    simulate_project,
)

__all__ = [
    "DetectedPeak",
    "LayoutAuditResult",
    "OptimizationResult",
    "PEQBand",
    "PeakEditSpec",
    "PeakSculptResult",
    "RegionEditSpec",
    "ReplicationResult",
    "SimulationResult",
    "air_properties",
    "audit_driver_layout",
    "base_driver_response",
    "build_sculpted_target_fr",
    "compute_target_error_stats",
    "coupler_load_admittance",
    "detect_fr_peaks",
    "driver_impedance",
    "evaluate_acoustic_path",
    "evaluate_channel_circuit",
    "evaluate_peq_response_db",
    "evaluate_shared_nozzle_transfer",
    "evaluate_vent_transfer",
    "export_bom_csv",
    "export_layout_guide_stl",
    "export_simulation_fr_txt",
    "export_spice_netlist",
    "fit_peq_to_target",
    "format_equalizer_apo",
    "load_cad_template_summary",
    "load_fr_file",
    "load_step_summary",
    "load_stl_summary",
    "optimize_crossover_to_target",
    "reoptimize_for_peak_edits",
    "replicate_iem_from_fr",
    "simulate_project",
    "smooth_fr",
    "snap_to_e_series",
    "snap_to_knowles_damper",
    "solve_merged_junction",
    "vent_helmholtz_hz",
]
