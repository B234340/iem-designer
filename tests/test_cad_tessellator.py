"""Tests for exact OpenCASCADE (gmsh) B-Rep tessellation and disk caching."""

from pathlib import Path

import numpy as np

from iem_designer.engine.cad_tessellator import tessellate_step_exact


def test_exact_step_tessellation_and_cache():
    step_path = Path(__file__).resolve().parents[1] / "assets" / "templates" / "IEM.step"
    assert step_path.is_file()

    m1 = tessellate_step_exact(step_path, curvature_pts=24, use_cache=True)
    assert m1["triangle_count"] > 2000
    assert m1["edge_count"] > 100
    assert m1["vertices"].ndim == 2 and m1["vertices"].shape[1] == 3
    assert m1["normals"].shape == m1["vertices"].shape
    norms = np.linalg.norm(m1["normals"], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    # Second call should hit cache
    m2 = tessellate_step_exact(step_path, curvature_pts=24, use_cache=True)
    assert m2["cache_hit"] is True
    assert m2["triangle_count"] == m1["triangle_count"]
