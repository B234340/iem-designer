"""Exact OpenCASCADE B-Rep tessellation via gmsh with smooth per-face vertex normals & edges.

Splits vertices along B-Rep face boundaries so sharp edges (nozzle lip, faceplate seam)
remain crisp while curved freeform surfaces receive area-weighted smooth normals.
Results are cached to disk as `.npz` keyed by path, file size, mtime, and curvature setting.
"""

import hashlib
import tempfile
from pathlib import Path
from typing import Union

import numpy as np

CACHE_DIR = Path(tempfile.gettempdir()) / "iem_designer_mesh_cache"


def _cache_path(step_path: Path, curvature_pts: int) -> Path:
    stat = step_path.stat()
    key = f"{step_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{curvature_pts}|v1"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"step_{digest}.npz"


def tessellate_step_exact(
    path: Union[str, Path],
    curvature_pts: int = 24,
    use_cache: bool = True,
) -> dict:
    """Tessellate an ISO-10303-21 STEP file using gmsh's bundled OpenCASCADE kernel.

    Returns dict with:
        - `vertices`: ndarray (N, 3) float32
        - `normals`: ndarray (N, 3) float32 (unit length, smooth per B-Rep face)
        - `faces`: ndarray (M, 3) uint32 (indices into `vertices`)
        - `feature_edges`: ndarray (E, 2, 3) float32 (B-Rep curve edge segments)
        - `bounds_min`, `bounds_max`, `dimensions_mm`, `center_mm`
        - `triangle_count`, `edge_count`, `cache_hit`
    """
    step_path = Path(path)
    if not step_path.is_file():
        raise FileNotFoundError(f"STEP file not found: {step_path}")

    cpath = _cache_path(step_path, curvature_pts)
    if use_cache and cpath.is_file():
        data = np.load(cpath)
        verts = data["vertices"]
        norms = data["normals"]
        faces = data["faces"]
        edges = data["feature_edges"]
        b_min = verts.min(axis=0).astype(np.float64)
        b_max = verts.max(axis=0).astype(np.float64)
        return {
            "vertices": verts,
            "normals": norms,
            "faces": faces,
            "feature_edges": edges,
            "bounds_min": b_min.tolist(),
            "bounds_max": b_max.tolist(),
            "dimensions_mm": (b_max - b_min).tolist(),
            "center_mm": (0.5 * (b_min + b_max)).tolist(),
            "triangle_count": int(len(faces)),
            "edge_count": int(len(edges)),
            "cache_hit": True,
        }

    import gmsh  # type: ignore[import-untyped]

    already_init = gmsh.isInitialized()
    if not already_init:
        gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("iem_step")
        gmsh.model.occ.importShapes(str(step_path))
        gmsh.model.occ.synchronize()

        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", float(curvature_pts))
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.05)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 1.2)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.ToleranceInitialDelaunay", 1e-6)
        gmsh.option.setNumber("Geometry.Tolerance", 1e-4)

        # MeshAdapt (1) is most robust for organic Fusion B-Spline shells; fall back to Delaunay (5)
        last_err: Exception | None = None
        for algo in (1, 5, 6):
            try:
                gmsh.model.mesh.clear()
                gmsh.option.setNumber("Mesh.Algorithm", algo)
                gmsh.model.mesh.generate(2)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise last_err

        # Global node coordinate lookup
        all_node_tags, all_coords, _ = gmsh.model.mesh.getNodes()
        node_map: dict[int, int] = {int(t): i for i, t in enumerate(all_node_tags)}
        coords_arr = np.asarray(all_coords, dtype=np.float64).reshape(-1, 3)

        # Per B-Rep surface (dim=2): split vertices across surfaces so sharp seams stay crisp
        vert_chunks: list[np.ndarray] = []
        norm_chunks: list[np.ndarray] = []
        face_chunks: list[np.ndarray] = []
        vert_offset = 0

        for dim, tag in gmsh.model.getEntities(2):
            elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim, tag)
            tri_nodes_list: list[np.ndarray] = []
            for et, en in zip(elem_types, elem_node_tags):
                if et == 2:  # 3-node triangle
                    tri_nodes_list.append(np.asarray(en, dtype=np.int64).reshape(-1, 3))
            if not tri_nodes_list:
                continue
            tri_tags = np.vstack(tri_nodes_list)

            # Map global tags -> local surface vertex indices
            uniq_tags, inverse = np.unique(tri_tags, return_inverse=True)
            local_faces = inverse.reshape(-1, 3).astype(np.uint32)
            local_coords = np.array([coords_arr[node_map[int(t)]] for t in uniq_tags], dtype=np.float64)

            # Area-weighted smooth vertex normals within this B-Rep surface
            v0 = local_coords[local_faces[:, 0]]
            v1 = local_coords[local_faces[:, 1]]
            v2 = local_coords[local_faces[:, 2]]
            face_normals = np.cross(v1 - v0, v2 - v0)

            local_norms = np.zeros_like(local_coords)
            np.add.at(local_norms, local_faces[:, 0], face_normals)
            np.add.at(local_norms, local_faces[:, 1], face_normals)
            np.add.at(local_norms, local_faces[:, 2], face_normals)
            lengths = np.linalg.norm(local_norms, axis=1, keepdims=True)
            local_norms = np.where(lengths > 1e-12, local_norms / np.maximum(lengths, 1e-12), np.array([0.0, 0.0, 1.0]))

            vert_chunks.append(local_coords.astype(np.float32))
            norm_chunks.append(local_norms.astype(np.float32))
            face_chunks.append(local_faces + np.uint32(vert_offset))
            vert_offset += len(local_coords)

        if not vert_chunks:
            raise ValueError(f"OpenCASCADE produced zero surface triangles for {step_path}")

        vertices = np.vstack(vert_chunks)
        normals = np.vstack(norm_chunks)
        faces = np.vstack(face_chunks)

        # Extract B-Rep 1D feature edge segments (for crisp Fusion-style black edge lines)
        edge_segs: list[np.ndarray] = []
        for dim, tag in gmsh.model.getEntities(1):
            elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim, tag)
            for et, en in zip(elem_types, elem_node_tags):
                if et == 1:  # 2-node line element
                    ln = np.asarray(en, dtype=np.int64).reshape(-1, 2)
                    p0 = np.array([coords_arr[node_map[int(t)]] for t in ln[:, 0]], dtype=np.float32)
                    p1 = np.array([coords_arr[node_map[int(t)]] for t in ln[:, 1]], dtype=np.float32)
                    edge_segs.append(np.stack([p0, p1], axis=1))
        feature_edges = (
            np.vstack(edge_segs).astype(np.float32) if edge_segs else np.zeros((0, 2, 3), dtype=np.float32)
        )
    finally:
        gmsh.model.remove()
        if not already_init:
            gmsh.finalize()

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cpath,
            vertices=vertices,
            normals=normals,
            faces=faces,
            feature_edges=feature_edges,
        )

    b_min = vertices.min(axis=0).astype(np.float64)
    b_max = vertices.max(axis=0).astype(np.float64)
    return {
        "vertices": vertices,
        "normals": normals,
        "faces": faces,
        "feature_edges": feature_edges,
        "bounds_min": b_min.tolist(),
        "bounds_max": b_max.tolist(),
        "dimensions_mm": (b_max - b_min).tolist(),
        "center_mm": (0.5 * (b_min + b_max)).tolist(),
        "triangle_count": int(len(faces)),
        "edge_count": int(len(feature_edges)),
        "cache_hit": False,
    }
