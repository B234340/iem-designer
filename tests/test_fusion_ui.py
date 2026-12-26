"""Tests for Fusion-style workbench: browser tree, ribbon, workspace modes, themes, ViewCube, Undo/Redo."""

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from iem_designer.ui.main_window import MainWindow


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_fusion_workbench_layout_modes_and_theme():
    _app()
    w = MainWindow(language="ja")
    assert w.browser_tree.tree.topLevelItemCount() == 4
    assert w.main_3d_view is not None

    # Render central 3D view with ViewCube buttons offscreen
    w.main_3d_view.resize(640, 360)
    w.main_3d_view.set_selected_channel_id(w.project.channels[0].id)
    img = QImage(640, 360, QImage.Format.Format_ARGB32)
    w.main_3d_view.render(img)
    assert not img.isNull()

    # Switch workspace proportions and themes
    for mode in ("3d", "plot", "split"):
        w.set_workspace_mode(mode)
    w.set_theme("light")
    w.set_theme("dark")


def test_fusion_browser_toggle_and_undo_redo():
    _app()
    w = MainWindow(language="ja")
    assert w.project.channels[0].enabled is True

    # Toggle channel 0 off via browser handler -> pushes Undo
    w._on_browser_channel_toggled(0, False)
    assert w.project.channels[0].enabled is False
    assert w.act_tb_undo.isEnabled()

    # Undo restores enabled=True
    w.undo_project()
    assert w.project.channels[0].enabled is True
    assert w.act_tb_redo.isEnabled()

    # Redo reapplies enabled=False
    w.redo_project()
    assert w.project.channels[0].enabled is False


def test_fusion_move_hud_and_3axis_rotation_roundtrip(tmp_path):
    from iem_designer.models import IEMProject

    _app()
    w = MainWindow(language="ja")
    assert w.act_tb_move.isChecked() is False
    assert w.transform_hud.isHidden() is True
    assert w.main_3d_view.gizmo_enabled is False

    # Toggle Move HUD on -> selects first driver, shows 3-axis gizmo and floating HUD
    w.act_tb_move.setChecked(True)
    assert w.transform_hud.isHidden() is False
    assert w.main_3d_view.gizmo_enabled is True
    ch = w.project.channels[0]
    assert w.main_3d_view._selected_channel_id == ch.id

    # Edit 3-axis position and 3-axis rotation via HUD spinboxes
    w.transform_hud.spin_x.setValue(12.25)
    w.transform_hud.spin_y.setValue(14.5)
    w.transform_hud.spin_z.setValue(5.75)
    w.transform_hud.spin_rx.setValue(15.0)
    w.transform_hud.spin_ry.setValue(-22.5)
    w.transform_hud.spin_rz.setValue(30.0)

    assert ch.placement.x_mm == 12.25
    assert ch.placement.y_mm == 14.5
    assert ch.placement.z_mm == 5.75
    assert ch.placement.rot_x_deg == 15.0
    assert ch.placement.rot_y_deg == -22.5
    assert ch.placement.yaw_deg == 30.0

    # Verify JSON round-trip preserves 3-axis rotation
    out = tmp_path / "rot_test.iem.json"
    w.project.save_json(out)
    loaded = IEMProject.load_json(out)
    assert loaded.channels[0].placement.rot_x_deg == 15.0
    assert loaded.channels[0].placement.rot_y_deg == -22.5
    assert loaded.channels[0].placement.yaw_deg == 30.0

    # Reset rotation zeroes Rx / Ry / Rz
    w.transform_hud.btn_reset_rot.click()
    assert ch.placement.rot_x_deg == 0.0
    assert ch.placement.rot_y_deg == 0.0
    assert ch.placement.yaw_deg == 0.0

    # Exit Move mode via Esc handler -> hides gizmo & HUD
    w._exit_move_mode()
    assert w.act_tb_move.isChecked() is False
    assert w.main_3d_view.gizmo_enabled is False
    assert w.transform_hud.isHidden() is True

    # Right-click / Browser Tree "移動 / 回転 (M)" on channel 1
    w._start_move_for_channel_index(1)
    assert w.act_tb_move.isChecked() is True
    assert w.main_3d_view.gizmo_enabled is True
    assert w.main_3d_view._selected_channel_id == w.project.channels[1].id
    assert w.transform_hud.current_channel_id() == w.project.channels[1].id


def test_fusion_workflow_selection_autofr_status_and_boresync():
    _app()
    w = MainWindow(language="ja")
    assert w.inspector_dock.isHidden() is True
    assert w.plot_dock.isHidden() is True
    assert "選択モード" in w.lbl_mode_badge.text()

    # Clicking a driver in 3D selects it cleanly WITHOUT popping open the inspector
    ch0 = w.project.channels[0]
    w._on_3d_driver_selected(ch0.id)
    assert w.inspector_dock.isHidden() is True

    # Opening an acoustic inspector tab automatically shows the FR/Z graph
    w._open_inspector_tab(0)
    assert w.inspector_dock.isHidden() is False
    assert w.plot_dock.isHidden() is False

    # Status bar mode badge switches to Move mode
    w.act_tb_move.setChecked(True)
    assert "移動モード" in w.lbl_mode_badge.text()
    w._exit_move_mode()
    assert "選択モード" in w.lbl_mode_badge.text()

    # Section cut toggle enables mid-plane cutaway and disables X-ray automatically
    assert w.main_3d_view.section_mode is False
    w.act_tb_section.trigger()
    assert w.main_3d_view.section_mode is True
    assert w.main_3d_view.xray_mode is False
    w.act_tb_section.trigger()
    assert w.main_3d_view.section_mode is False

    # Real-time 3D -> bore length auto-sync
    assert w.transform_hud.chk_auto_sync_bore.isChecked() is True
    old_len = ch0.acoustic.tubes[0].length_mm
    ch0.placement.z_mm = 1.0  # move far away from nozzle
    w._on_3d_driver_moved(ch0.id)
    w._on_layout_refresh_timeout()
    new_len = ch0.acoustic.tubes[0].length_mm
    assert new_len != old_len and new_len > 5.0


def test_viewpoint_aligned_free_drag_matches_cursor_1_to_1():
    import numpy as np
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    _app()
    w = MainWindow(language="ja")
    v = w.main_3d_view
    v.resize(1000, 800)
    v.set_move_mode(True)
    ch = w.project.channels[1]
    v.set_selected_channel_id(ch.id)
    p_orig = (ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm)

    for az, el in ((38.0, 24.0), (0.0, 89.0), (0.0, 0.0), (180.0, 0.0), (-90.0, 0.0), (90.0, 0.0)):
        ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm = p_orig
        v.set_view(az, el)
        s0 = np.array(v._project_point_screen(np.array(p_orig)))
        start_pt = QPointF(float(s0[0]), float(s0[1]))
        end_pt = QPointF(float(s0[0] + 40.0), float(s0[1] - 30.0))

        # Populate screen handle at center
        v._gizmo_screen_handles = {"free": [(float(s0[0]), float(s0[1]))]}
        v.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, start_pt, start_pt, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        v.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, end_pt, end_pt, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        v.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, end_pt, end_pt, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))

        s1 = np.array(v._project_point_screen(np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm])))
        err = np.linalg.norm((s1 - s0) - np.array([40.0, -30.0]))
        assert err <= 1.5, f"View ({az}, {el}) drag mismatch: delta={s1 - s0}, err={err:.2f} px"


def test_nozzle_plane_pick_mode_ray_and_undo():
    import numpy as np
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from iem_designer.data import create_default_project
    from iem_designer.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow(create_default_project())
    v = win.main_3d_view
    v.resize(800, 600)

    # Verify _screen_to_world_ray is the exact inverse of _project_point_screen
    for az, el in ((38.0, 24.0), (0.0, 0.0), (90.0, 35.0)):
        v.azimuth_deg = az
        v.elevation_deg = el
        test_pt = np.array([5.5, 8.2, 16.4], dtype=float)
        sx, sy = v._project_point_screen(test_pt)
        ro, rd = v._screen_to_world_ray(QPointF(sx, sy))
        t = float(np.dot(test_pt - ro, rd))
        closest = ro + t * rd
        assert np.linalg.norm(closest - test_pt) < 1e-4, f"Ray round-trip failed for ({az}, {el})"

    # Toggle plane-pick mode and apply a picked plane with Undo support
    orig_exit = list(win.project.shell.nozzle_exit_mm)
    orig_norm = list(win.project.shell.nozzle_normal_mm)

    win.act_tb_plane_pick.setChecked(True)
    assert v.plane_pick_mode is True
    assert win.act_tb_move.isChecked() is False

    new_exit = [4.10, 6.20, 18.00]
    new_norm = [0.0, 0.0, 1.0]
    win._on_nozzle_plane_picked(new_exit, new_norm)
    assert win.act_tb_plane_pick.isChecked() is False
    assert v.plane_pick_mode is False
    assert win.project.shell.nozzle_exit_mm == new_exit
    assert win.project.shell.nozzle_normal_mm == new_norm

    win.undo_project()
    assert win.project.shell.nozzle_exit_mm == orig_exit
    assert win.project.shell.nozzle_normal_mm == orig_norm
    win.close()
    _ = app


def test_ctrl_click_multiselect_way_share_separate_and_adjacent():
    import numpy as np
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from iem_designer.data import create_default_project
    from iem_designer.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow(create_default_project())
    v = win.main_3d_view
    v.resize(800, 600)

    c0, c1, c2 = win.project.channels[0], win.project.channels[1], win.project.channels[2]
    # Populate projected screen centers
    v._last_screen_centers = {
        ch.id: v._project_point_screen(np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm]))
        for ch in (c0, c1, c2)
    }

    # Click c1, then Ctrl+Click c2
    p1 = QPointF(*v._last_screen_centers[c1.id])
    p2 = QPointF(*v._last_screen_centers[c2.id])
    v.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, p1, p1, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    v.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, p1, p1, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    v.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, p2, p2, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier))
    v.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, p2, p2, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier))

    assert v._selected_channel_ids == [c1.id, c2.id]
    assert win._selected_channel_ids == [c1.id, c2.id]

    # Share Way -> Separate Way -> Undo
    win._share_way_for_ids([c1.id, c2.id])
    assert c1.acoustic.merge_group == "Way 1"
    assert c2.acoustic.merge_group == "Way 1"

    win._snap_adjacent_for_ids([c1.id, c2.id], "side")
    dist = np.linalg.norm(
        np.array([c2.placement.x_mm, c2.placement.y_mm, c2.placement.z_mm])
        - np.array([c1.placement.x_mm, c1.placement.y_mm, c1.placement.z_mm])
    )
    assert dist < 5.0

    win._separate_way_for_ids([c1.id, c2.id])
    assert c1.acoustic.merge_group == "Direct"
    assert c2.acoustic.merge_group == "Direct"

    win.undo_project()
    assert win.project.channels[1].acoustic.merge_group == "Way 1"
    win.close()
    _ = app

