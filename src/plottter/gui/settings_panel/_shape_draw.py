"""_ShapeDrawMixin — shape drawing tool handlers."""

from __future__ import annotations


class _ShapeDrawMixin:
    """Mixin for shape drawing tool handlers."""

    def _on_sd_fill_changed(self, _index: int = 0) -> None:
        """Show/hide fill spacing and angle controls based on the selected fill type."""
        fill_text = self._sd_fill_combo.currentText()
        has_fill = fill_text != "None"
        from plottter.processing.fill import ANGLED_FILL_STYLES
        has_angle = fill_text in ANGLED_FILL_STYLES
        self._sd_fill_spacing_label.setVisible(has_fill)
        self._sd_fill_spacing_spin.setVisible(has_fill)
        self._sd_fill_angle_label.setVisible(has_angle)
        self._sd_fill_angle_spin.setVisible(has_angle)

    def _on_sd_tool_changed(self, _index: int = 0) -> None:
        """Handle shape drawing tool combo change: update canvas tool."""
        if self._canvas_ref is None or self._current_mode != "Shape Drawing":
            return
        tool_text = self._sd_tool_combo.currentText()
        tool = self._SD_TOOL_MAP.get(tool_text, "rectangle")
        self._canvas_ref.set_shape_draw_tool(tool)

    def _on_shape_drawn(self, polyline: list) -> None:
        """Handle a completed shape from the canvas.

        Applies Chaikin smoothing (if requested), generates fill polylines
        based on the selected fill type, and appends all resulting polylines
        to the target layer (not replacing existing paths).
        """
        if not polyline or len(polyline) < 2:
            return

        # Apply Chaikin smoothing to the shape outline
        smooth_passes = self._sd_smooth_spin.value()
        if smooth_passes > 0:
            try:
                from plottter.generators.contour import _chaikin_smooth
                is_closed = polyline[0] == polyline[-1]
                polyline = _chaikin_smooth(list(polyline), smooth_passes, closed=is_closed)
                # Re-close if it was closed and smoothing opened it
                if is_closed and len(polyline) >= 2 and polyline[0] != polyline[-1]:
                    polyline.append(polyline[0])
            except Exception:
                pass  # smoothing is best-effort

        new_paths: list = []

        # Stroke (outline) polyline
        if self._sd_stroke_check.isChecked():
            new_paths.append(list(polyline))

        # Fill polylines (only meaningful for closed shapes)
        fill_text = self._sd_fill_combo.currentText()
        is_closed_shape = len(polyline) >= 3 and polyline[0] == polyline[-1]

        if fill_text != "None" and is_closed_shape:
            from plottter.processing.fill import fill_closed_paths
            try:
                new_paths.extend(fill_closed_paths(
                    [polyline],
                    fill_text,
                    self._sd_fill_spacing_spin.value(),
                    self._sd_fill_angle_spin.value(),
                ))
            except Exception:
                pass  # fill is best-effort; always at least keep the stroke

        if not new_paths:
            return

        # Get the target layer
        layer_id = self._sd_target_layer_combo.currentData()
        if not layer_id:
            return

        self._controller.add_paths_to_layer(layer_id, new_paths, "Draw Shape")
