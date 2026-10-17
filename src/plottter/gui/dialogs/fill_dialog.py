"""FillSettingsDialog — parameter dialog for the Fill Closed Paths tool."""

from __future__ import annotations

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from plottter.models.path import Polyline
from plottter.processing.fill import ANGLED_FILL_STYLES, FILL_STYLES, split_closed_paths

#: "Match pen" spacing as a fraction of the layer's pen width: a little under
#: one width, so neighbouring fill lines overlap slightly.
PEN_SPACING_FACTOR = 0.8


class FillSettingsDialog(QDialog):
    """Modal dialog for configuring Tools → Fill Closed Paths….

    Parameters
    ----------
    paths:
        The paths from the active layer (used to count closed / open paths).
    pen_width_mm:
        The layer's pen width, if it has one — enables "Match pen".
    parent:
        Optional parent widget.
    """

    _SETTINGS_GROUP = "tools/fill"

    #: Output label → mode passed to the caller.
    OUTPUT_MODES = {
        "Add fill to layer": "add",
        "Replace outlines with fill": "replace",
        "Put fill on a new layer": "new_layer",
    }

    def __init__(
        self,
        paths: list[Polyline],
        parent: QWidget | None = None,
        pen_width_mm: float | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Fill Closed Paths")
        self.setMinimumWidth(380)

        self._paths = paths

        settings = QSettings("Plottter", "Plottter")
        settings.beginGroup(self._SETTINGS_GROUP)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        layout.addLayout(form)

        # Style
        self._style_combo = QComboBox()
        self._style_combo.addItems(list(FILL_STYLES))
        idx = self._style_combo.findText(settings.value("style", "Solid (Adaptive)", type=str))
        if idx >= 0:
            self._style_combo.setCurrentIndex(idx)
        self._style_combo.setToolTip(
            "Solid: dense horizontal lines.\n"
            "Solid (Adaptive): perimeter rings that follow the edge, then one\n"
            "continuous zigzag — a solid look with far fewer pen lifts.\n"
            "Hatching / Cross-hatch: visible line texture at the chosen angle.\n"
            "Concentric: inward copies of the outline."
        )
        form.addRow("Style:", self._style_combo)

        # Spacing
        self._spacing_spin = QDoubleSpinBox()
        self._spacing_spin.setRange(0.1, 5.0)
        self._spacing_spin.setSingleStep(0.05)
        self._spacing_spin.setDecimals(2)
        self._spacing_spin.setSuffix(" mm")
        self._spacing_spin.setToolTip(
            "Distance between fill lines. About your pen's line width gives a solid look."
        )
        self._spacing_spin.setValue(settings.value("spacing_mm", 0.4, type=float))
        spacing_row = QHBoxLayout()
        spacing_row.addWidget(self._spacing_spin, 1)
        self._match_pen_btn = QPushButton("Match pen")
        if pen_width_mm:
            match = round(PEN_SPACING_FACTOR * pen_width_mm, 2)
            self._match_pen_btn.setToolTip(
                f"Set the spacing to {PEN_SPACING_FACTOR:g} × this layer's {pen_width_mm:g} mm pen "
                f"= {match:g} mm, so neighbouring lines overlap slightly."
            )
            self._match_pen_btn.clicked.connect(lambda: self._spacing_spin.setValue(match))
        else:
            self._match_pen_btn.setEnabled(False)
            self._match_pen_btn.setToolTip(
                "This layer has no pen width — set one with Set Pen… in the layer\n"
                "panel's right-click menu."
            )
        spacing_row.addWidget(self._match_pen_btn)
        form.addRow("Spacing:", spacing_row)

        # Angle
        self._angle_spin = QDoubleSpinBox()
        self._angle_spin.setRange(0.0, 180.0)
        self._angle_spin.setSingleStep(5.0)
        self._angle_spin.setDecimals(1)
        self._angle_spin.setSuffix("°")
        self._angle_spin.setToolTip("Direction of the fill lines (0 = horizontal).")
        self._angle_spin.setValue(settings.value("angle_deg", 45.0, type=float))
        self._angle_label = QLabel("Angle:")
        form.addRow(self._angle_label, self._angle_spin)

        # Perimeter rings (Solid (Adaptive) only)
        self._rings_spin = QSpinBox()
        self._rings_spin.setRange(0, 10)
        self._rings_spin.setToolTip(
            "Inward rings that trace each shape's edge before the zigzag core.\n"
            "1 gives a crisp edge; 0 is a bare zigzag."
        )
        self._rings_spin.setValue(settings.value("rings", 1, type=int))
        self._rings_label = QLabel("Perimeter rings:")
        form.addRow(self._rings_label, self._rings_spin)

        # Closing tolerance
        self._close_tol_spin = QDoubleSpinBox()
        self._close_tol_spin.setRange(0.0, 2.0)
        self._close_tol_spin.setSingleStep(0.05)
        self._close_tol_spin.setDecimals(2)
        self._close_tol_spin.setSuffix(" mm")
        self._close_tol_spin.setToolTip(
            "A path whose start and end are at most this far apart counts as\n"
            "closed and is filled. Raise it for hand-drawn loops that don't quite meet."
        )
        self._close_tol_spin.setValue(settings.value("close_tol_mm", 0.05, type=float))
        form.addRow("Close gaps up to:", self._close_tol_spin)

        # Output
        self._output_combo = QComboBox()
        self._output_combo.addItems(list(self.OUTPUT_MODES))
        idx = self._output_combo.findText(settings.value("output", "Add fill to layer", type=str))
        if idx >= 0:
            self._output_combo.setCurrentIndex(idx)
        self._output_combo.setToolTip(
            "Add: keep everything and add the fill lines.\n"
            "Replace: drop the closed outlines, keep open paths, add the fill.\n"
            "New layer: leave this layer alone and put the fill on a new layer\n"
            "(so it can be drawn with a different pen)."
        )
        form.addRow("Output:", self._output_combo)

        settings.endGroup()

        # Summary label
        self._summary_label = QLabel()
        self._summary_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)

        # Buttons
        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._buttons.accepted.connect(self._on_accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        self._style_combo.currentTextChanged.connect(self._update_visibility)
        self._close_tol_spin.valueChanged.connect(self._update_summary)

        self._update_visibility()
        self._update_summary()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_visibility(self, *_args) -> None:
        style = self._style_combo.currentText()
        has_angle = style in ANGLED_FILL_STYLES
        self._angle_label.setVisible(has_angle)
        self._angle_spin.setVisible(has_angle)
        has_rings = style == "Solid (Adaptive)"
        self._rings_label.setVisible(has_rings)
        self._rings_spin.setVisible(has_rings)

    def _update_summary(self, *_args) -> None:
        closed, open_ = split_closed_paths(self._paths, self._close_tol_spin.value())
        if closed:
            text = f"{len(closed)} closed path(s) will be filled"
            if open_:
                text += f" · {len(open_)} open path(s) left as-is"
        else:
            text = (
                "No closed paths on this layer. A path counts as closed when its "
                "start and end points meet (within the gap tolerance)."
            )
        self._summary_label.setText(text)
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setEnabled(bool(closed))

    def _on_accept(self) -> None:
        settings = QSettings("Plottter", "Plottter")
        settings.beginGroup(self._SETTINGS_GROUP)
        settings.setValue("style", self._style_combo.currentText())
        settings.setValue("spacing_mm", self._spacing_spin.value())
        settings.setValue("angle_deg", self._angle_spin.value())
        settings.setValue("rings", self._rings_spin.value())
        settings.setValue("close_tol_mm", self._close_tol_spin.value())
        settings.setValue("output", self._output_combo.currentText())
        settings.endGroup()
        self.accept()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_params(self) -> dict:
        """Keyword arguments for :func:`plottter.processing.fill.fill_closed_paths`."""
        return {
            "style": self._style_combo.currentText(),
            "spacing_mm": self._spacing_spin.value(),
            "angle_deg": self._angle_spin.value(),
            "rings": self._rings_spin.value(),
            "close_tol_mm": self._close_tol_spin.value(),
        }

    def get_output_mode(self) -> str:
        """``"add"``, ``"replace"`` or ``"new_layer"``."""
        return self.OUTPUT_MODES[self._output_combo.currentText()]
