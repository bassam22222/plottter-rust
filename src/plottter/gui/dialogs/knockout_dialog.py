"""KnockoutDialog — parameter dialog for Tools → Trim Under Layers…."""

from __future__ import annotations

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from plottter.models import Layer


class KnockoutDialog(QDialog):
    """Modal dialog: trim the *target* layer where the ticked layers draw.

    Parameters
    ----------
    layers:
        All project layers, in stack order (first = plotted first).
    target_id:
        The layer being trimmed (the selected layer).
    default_pen_width_mm:
        Initial pen width when none is remembered (View → Preview Pen Width).
    parent:
        Optional parent widget.
    """

    _SETTINGS_GROUP = "tools/knockout"

    #: Coverage label → model name for :func:`coverage_region`.
    COVERAGE = {
        "Their lines": "Lines",
        "Their closed shapes (whole area)": "Shapes",
    }
    #: Keep label → ``keep`` for :func:`trim_paths`.
    KEEP = {
        "Remove what's under them": "outside",
        "Keep only what's under them": "inside",
    }

    def __init__(
        self,
        layers: list[Layer],
        target_id: str,
        default_pen_width_mm: float = 0.3,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Trim Under Layers")
        self.setMinimumWidth(420)

        target = next(l for l in layers if l.id == target_id)
        target_index = next(i for i, l in enumerate(layers) if l.id == target_id)

        settings = QSettings("Plottter", "Plottter")
        settings.beginGroup(self._SETTINGS_GROUP)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        header = QLabel(
            f"Trim <b>{target.name}</b> where the layers ticked below draw, so the "
            "two pens never put ink on top of each other."
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        # Cover layers
        self._layer_list = QListWidget()
        for i, layer in enumerate(layers):
            if layer.id == target_id:
                continue
            width = f" · {layer.pen_width_mm:g} mm" if layer.pen_width_mm else ""
            item = QListWidgetItem(
                self._swatch(layer.color), f"{layer.name}  ({layer.path_count()} paths{width})"
            )
            item.setData(Qt.ItemDataRole.UserRole, layer.id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            # Default: layers plotted after the target (lower in the list),
            # i.e. the ink that lands on top of it.
            on_top = i > target_index and layer.visible and layer.paths
            item.setCheckState(Qt.CheckState.Checked if on_top else Qt.CheckState.Unchecked)
            self._layer_list.addItem(item)
        self._layer_list.setToolTip(
            "Layers lower in the layer list are plotted later, on top of this one —\n"
            "they're ticked by default."
        )
        layout.addWidget(QLabel("Where these layers draw:"))
        layout.addWidget(self._layer_list)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        layout.addLayout(form)

        self._coverage_combo = QComboBox()
        self._coverage_combo.addItems(list(self.COVERAGE))
        idx = self._coverage_combo.findText(settings.value("coverage", "Their lines", type=str))
        if idx >= 0:
            self._coverage_combo.setCurrentIndex(idx)
        self._coverage_combo.setToolTip(
            "Their lines: trim only where their strokes actually are (a hatched\n"
            "layer lets this one show between its lines).\n"
            "Their closed shapes: trim the whole inside of every closed shape —\n"
            "text, filled blocks, buildings — however it's filled. Open paths\n"
            "on those layers are ignored."
        )
        form.addRow("Under:", self._coverage_combo)

        self._pen_spin = QDoubleSpinBox()
        self._pen_spin.setRange(0.05, 5.0)
        self._pen_spin.setSingleStep(0.05)
        self._pen_spin.setDecimals(2)
        self._pen_spin.setSuffix(" mm")
        self._pen_spin.setToolTip(
            "Line width used for layers that have no pen width of their own\n"
            "(set one with Set Pen… in the layer panel). Layers with one use it:\n"
            "the lines stay half of each pen's width plus the gap apart."
        )
        self._pen_spin.setValue(settings.value("pen_width_mm", default_pen_width_mm, type=float))
        form.addRow("Default pen width:", self._pen_spin)

        self._gap_spin = QDoubleSpinBox()
        self._gap_spin.setRange(0.0, 5.0)
        self._gap_spin.setSingleStep(0.05)
        self._gap_spin.setDecimals(2)
        self._gap_spin.setSuffix(" mm")
        self._gap_spin.setToolTip(
            "Clear paper left between the two inks. A little extra absorbs\n"
            "registration slop and gel ink spreading."
        )
        self._gap_spin.setValue(settings.value("gap_mm", 0.2, type=float))
        form.addRow("Gap:", self._gap_spin)

        self._keep_combo = QComboBox()
        self._keep_combo.addItems(list(self.KEEP))
        idx = self._keep_combo.findText(settings.value("keep", "Remove what's under them", type=str))
        if idx >= 0:
            self._keep_combo.setCurrentIndex(idx)
        self._keep_combo.setToolTip(
            "Remove: knock this layer out under the others (the usual case).\n"
            "Keep only: the opposite — use the other layers as a mask."
        )
        form.addRow("Action:", self._keep_combo)

        self._min_len_spin = QDoubleSpinBox()
        self._min_len_spin.setRange(0.0, 10.0)
        self._min_len_spin.setSingleStep(0.1)
        self._min_len_spin.setDecimals(2)
        self._min_len_spin.setSuffix(" mm")
        self._min_len_spin.setToolTip("Leftover bits shorter than this are dropped.")
        self._min_len_spin.setValue(settings.value("min_length_mm", 0.3, type=float))
        form.addRow("Drop pieces shorter than:", self._min_len_spin)

        settings.endGroup()

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._buttons.accepted.connect(self._on_accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        self._layer_list.itemChanged.connect(self._update_ok)
        self._update_ok()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _swatch(color: str) -> QIcon:
        pm = QPixmap(12, 12)
        pm.fill(QColor(color))
        return QIcon(pm)

    def _update_ok(self, *_args) -> None:
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setEnabled(bool(self.get_cover_layer_ids()))

    def _on_accept(self) -> None:
        settings = QSettings("Plottter", "Plottter")
        settings.beginGroup(self._SETTINGS_GROUP)
        settings.setValue("coverage", self._coverage_combo.currentText())
        settings.setValue("pen_width_mm", self._pen_spin.value())
        settings.setValue("gap_mm", self._gap_spin.value())
        settings.setValue("keep", self._keep_combo.currentText())
        settings.setValue("min_length_mm", self._min_len_spin.value())
        settings.endGroup()
        self.accept()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_cover_layer_ids(self) -> list[str]:
        """Ids of the ticked layers, in stack order."""
        ids = []
        for i in range(self._layer_list.count()):
            item = self._layer_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                ids.append(item.data(Qt.ItemDataRole.UserRole))
        return ids

    def get_params(self) -> dict:
        """``model``, ``default_pen_mm``, ``gap_mm``, ``keep`` and
        ``min_length_mm``.  The spacing per cover layer is
        :func:`~plottter.processing.knockout.knockout_radius` of the two
        layers' pen widths (``default_pen_mm`` for a layer without one)."""
        return {
            "model": self.COVERAGE[self._coverage_combo.currentText()],
            "default_pen_mm": self._pen_spin.value(),
            "gap_mm": self._gap_spin.value(),
            "keep": self.KEEP[self._keep_combo.currentText()],
            "min_length_mm": self._min_len_spin.value(),
        }
