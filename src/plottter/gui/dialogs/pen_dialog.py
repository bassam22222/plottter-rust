"""PenDialog — choose a layer's pen: its colour and line width.

Opened from the layer panel's right-click "Set Pen…".  Clicking a colour in a
palette picks that pen: the layer takes the colour and, when the palette
records one, its pen width.  The width can also be typed, or cleared so the
layer uses the default (View → Preview Pen Width on the canvas, the export
dialog's stroke width in SVG files).
"""

from __future__ import annotations

from PyQt6.QtCore import QSettings, QSize
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from plottter.color.palette import MAX_PEN_WIDTH_MM, MIN_PEN_WIDTH_MM

_SETTINGS_KEY = "pen_dialog/palette"
_SWATCH_COLUMNS = 10


def _swatch(color: str, size: int = 18) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(QColor(color))
    return QIcon(pm)


class PenDialog(QDialog):
    """Modal dialog returning a colour and a pen width (or None = default).

    Parameters
    ----------
    color:
        The layer's current colour ("#RRGGBB").
    width_mm:
        The layer's current pen width, or None when it uses the default.
    default_width_mm:
        The width used when none is set (shown in the "Use default" label).
    """

    def __init__(
        self,
        color: str,
        width_mm: float | None,
        default_width_mm: float = 0.3,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Set Pen")
        self.setMinimumWidth(420)
        self._color = color.upper()

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # --- Palette and its pens ---
        from plottter.color.palettes import palette_choices

        self._palette_combo = QComboBox()
        for name, palette in palette_choices():
            label = f"{name}  ({palette.width_mm:g} mm)" if palette.width_mm else name
            self._palette_combo.addItem(label, palette)
        remembered = QSettings("Plottter", "Plottter").value(_SETTINGS_KEY, "", type=str)
        idx = next(
            (i for i in range(self._palette_combo.count())
             if self._palette_combo.itemData(i).name == remembered),
            -1,
        )
        if idx < 0:
            # Otherwise open on a palette that contains the layer's colour.
            idx = next(
                (i for i in range(self._palette_combo.count())
                 if self._color in self._palette_combo.itemData(i).colors),
                0,
            )
        self._palette_combo.setCurrentIndex(idx)
        self._palette_combo.currentIndexChanged.connect(self._rebuild_swatches)
        layout.addWidget(QLabel("Pick a pen from a palette:"))
        layout.addWidget(self._palette_combo)

        self._swatch_box = QWidget()
        self._swatch_grid = QGridLayout(self._swatch_box)
        self._swatch_grid.setSpacing(3)
        self._swatch_grid.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._swatch_box)

        form = QFormLayout()
        layout.addLayout(form)

        # --- Colour ---
        colour_row = QHBoxLayout()
        self._colour_icon = QLabel()
        colour_row.addWidget(self._colour_icon)
        self._colour_label = QLabel()
        colour_row.addWidget(self._colour_label)
        colour_row.addStretch()
        custom_btn = QPushButton("Custom…")
        custom_btn.setToolTip("Choose any colour")
        custom_btn.clicked.connect(self._on_custom_colour)
        colour_row.addWidget(custom_btn)
        form.addRow("Colour:", colour_row)

        # --- Width ---
        width_row = QHBoxLayout()
        self._width_spin = QDoubleSpinBox()
        self._width_spin.setRange(MIN_PEN_WIDTH_MM, MAX_PEN_WIDTH_MM)
        self._width_spin.setSingleStep(0.05)
        self._width_spin.setDecimals(2)
        self._width_spin.setSuffix(" mm")
        self._width_spin.setValue(width_mm or default_width_mm)
        self._width_spin.setToolTip(
            "Line width of this layer's pen: drawn at this width on the canvas,\n"
            "exported at it in SVG, and used for Trim Under Layers spacing."
        )
        width_row.addWidget(self._width_spin)
        self._default_check = QCheckBox(f"Use default ({default_width_mm:g} mm)")
        self._default_check.setToolTip(
            "No pen width of its own: the canvas uses View → Preview Pen Width\n"
            "and SVG export the export dialog's stroke width."
        )
        self._default_check.toggled.connect(self._width_spin.setDisabled)
        self._default_check.setChecked(width_mm is None)
        self._width_spin.setDisabled(width_mm is None)
        width_row.addWidget(self._default_check)
        width_row.addStretch()
        form.addRow("Pen width:", width_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._rebuild_swatches()
        self._show_colour()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _rebuild_swatches(self, *_args) -> None:
        while self._swatch_grid.count():
            w = self._swatch_grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        palette = self._palette_combo.currentData()
        if palette is None:
            return
        for i, colour in enumerate(palette.colors):
            btn = QPushButton()
            btn.setIcon(_swatch(colour))
            btn.setIconSize(QSize(18, 18))
            btn.setFixedSize(26, 26)
            btn.setToolTip(colour)
            btn.clicked.connect(lambda _c=False, c=colour: self._on_pen_clicked(c))
            self._swatch_grid.addWidget(btn, i // _SWATCH_COLUMNS, i % _SWATCH_COLUMNS)

    def _on_pen_clicked(self, colour: str) -> None:
        """A pen from the palette: its colour, and the set's width if known."""
        self._color = colour.upper()
        self._show_colour()
        palette = self._palette_combo.currentData()
        if palette is not None and palette.width_mm:
            self._default_check.setChecked(False)
            self._width_spin.setValue(palette.width_mm)

    def _on_custom_colour(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._color), self, "Pen Colour")
        if chosen.isValid():
            self._color = chosen.name().upper()
            self._show_colour()

    def _show_colour(self) -> None:
        pm = QPixmap(18, 18)
        pm.fill(QColor(self._color))
        self._colour_icon.setPixmap(pm)
        self._colour_label.setText(self._color)

    def _on_accept(self) -> None:
        palette = self._palette_combo.currentData()
        if palette is not None:
            QSettings("Plottter", "Plottter").setValue(_SETTINGS_KEY, palette.name)
        self.accept()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_color(self) -> str:
        """The chosen colour, "#RRGGBB"."""
        return self._color

    def get_width_mm(self) -> float | None:
        """The chosen pen width in mm, or None for the default."""
        return None if self._default_check.isChecked() else self._width_spin.value()
