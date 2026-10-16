"""Built-in pen-palette presets.

Usage::

    from plottter.color.palettes import PALETTE_PRESETS, list_presets, get_preset

    all_palettes = list_presets()          # ordered list of PenPalette
    p = get_preset("basic 6")             # case-insensitive lookup
    p = get_preset("Copic 12")

The palette pickers (Color Separation's Custom Palette, Pointillist, CRT TV,
Pixel Art's Pen Palettes) list :func:`palette_choices` — built-ins plus the
user's saved palettes — and resolve the chosen name with :func:`find_palette`.

Adding a new preset only requires:
1. A new ``<name>.py`` file under this package exporting ``PALETTE: PenPalette``.
2. One import + entry in ``PALETTE_PRESETS`` below.
"""

from __future__ import annotations

from plottter.color.palette import PenPalette

from plottter.color.palettes.basic_6 import PALETTE as _BASIC_6
from plottter.color.palettes.copic_12 import PALETTE as _COPIC_12
from plottter.color.palettes.sakura_metallic_5 import PALETTE as _SAKURA_METALLIC_5
from plottter.color.palettes.grayscale_5 import PALETTE as _GRAYSCALE_5
from plottter.color.palettes.rybk_4 import PALETTE as _RYBK_4
from plottter.color.palettes.cmykog_6 import PALETTE as _CMYKOG_6
from plottter.color.palettes.risograph_6 import PALETTE as _RISOGRAPH_6
from plottter.color.palettes.stabilo_point_88 import PALETTE as _STABILO_POINT_88
from plottter.color.palettes.sakura_micron_8 import PALETTE as _SAKURA_MICRON_8
from plottter.color.palettes.earth_tones_6 import PALETTE as _EARTH_TONES_6
from plottter.color.palettes.pastel_6 import PALETTE as _PASTEL_6
from plottter.color.palettes.neon_5 import PALETTE as _NEON_5
from plottter.color.palettes.skin_tones_6 import PALETTE as _SKIN_TONES_6
from plottter.color.palettes.papermate_inkjoy_30 import PALETTE as _PAPERMATE_INKJOY_30
from plottter.color.palettes.betem_22 import PALETTE as _BETEM_22

#: Ordered dict of built-in presets, keyed by their canonical ``PenPalette.name``.
PALETTE_PRESETS: dict[str, PenPalette] = {
    _BASIC_6.name: _BASIC_6,
    _COPIC_12.name: _COPIC_12,
    _SAKURA_METALLIC_5.name: _SAKURA_METALLIC_5,
    _GRAYSCALE_5.name: _GRAYSCALE_5,
    _RYBK_4.name: _RYBK_4,
    _CMYKOG_6.name: _CMYKOG_6,
    _RISOGRAPH_6.name: _RISOGRAPH_6,
    _STABILO_POINT_88.name: _STABILO_POINT_88,
    _SAKURA_MICRON_8.name: _SAKURA_MICRON_8,
    _EARTH_TONES_6.name: _EARTH_TONES_6,
    _PASTEL_6.name: _PASTEL_6,
    _NEON_5.name: _NEON_5,
    _SKIN_TONES_6.name: _SKIN_TONES_6,
    _PAPERMATE_INKJOY_30.name: _PAPERMATE_INKJOY_30,
    _BETEM_22.name: _BETEM_22,
}


def list_presets() -> list[PenPalette]:
    """Return all built-in presets as an ordered list (insertion order)."""
    return list(PALETTE_PRESETS.values())


def get_preset(name: str) -> PenPalette:
    """Return the built-in preset whose name matches *name* (case-insensitive).

    Raises ``KeyError`` if no preset with that name exists.
    """
    needle = name.strip().lower()
    for key, palette in PALETTE_PRESETS.items():
        if key.lower() == needle:
            return palette
    raise KeyError(f"No built-in palette preset named {name!r}")


#: Appended to a user palette's display name when it clashes with a built-in.
USER_SUFFIX = " (user)"


def palette_choices() -> list[tuple[str, PenPalette]]:
    """Every pen palette a picker offers, as ``(display name, palette)``.

    Built-in presets come first in their natural order, then the user's
    saved palettes (``~/.plottter/palettes/``, alphabetical by file).  A user
    palette whose name matches a built-in (ignoring case) is shown as
    ``"<name> (user)"``; the built-in keeps the plain name.  Read at call
    time, so a palette saved in the editor appears the next time a picker
    is built.
    """
    from plottter.color.palette import load_user_palettes

    out = [(p.name, p) for p in PALETTE_PRESETS.values()]
    builtin = {name.lower() for name in PALETTE_PRESETS}
    for p in load_user_palettes():
        out.append((p.name + USER_SUFFIX if p.name.lower() in builtin else p.name, p))
    return out


def find_palette(name: str) -> PenPalette:
    """Return the palette whose display name in :func:`palette_choices` is
    *name* (case-insensitive): a built-in, or one of the user's palettes.

    Raises ``KeyError`` if there is none — e.g. a user palette that has been
    deleted or renamed since a preset or project saved its name.
    """
    needle = name.strip().lower()
    for display, palette in palette_choices():
        if display.lower() == needle:
            return palette
    raise KeyError(
        f"No palette named {name!r} — if it was one of your palettes, it may "
        "have been renamed or deleted"
    )


__all__ = [
    "PALETTE_PRESETS",
    "USER_SUFFIX",
    "list_presets",
    "get_preset",
    "palette_choices",
    "find_palette",
]
