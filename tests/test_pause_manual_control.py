"""Manual control while a plot is paused (specs/pause-manual-control.md):
resume-data helpers in export/axidraw.py, the USB transport, and the plot
dialog.  The network side is covered in test_network_transport.py."""

from __future__ import annotations

import re
import time

import pytest

import plottter.export.axidraw as ax
from plottter.export.axidraw import (
    PlotOutcome,
    mark_resume_at_home,
    resume_is_at_home,
    run_manual_while_paused,
)

PAUSED = (
    '<svg xmlns="http://www.w3.org/2000/svg"><g/><plotdata application="axidraw" '
    'model="6" layer="-1" pause_dist="11210000" pause_ref="11210000" '
    'last_x="67.99999999999922" last_y="200.00000000000003" rand_seed="1" row="0"/></svg>'
)


def _plotdata(svg: str) -> str:
    return re.search(r"<(?:svg:)?plotdata\b[^>]*>", svg).group(0)


class TestResumeData:
    def test_mark_at_home_zeroes_position_only(self):
        out = mark_resume_at_home(PAUSED)
        pd = _plotdata(out)
        assert 'last_x="0"' in pd and 'last_y="0"' in pd
        assert 'pause_dist="11210000"' in pd and 'model="6"' in pd
        assert out.replace(pd, "") == PAUSED.replace(_plotdata(PAUSED), "")

    def test_mark_at_home_svg_prefix(self):
        svg = PAUSED.replace("<plotdata", "<svg:plotdata")
        assert 'last_x="0"' in mark_resume_at_home(svg)

    def test_mark_without_plotdata_unchanged(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"/>'
        assert mark_resume_at_home(svg) == svg

    def test_is_at_home(self):
        assert not resume_is_at_home(PAUSED)
        assert resume_is_at_home(mark_resume_at_home(PAUSED))
        # pyaxidraw's own homing leaves float dust
        assert resume_is_at_home(
            PAUSED.replace('last_x="67.99999999999922"', 'last_x="-7.7e-13"')
            .replace('last_y="200.00000000000003"', 'last_y="8.6e-14"')
        )
        assert not resume_is_at_home('<svg xmlns="http://www.w3.org/2000/svg"/>')


class TestRunManualWhilePaused:
    @pytest.fixture
    def hw(self, monkeypatch):
        calls = []
        monkeypatch.setattr(ax, "run_manual_command", lambda c, s: calls.append(("manual", c)))
        monkeypatch.setattr(
            ax, "return_home_paused",
            lambda svg, s: (calls.append(("home", None)), mark_resume_at_home(svg))[1],
        )
        return calls

    @pytest.mark.parametrize("cmd", ["raise_pen", "lower_pen"])
    def test_pen_commands_leave_resume_data(self, hw, cmd):
        assert run_manual_while_paused(cmd, PAUSED, {}) is PAUSED
        assert hw == [("manual", cmd)]

    def test_release_motors_records_home(self, hw):
        out = run_manual_while_paused("disable_xy", PAUSED, {})
        assert hw == [("manual", "disable_xy")] and resume_is_at_home(out)

    def test_return_home_uses_resume_home(self, hw):
        out = run_manual_while_paused("walk_home", PAUSED, {})
        assert hw == [("home", None)] and resume_is_at_home(out)

    def test_other_commands_refused_without_touching_hardware(self, hw):
        with pytest.raises(ValueError):
            run_manual_while_paused("enable_xy", PAUSED, {})
        assert hw == []

    def test_return_home_when_already_home_skips_hardware(self, monkeypatch):
        def boom():
            raise AssertionError("must not drive the plotter")

        monkeypatch.setattr(ax, "_require_axidraw", boom)
        homed = mark_resume_at_home(PAUSED)
        assert ax.return_home_paused(homed, {}) is homed


def test_usb_transport_returns_updated_resume_svg(monkeypatch):
    from plottter.export.transport import LocalUsbTransport

    monkeypatch.setattr(ax, "run_manual_command", lambda c, s: None)
    out = LocalUsbTransport().run_manual_paused("disable_xy", {}, PAUSED)
    assert resume_is_at_home(out)


def test_pyaxidraw_preview_pause_home_resume():
    """Against real pyaxidraw (preview mode, no hardware): pause part-way,
    send the carriage home via the resume data, then resume to completion."""
    axidraw = pytest.importorskip("pyaxidraw.axidraw")
    paths = "".join(f'<path d="M {10 + i} 10 L {10 + i} 200" />' for i in range(0, 100))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" '
        f'viewBox="0 0 297 210">{paths}</svg>'
    )
    ad = axidraw.AxiDraw()
    ad.plot_setup(svg)
    ad.options.preview = True
    ad.options.reordering = 0
    count = {"n": 0}
    orig = ad.plot_polyline

    def pause_after_20(v):
        count["n"] += 1
        if count["n"] == 20:
            ad.transmit_pause_request()
        return orig(v)

    ad.plot_polyline = pause_after_20
    paused_svg = ad.plot_run(True)
    assert ad.plot_status.stopped > 0 and not resume_is_at_home(paused_svg)

    homed = run_manual_while_paused("walk_home", paused_svg, {"preview": True})
    assert resume_is_at_home(homed)
    assert 'pause_dist="0"' not in _plotdata(homed)  # still knows where it stopped
    assert ax.plot_svg_string(homed, {"preview": True}, resume=True) == PlotOutcome(False, None)


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class _StubTransport:
    """Duck-typed transport recording calls; plots finish instantly."""

    def __init__(self):
        self.calls = []

    def run_manual(self, command, settings):
        self.calls.append(("manual", command))

    def run_manual_paused(self, command, settings, token):
        self.calls.append(("paused", command, token))
        return token + "+" + command

    def plot_svg(self, svg, settings, progress_callback=None, on_ready=None, resume=False):
        self.calls.append(("plot", svg, resume))
        return PlotOutcome(paused=False, resume_svg=None)

    def cancel_job(self, token):
        self.calls.append(("cancel", token))

    def active_job(self):
        return None

    def health(self):
        from plottter.export.transport import ConnectionStatus

        return ConnectionStatus(connected=True, device="stub", source="usb")


@pytest.fixture
def paused_dialog(qtbot, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from plottter.gui.dialogs.axidraw_dialog import AxiDrawDialog
    from plottter.models import Canvas, Layer, Project

    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: None)
    proj = Project(name="P", canvas=Canvas.from_preset("A4"))
    proj.add_layer(Layer(name="L", color="#000000", paths=[[(0.0, 0.0), (10.0, 10.0)]]))
    dlg = AxiDrawDialog(proj)
    qtbot.addWidget(dlg)
    dlg._transport = _StubTransport()
    dlg._resume_svg = "TOKEN"
    dlg._set_plot_ui_state("paused")
    return dlg


def _wait(qtbot, cond, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        qtbot.wait(20)
        if cond():
            return
    pytest.fail("condition not met")


def _manual(dlg, qtbot, command):
    dlg._run_manual(command)
    _wait(qtbot, lambda: dlg._manual_buttons[0].isEnabled())


class TestDialogWhilePaused:
    def test_manual_goes_through_paused_path_and_keeps_token(self, paused_dialog, qtbot):
        dlg = paused_dialog
        _manual(dlg, qtbot, "lower_pen")
        assert dlg._transport.calls == [("paused", "lower_pen", "TOKEN")]
        assert dlg._resume_svg == "TOKEN+lower_pen"
        assert dlg._resume_btn.isEnabled() and dlg._stop_btn.isEnabled()
        assert not dlg._plot_btn.isEnabled()  # still paused

    def test_idle_manual_uses_plain_path(self, paused_dialog, qtbot):
        dlg = paused_dialog
        dlg._resume_svg = None
        dlg._set_plot_ui_state("idle")
        _manual(dlg, qtbot, "raise_pen")
        assert dlg._transport.calls == [("manual", "raise_pen")]
        assert dlg._plot_btn.isEnabled()

    def test_release_motors_then_return_home_explains_instead(self, paused_dialog, qtbot):
        dlg = paused_dialog
        _manual(dlg, qtbot, "disable_xy")
        assert dlg._motors_released_while_paused
        dlg._run_manual("walk_home")
        assert [c[1] for c in dlg._transport.calls] == ["disable_xy"]

    def test_resume_after_release_asks_first(self, paused_dialog, qtbot, monkeypatch):
        from PyQt6.QtWidgets import QMessageBox

        dlg = paused_dialog
        _manual(dlg, qtbot, "disable_xy")
        monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)

        monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: None)  # Cancel
        dlg._on_resume()
        assert dlg._plot_state == "paused" and not any(c[0] == "plot" for c in dlg._transport.calls)

        monkeypatch.setattr(
            QMessageBox, "clickedButton",
            lambda self: next(b for b in self.buttons() if b.text() == "Resume"),
        )
        dlg._on_resume()
        _wait(qtbot, lambda: dlg._plot_state == "idle")
        assert ("plot", "TOKEN+disable_xy", True) in dlg._transport.calls
        assert not dlg._motors_released_while_paused

    def test_resume_without_release_does_not_ask(self, paused_dialog, qtbot, monkeypatch):
        from PyQt6.QtWidgets import QMessageBox

        def no_box(self):
            raise AssertionError("no confirmation expected")

        monkeypatch.setattr(QMessageBox, "exec", no_box)
        dlg = paused_dialog
        _manual(dlg, qtbot, "walk_home")
        dlg._on_resume()
        _wait(qtbot, lambda: dlg._plot_state == "idle")
        assert ("plot", "TOKEN+walk_home", True) in dlg._transport.calls

    def test_stop_clears_release_flag(self, paused_dialog, qtbot):
        dlg = paused_dialog
        _manual(dlg, qtbot, "disable_xy")
        dlg._on_stop()
        assert dlg._plot_state == "idle" and not dlg._motors_released_while_paused
