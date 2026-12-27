"""Focused tests for the AudioViz-style Textual TUI (`kineticcomputing.sonify.tui`)."""

from __future__ import annotations

import asyncio

from kineticcomputing.sonify.tui import SonifyTUI, build_sonify_controls


def test_sonify_tui_mounts_navigates_tabs_and_adjusts_controls() -> None:
    async def _run() -> None:
        app = SonifyTUI(synthetic=True, no_audio=True)
        async with app.run_test(size=(120, 36)) as pilot:
            # Step synthetic source into active motion so pose & voices render
            app._t0 -= 2.2
            app._tick()
            await pilot.pause()

            assert app.tab_idx == 0
            # Navigate down to height anchor (index 4 in pitch tab) and nudge down
            h0 = app.ctrl.pitch_cfg.height_anchor
            for _ in range(4):
                await pilot.press("j")
            await pilot.press("h")
            assert app.ctrl.pitch_cfg.height_anchor < h0

            # Switch to Diffusion tab via Tab and pause diffusion via p
            await pilot.press("tab")
            assert app.tab_idx == 1
            assert app.ctrl.diffuser.paused is False
            await pilot.press("p")
            assert app.ctrl.diffuser.paused is True

            # Mute toggle via space
            assert app.ctrl.muted is False
            await pilot.press("space")
            assert app.ctrl.muted is True

    asyncio.run(_run())


def test_build_sonify_controls_covers_all_tabs() -> None:
    ctrls = build_sonify_controls()
    cats = {c.category for c in ctrls}
    assert cats == {"pitch", "diffusion", "voices", "source"}


def test_sonify_tui_multi_person_and_multi_output_toggle() -> None:
    async def _run() -> None:
        app = SonifyTUI(synthetic=True, no_audio=True, max_people=2)
        async with app.run_test(size=(124, 34)) as pilot:
            app._t0 -= 2.0
            app._tick()
            await pilot.pause()
            assert app.ctrl.max_people == 2
            assert app.ctrl.skeleton.n == 66

            # Toggle a second audio device in selected_audio_devices
            app.toggle_audio_device(99, True)
            assert None in app.selected_audio_devices and 99 in app.selected_audio_devices
            app.toggle_audio_device(99, False)
            assert 99 not in app.selected_audio_devices

    asyncio.run(_run())
