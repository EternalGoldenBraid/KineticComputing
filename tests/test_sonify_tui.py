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
            # Navigate down to height anchor in deck tab and nudge down
            h0 = app.ctrl.pitch_cfg.height_anchor
            ha_idx = [c.name for c in app._active_tab_controls()].index("height anchor")
            for _ in range(ha_idx):
                await pilot.press("j")
            await pilot.press("h")
            assert app.ctrl.pitch_cfg.height_anchor < h0

            # Switch to Sound tab via Tab, apply Yoga Flow scene via f1, adjust master vol via [
            await pilot.press("tab")
            assert app.tab_idx == 1
            await pilot.press("f1")
            assert app.ctrl.scene == "yoga-flow"
            assert app.ctrl.tuning == "pentatonic"
            assert app.ctrl.bank.timbre == "cello-modal"

            v0 = app.ctrl.master_gain
            await pilot.press("[")
            assert app.ctrl.master_gain < v0

            # Freeze diffusion via p and mute via space
            assert app.ctrl.diffuser.paused is False
            await pilot.press("p")
            assert app.ctrl.diffuser.paused is True

            assert app.ctrl.muted is False
            await pilot.press("space")
            assert app.ctrl.muted is True

            # Apps tab (6) lists companion visual launchers
            await pilot.press("6")
            assert app.tab_idx == 5
            assert len(app._active_tab_controls()) >= 4

            # People tab (4) includes the live camera selector
            await pilot.press("4")
            assert app.tab_idx == 3
            people_names = [c.name for c in app._active_tab_controls()]
            assert "camera" in people_names

            # Switching to F4 (hand-harp) updates audio_engine.bank on tick
            class _FakeEngine:
                bank = app.ctrl.bank

                def stop(self) -> None:
                    pass

            app.audio_engine = _FakeEngine()
            await pilot.press("f4")
            app._tick()
            assert app.audio_engine.bank is app.ctrl.bank

            # Global G hotkey cycles graph directly from any tab
            prev_graph = app.ctrl.graph
            await pilot.press("g")
            assert app.ctrl.graph != prev_graph

    asyncio.run(_run())


def test_build_sonify_controls_covers_all_tabs() -> None:
    ctrls = build_sonify_controls()
    cats = {c.category for c in ctrls}
    assert cats == {"deck", "sound", "flow", "people"}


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


def test_sonify_tui_launches_and_stops_companion_app_from_apps_tab(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    async def _run() -> None:
        app = SonifyTUI(synthetic=True, no_audio=True)
        async with app.run_test(size=(124, 34)) as pilot:
            await pilot.press("6")
            assert app.tab_idx == 5
            assert app.launcher.running_count() == 0

            # Press Enter on first Apps row (Sonify Visual) to spawn it
            await pilot.press("enter")
            await asyncio.sleep(0.5)
            assert app.launcher.is_running("sonify-visual") is True
            assert app.launcher.running_count() == 1

            # Press Enter again to stop it cleanly
            await pilot.press("enter")
            await pilot.pause()
            assert app.launcher.is_running("sonify-visual") is False
            assert app.launcher.running_count() == 0

    asyncio.run(_run())


def test_sonify_tui_ticks_non_synthetic_live_pose_source() -> None:
    import numpy as np

    class _FakeLivePoseSource:
        graph = "mp_pose33"
        max_people = 1

        def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
            X = np.zeros((33, 3), dtype=np.float64)
            ok = np.ones(33, dtype=bool)
            return X, ok

        def close(self) -> None:
            pass

    async def _run() -> None:
        app = SonifyTUI(synthetic=True, no_audio=True)
        async with app.run_test(size=(120, 34)) as pilot:
            app.source = _FakeLivePoseSource()
            app._tick()
            await pilot.pause()
            assert app._last_X.shape == (33, 3)

    asyncio.run(_run())


def test_sonify_tui_cli_renders_to_real_pty() -> None:
    import os
    import pty
    import select
    import subprocess
    import sys
    import time

    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, "-m", "kineticcomputing.sonify.tui", "--synthetic", "--no-audio"],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
    )
    os.close(slave)
    buf = b""
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0 and len(buf) < 4096:
            r, _, _ = select.select([master], [], [], 0.1)
            if r:
                buf += os.read(master, 65536)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
        os.close(master)
    assert len(buf) > 1024, f"TUI produced only {len(buf)} bytes on a real PTY"


def test_sonify_controller_state_sync_roundtrip() -> None:
    from kineticcomputing.sonify.app import SonifyController

    tui_ctrl = SonifyController(graph="mp_pose33", max_people=2)
    app_ctrl = SonifyController(graph="mp_pose33", max_people=2)

    tui_ctrl.apply_scene("ecstatic-dance")
    tui_ctrl.master_gain = 1.2
    tui_ctrl.muted = True
    g_chg, p_chg = app_ctrl.apply_state(tui_ctrl.export_state())
    assert not g_chg and not p_chg
    assert app_ctrl.scene == "ecstatic-dance"
    assert app_ctrl.tuning == tui_ctrl.tuning
    assert app_ctrl.master_gain == 1.2
    assert app_ctrl.muted is True

    tui_ctrl.apply_scene("hand-harp")
    g_chg, p_chg = app_ctrl.apply_state(tui_ctrl.export_state())
    assert g_chg is True
    assert app_ctrl.graph == "hand21"
    assert app_ctrl.scene == "hand-harp"


def test_exiting_view_coasts_via_kalman_until_energy_dissipates_and_reentry_rejoins_flow() -> None:
    """Leaving the camera frame must keep predicting & diffusing until energy dissipates; re-entry rejoins."""
    import numpy as np
    from kineticcomputing.sonify.app import SonifyController, SyntheticPoseSource

    ctrl = SonifyController(graph="mp_pose33", max_people=1, diffusivity=0.45)
    ctrl.diffuser.decay = 0.8
    src = SyntheticPoseSource(graph="mp_pose33", max_people=1)
    dt = 1.0 / 30.0
    t = 0.0

    # Energize the pose graph with live motion
    for _ in range(45):
        t += dt
        X, ok = src.sample(t)
        ctrl.step(t, X, ok)
    e_before_exit = float(np.max(ctrl.diffuser.energy))
    assert e_before_exit > 0.1

    # Person exits the camera view completely (all ok=False)
    empty_X = np.zeros((ctrl.skeleton.n, 3), dtype=np.float64)
    empty_ok = np.zeros(ctrl.skeleton.n, dtype=bool)
    t += dt
    state_exit, _freqs, gains_exit = ctrl.step(t, empty_X, empty_ok)
    assert np.any(state_exit.ok), "Graph must keep coasting via Kalman prediction instead of discarding"
    assert np.any(ctrl.coasting_mask)
    assert float(np.max(gains_exit)) > 0.05, "Voices must keep sounding while diffused energy remains"

    # Re-entering before energy dissipates jumps back into the live energy field cleanly
    for _ in range(5):
        t += dt
        ctrl.step(t, empty_X, empty_ok)
    e_mid = float(np.max(ctrl.diffuser.energy))
    assert e_mid > 0.05
    t += dt
    X_re, ok_re = src.sample(t)
    state_re, _f_re, gains_re = ctrl.step(t, X_re, ok_re)
    assert not np.any(ctrl.coasting_mask)
    assert float(np.max(gains_re)) > 0.05, "Re-entry must rejoin the still-active acoustic flow"

    # Leaving again and waiting until energy completely dissipates must eventually go silent
    for _ in range(300):
        t += dt
        state_end, _f_end, gains_end = ctrl.step(t, empty_X, empty_ok)
    assert float(np.max(ctrl.diffuser.energy)) <= 0.015
    assert not np.any(state_end.ok)
    assert float(np.max(gains_end)) == 0.0


def test_temple_cave_scene_uses_a_longer_reverb_tail_and_syncs() -> None:
    import numpy as np

    from kineticcomputing.sonify.app import SonifyController
    from kineticcomputing.sonify.synth import SimpleReverb, REVERB_SPACES

    def rt60(delays: tuple[float, ...], decay: float) -> float:
        rv, sr = SimpleReverb(sr=48000, mix=1.0, decay=decay, delay_ms=delays), 48000
        x = np.zeros(sr * 20, dtype=np.float32)
        x[0] = 1.0
        y = np.concatenate([rv.process(x[i : i + 4800]) for i in range(0, len(x), 4800)])
        env = np.abs(y).reshape(-1, 480).max(1)
        return float(np.argmax(env[::-1] > 1e-3 * env.max()) and (len(env) - np.argmax(env[::-1] > 1e-3 * env.max())) * 0.01)

    assert rt60(REVERB_SPACES["cave"], 0.8) > 2 * rt60(REVERB_SPACES["room"], 0.55)
    a, b = SonifyController(graph="mp_pose33", max_people=1), SonifyController(graph="mp_pose33", max_people=1)
    a.apply_scene("temple-cave")
    assert a.bank.reverb_space == "cave"
    b.apply_state(a.export_state())
    assert b.bank.reverb_space == "cave" and b.scene == "temple-cave"
    a.apply_scene("raw-physics")
    assert a.bank.reverb_space == "room"


def test_mp_pose33_to_beat16_coordinate_alignment_and_hip_fallback() -> None:
    import numpy as np

    from kineticcomputing.sonify.app import SyntheticPoseSource
    from kineticcomputing.sonify.learned_voice import (
        _BEAT16_NEUTRAL,
        calibrate_beat16_pose,
        mp_pose33_to_beat16,
    )

    src = SyntheticPoseSource(graph="mp_pose33", max_people=1)
    X, ok = src.sample(2.0)
    joints, valid = mp_pose33_to_beat16(X, ok)
    assert valid is True
    assert joints.shape == (16, 3)
    # Hips origin = (0, 0, 0), Head above Neck above Spine, LeftArm +X, RightArm -X
    assert np.allclose(joints[0], 0.0, atol=1e-6)
    assert joints[7, 1] > joints[5, 1] > joints[2, 1] > 0.0
    assert joints[13, 0] > 0.0 and joints[9, 0] < 0.0
    # Upper-body-only framing (hips masked out) still produces a valid scaled skeleton
    ok_upper = ok.copy()
    ok_upper[23] = False
    ok_upper[24] = False
    joints_u, valid_u = mp_pose33_to_beat16(X, ok_upper)
    assert valid_u is True
    assert joints_u[7, 1] > 0.4

    # Online neutral calibration removes 2D webcam Z=0 and static body-proportion offsets
    X_rest, ok_rest = src.sample(0.2)
    X_rest_2d = X_rest.copy()
    X_rest_2d[:, 2] = 0.0
    ref_2d, _ = mp_pose33_to_beat16(X_rest_2d, ok_rest)
    cal_rest = calibrate_beat16_pose(ref_2d, ref_2d, _BEAT16_NEUTRAL)
    assert np.allclose(cal_rest, _BEAT16_NEUTRAL, atol=1e-6)


def test_learned_voice_scene_and_audio_space_sync(monkeypatch) -> None:
    from kineticcomputing.sonify.app import AUDIO_SPACES, DJ_SCENES, SonifyController
    from kineticcomputing.sonify.learned_voice import LearnedVoiceBank
    from kineticcomputing.sonify.tui import build_sonify_controls

    # Avoid starting the background ML loader thread in fast unit tests
    orig_init = LearnedVoiceBank.__init__

    def _no_worker_init(self, *args, **kwargs):
        kwargs["start_worker"] = False
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(LearnedVoiceBank, "__init__", _no_worker_init)

    assert "learned-voice" in AUDIO_SPACES
    assert "learned-voice" in DJ_SCENES
    deck_names = [c.name for c in build_sonify_controls() if c.category == "deck"]
    assert "audio space" in deck_names

    a = SonifyController(graph="mp_pose33", max_people=1)
    b = SonifyController(graph="mp_pose33", max_people=1)
    try:
        a.apply_scene("learned-voice")
        assert a.audio_space == "learned-voice"
        assert isinstance(a.active_bank, LearnedVoiceBank)
        b.apply_state(a.export_state())
        assert b.audio_space == "learned-voice"
        assert b.scene == "learned-voice"
        assert isinstance(b.active_bank, LearnedVoiceBank)
        a.apply_scene("raw-physics")
        assert a.audio_space == "physical-synth"
        assert a.active_bank is a.bank
    finally:
        a.close()
        b.close()


def test_pose_state_to_rave_z_silence_at_rest_and_motion_response() -> None:
    import numpy as np

    from kineticcomputing.sonify.kinematics import KinematicState
    from kineticcomputing.sonify.rave_voice import pose_state_to_rave_z

    # Invalid / empty state -> silence gate z[0] == -2.0
    empty = KinematicState(
        t=0.0,
        x=np.zeros((21, 3)),
        v=np.zeros((21, 3)),
        a=np.zeros((21, 3)),
        j=np.zeros((21, 3)),
        ok=np.zeros(21, dtype=bool),
        speed=np.zeros(21),
        accel=np.zeros(21),
        jerk=np.zeros(21),
    )
    z_empty, ok_empty = pose_state_to_rave_z(empty)
    assert z_empty.shape == (8,)
    assert z_empty[0] == -2.0 and ok_empty is False

    # Still body (hand21 graph) -> z[0] near silence gate (-2.0)
    x_still = np.linspace(-0.2, 0.2, 63).reshape(21, 3)
    still = KinematicState(
        t=0.1,
        x=x_still,
        v=np.zeros((21, 3)),
        a=np.zeros((21, 3)),
        j=np.zeros((21, 3)),
        ok=np.ones(21, dtype=bool),
        speed=np.zeros(21),
        accel=np.zeros(21),
        jerk=np.zeros(21),
    )
    z_still, ok_still = pose_state_to_rave_z(still)
    assert z_still[0] < -1.5 and ok_still is True
    assert np.all(np.abs(z_still) <= 2.5)

    # Active upward/asymmetric motion -> voicing gate opens cleanly
    v_active = np.zeros((21, 3))
    v_active[:10, 1] = 0.8
    v_active[10:, 0] = 0.5
    active = KinematicState(
        t=0.2,
        x=x_still,
        v=v_active,
        a=np.ones((21, 3)) * 1.2,
        j=np.zeros((21, 3)),
        ok=np.ones(21, dtype=bool),
        speed=np.linalg.norm(v_active, axis=1),
        accel=np.full(21, 1.8),
        jerk=np.zeros(21),
    )
    z_active, ok_active = pose_state_to_rave_z(active, np.full(21, 0.7))
    assert z_active[0] > 0.0 and ok_active is True
    assert np.all(np.abs(z_active) <= 2.5)


def test_rave_voice_scene_and_audio_space_sync(monkeypatch) -> None:
    from kineticcomputing.sonify.app import AUDIO_SPACES, DJ_SCENES, SonifyController
    from kineticcomputing.sonify.rave_voice import RaveVoiceBank

    orig_init = RaveVoiceBank.__init__

    def _no_worker_init(self, *args, **kwargs):
        kwargs["start_worker"] = False
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(RaveVoiceBank, "__init__", _no_worker_init)

    assert "rave-voice" in AUDIO_SPACES
    assert "rave-voice" in DJ_SCENES

    a = SonifyController(graph="hand21", max_people=1)
    b = SonifyController(graph="hand21", max_people=1)
    try:
        a.apply_scene("rave-voice")
        assert a.audio_space == "rave-voice"
        assert a.graph == "hand21"  # graph-agnostic: preserves current graph
        assert isinstance(a.active_bank, RaveVoiceBank)
        b.apply_state(a.export_state())
        assert b.audio_space == "rave-voice"
        assert b.scene == "rave-voice"
        assert isinstance(b.active_bank, RaveVoiceBank)
        a.apply_scene("raw-physics")
        assert a.audio_space == "physical-synth"
        assert a.active_bank is a.bank
    finally:
        a.close()
        b.close()

