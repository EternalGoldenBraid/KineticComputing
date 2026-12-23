import pytest

from kineticcomputing.interface import theme as T


@pytest.mark.parametrize("name", list(T.TEXT_ROLES))
@pytest.mark.parametrize("ground", [T.BG, T.PANEL])
def test_text_roles_are_readable_on_the_grounds(name, ground):
    assert T.contrast(T.TEXT_ROLES[name], ground) >= 4.5


def test_energy_ramp_is_monotone_in_lightness_and_clamped():
    lum = [T._lum(T.ramp(x)) for x in (0, 0.25, 0.5, 0.75, 1)]
    assert lum == sorted(lum) and T.ramp(-1) == T.ramp(0) and T.ramp(9) == T.ramp(1)


def test_fit_truncates_with_ellipsis_and_leaves_short_text():
    class Font:
        def size(self, s):
            return (len(s) * 10, 10)

    assert T.fit(Font(), "short", 100) == "short"
    out = T.fit(Font(), "a very long description", 100)
    assert out.endswith("…") and len(out) * 10 <= 100


def test_fade_eases_toward_target_without_overshoot():
    f = T.Fade(rate=5.0)
    vals = [f.step(1.0, 0.1) for _ in range(30)]
    assert all(a < b <= 1.0 for a, b in zip(vals, vals[1:])) and vals[-1] > 0.99
