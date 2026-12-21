import warnings
from typing import Dict

import numpy as np
import pytest
from quam.components.pulses import Pulse
from quam.core import QuamRoot, quam_dataclass
from scipy.optimize import fsolve

from quam_builder.common.pulses import DrachmaReadoutPulse, SteppedDepletionReadoutPulse

# (kappa_hz, splitting_hz) spanning the arbel range, plus the values of arXiv:2406.04891.
RESONATORS = [(564700, 598000), (760000, 1077846), (1290000, 863315), (370000, 1068795)]
HIGH_SPLITTING = (220000, 1399268)  # splitting/kappa > 6: several switching-time solutions


@quam_dataclass
class _PulseRoot(QuamRoot):
    operations: Dict[str, Pulse]


def _make_pulse(**overrides):
    kwargs = dict(length=400, amplitude=0.5, kappa_hz=760000.0, resonator_splitting_hz=1077846.0)
    kwargs.update(overrides)
    return SteppedDepletionReadoutPulse(**kwargs)


def _field(waveform, kappa_hz, detuning_hz, sample_rate=1e9):
    """Exact resonator field at the end of every sample, for sample-and-hold output."""
    kappa = 2 * np.pi * kappa_hz / sample_rate
    lam = kappa / 2 + 2j * np.pi * detuning_hz / sample_rate
    decay = np.exp(-lam)
    field, out = 0j, []
    for x in waveform:
        field = field * decay + np.sqrt(kappa) * x * (1 - decay) / lam
        out.append(field)
    return np.array(out)


def _residual(waveform, kappa_hz, splitting_hz, sample_rate=1e9):
    """Worst-state photon number left at the end, relative to the peak photon number."""
    fields = [
        _field(waveform, kappa_hz, s * splitting_hz / 2, sample_rate=sample_rate) for s in (1, -1)
    ]
    return max(abs(a[-1]) ** 2 for a in fields) / max(np.max(np.abs(a) ** 2) for a in fields)


@pytest.mark.filterwarnings("ignore:SteppedDepletionReadoutPulse")
@pytest.mark.parametrize("kappa_hz, splitting_hz", RESONATORS + [HIGH_SPLITTING])
@pytest.mark.parametrize("length", [200, 400, 1000, 3000])
@pytest.mark.parametrize("rise_time_ns", [5, 14, 40])
def test_resonator_is_empty_for_both_states(kappa_hz, splitting_hz, length, rise_time_ns):
    waveform = _make_pulse(
        length=length,
        kappa_hz=kappa_hz,
        resonator_splitting_hz=splitting_hz,
        rise_time_ns=rise_time_ns,
    ).waveform_function()
    assert waveform.shape == (length,)
    assert np.max(np.abs(waveform)) <= 0.5 + 1e-12
    assert _residual(waveform, kappa_hz, splitting_hz) < 1e-9


def test_splitting_is_the_full_g_e_distance():
    """Using the splitting as if it were the half-splitting must not empty the resonator."""
    pulse = _make_pulse(length=1000)
    waveform = pulse.waveform_function()
    assert _residual(waveform, pulse.kappa_hz, 2 * pulse.resonator_splitting_hz) > 1e-3


def test_separates_more_than_drachma_at_same_amplitude():
    kappa, splitting = 760000.0, 1077846.0
    drachma = DrachmaReadoutPulse(
        length=400,
        amplitude=0.5,
        kappa_ground_hz=kappa,
        kappa_excited_hz=kappa,
        detuning_ground_hz=-splitting / 2,
        detuning_excited_hz=splitting / 2,
    )

    def separation(waveform):
        g, e = (_field(waveform, kappa, s * splitting / 2) for s in (-1, 1))
        return np.sum(np.abs(g - e) ** 2)

    ratio = separation(_make_pulse().waveform_function()) / separation(drachma.waveform_function())
    assert ratio > 2


def test_several_solutions_returns_largest_separation():
    """Find every solution independently from a grid of starting points and compare."""
    kappa_hz, splitting_hz = HIGH_SPLITTING
    kappa, chi, duration = 2e-9 * np.pi * kappa_hz, 1e-9 * np.pi * splitting_hz, 3000
    lam = kappa / 2 + 1j * chi

    def condition(times):
        lhs = np.exp(lam * (times[1] - duration)) - np.exp(lam * (times[0] - duration))
        error = lhs - (1 - np.exp(-lam * duration)) / 2
        return [error.real, error.imag]

    solutions = set()
    for start_1 in np.linspace(50, 2900, 25):
        for start_2 in np.linspace(start_1 + 20, 2980, 15):
            times, _, status, _ = fsolve(condition, [start_1, start_2], full_output=True)
            if status == 1 and 1 < times[0] < times[1] < duration - 1:
                solutions.add(tuple(np.round(times, 3)))
    assert len(solutions) > 1

    def separation(times):
        t = np.arange(duration) + 0.5
        waveform = np.where(t < times[0], 1.0, np.where(t < times[1], -1.0, 1.0))
        g, e = (_field(waveform, kappa_hz, s * splitting_hz / 2) for s in (1, -1))
        return np.sum(np.abs(g - e) ** 2)

    best = max(solutions, key=separation)
    found = SteppedDepletionReadoutPulse._solve_switching_times(kappa, chi, duration)
    assert found == pytest.approx(best, abs=0.01)


def test_rise_time_is_10_to_90_percent():
    waveform = _make_pulse(length=2000, rise_time_ns=40, amplitude=0.5).waveform_function()
    t = np.arange(150) + 0.5
    t10, t90 = np.interp([0.05, 0.45], waveform[:150], t)
    assert t90 - t10 == pytest.approx(40, abs=0.1)


def test_sample_rate_only_resamples():
    slow = _make_pulse(length=400).waveform_function()
    fast_pulse = _make_pulse(length=800, sample_rate=2e9)
    fast = fast_pulse.waveform_function()
    np.testing.assert_allclose(fast.reshape(-1, 2).mean(axis=1), slow, atol=2e-3)
    assert _residual(fast, 760000.0, 1077846.0, sample_rate=2e9) < 1e-9


def test_shifts_move_the_switching_times():
    t1, t2, *_ = _make_pulse()._timing()
    s1, s2, *_ = _make_pulse(t1_shift_ns=3, t2_shift_ns=-2)._timing()
    assert (s1 - t1, s2 - t2) == pytest.approx((3, -2))
    with pytest.raises(ValueError, match="shift"):
        _make_pulse(t1_shift_ns=-1000).waveform_function()


def test_warns_when_segments_are_shorter_than_the_smoothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _make_pulse(length=400).waveform_function()
    with pytest.warns(UserWarning, match="shorter than the smoothing width"):
        _make_pulse(length=100).waveform_function()


def test_length_shorter_than_smoothing_raises():
    with pytest.raises(ValueError, match="does not fit"):
        _make_pulse(length=20).waveform_function()


@pytest.mark.parametrize("amplitude", [1.0, -0.1])
def test_amplitude_out_of_bounds_raises_on_creation(amplitude):
    with pytest.raises(ValueError):
        _make_pulse(amplitude=amplitude)


@pytest.mark.parametrize("field", ["kappa_hz", "resonator_splitting_hz", "rise_time_ns"])
def test_non_positive_parameters_raise(field):
    with pytest.raises(ValueError, match=field):
        _make_pulse(**{field: 0}).waveform_function()


def test_zero_amplitude_yields_zeros():
    assert np.all(_make_pulse(amplitude=0.0).waveform_function() == 0)


def test_survives_state_save_and_load(tmp_path):
    path = tmp_path / "state.json"
    pulse = _make_pulse(t2_shift_ns=1.5)
    _PulseRoot(operations={"readout": pulse}).save(path)
    loaded = _PulseRoot.load(path).operations["readout"]
    assert isinstance(loaded, SteppedDepletionReadoutPulse)
    np.testing.assert_allclose(loaded.waveform_function(), pulse.waveform_function())
