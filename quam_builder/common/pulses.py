import warnings
from typing import Union

import numpy as np

from quam.components.pulses import Pulse, ReadoutPulse
from quam.core import quam_dataclass

__all__ = [
    "GaussianPulse",
    "FlatTopGaussianPulse",
    "FlatTopCosinePulse",
    "GaussianFilteredSquarePulse",
    "DrachmaReadoutPulse",
    "SteppedDepletionReadoutPulse",
]

MAX_DRACHMA_AMPLITUDE = 0.99


@quam_dataclass
class GaussianPulse(Pulse):
    """Gaussian pulse QUAM component.

    Args:
        amplitude (float): The amplitude of the pulse in volts.
        length (int): The length of the pulse in samples.
        sigma (float): The standard deviation of the gaussian pulse.
            Should generally be less than half the length of the pulse.
        axis_angle (float, optional): IQ axis angle of the output pulse in radians.
            If None (default), the pulse is meant for a single channel or the I port
                of an IQ channel
            If not None, the pulse is meant for an IQ channel (0 is X, pi/2 is Y).
        subtracted (bool): If true, returns a subtracted Gaussian, such that the first
            and last points will be at 0 volts. This reduces high-frequency components
            due to the initial and final points offset. Default is true.
    """

    amplitude: float
    length: int
    sigma: float
    axis_angle: float = None
    subtracted: bool = True

    def waveform_function(self):
        t = np.arange(self.length, dtype=int)
        center = (self.length - 1) / 2
        waveform = self.amplitude * np.exp(-((t - center) ** 2) / (2 * self.sigma**2))

        if self.subtracted:
            waveform = waveform - waveform[-1]

        if self.axis_angle is not None:
            waveform = waveform * np.exp(1j * self.axis_angle)

        return waveform


@quam_dataclass
class FlatTopGaussianPulse(Pulse):
    """Gaussian pulse with flat top QUAM component.

    Args:
        length (int): The total length of the pulse in samples.
        amplitude (float): The amplitude of the pulse in volts.
        axis_angle (float, optional): IQ axis angle of the output pulse in radians.
            If None (default), the pulse is meant for a single channel or the I port
                of an IQ channel
            If not None, the pulse is meant for an IQ channel (0 is X, pi/2 is Y).
        flat_length (int): The length of the pulse's flat top in samples.
            The rise and fall lengths are calculated from the total length and the
            flat length.
    """

    amplitude: float
    axis_angle: float = None
    flat_length: int = None
    rise_fall_length: int = None

    def waveform_function(self):
        from qualang_tools.config.waveform_tools import flattop_gaussian_waveform

        if self.flat_length is None and self.rise_fall_length is None:
            self.flat_length = 0
        if self.flat_length is not None and self.rise_fall_length is not None:
            raise ValueError("Provide either flat_length or rise_fall_length, not both")
        flat_length, rise_fall_length = self.flat_length, self.rise_fall_length
        if flat_length is None:
            flat_length = self.length - rise_fall_length * 2
        if rise_fall_length is None:
            rise_fall_length = (self.length - flat_length) // 2
        if not flat_length + 2 * rise_fall_length == self.length:
            raise ValueError(
                f"FlatTopGaussianPulse flat_length + 2 * rise_fall_length must be equal to length ({self.length} - {flat_length} = {self.length - flat_length})"
            )

        waveform = flattop_gaussian_waveform(
            amplitude=self.amplitude,
            flat_length=flat_length,
            rise_fall_length=rise_fall_length,
            return_part="all",
        )
        waveform = np.array(waveform)

        if self.axis_angle is not None:
            waveform = waveform * np.exp(1j * self.axis_angle)

        return waveform


@quam_dataclass
class FlatTopCosinePulse(Pulse):
    """Cosine rise/fall, flat-top pulse.

    Args:
        length (int): Total pulse length (samples).
        amplitude (float): Peak amplitude (V).
        flat_length (int): Flat-top length (samples). Defaults to 0 (pure cosine).
        axis_angle (float, optional): IQ axis angle in radians.
            If None (default), the pulse is meant for a single channel or the I port
                of an IQ channel.
            If not None, the pulse is meant for an IQ channel (0 is X, pi/2 is Y).
    """

    amplitude: float
    axis_angle: float = None
    flat_length: int = None
    rise_fall_length: int = None

    def waveform_function(self):
        from qualang_tools.config.waveform_tools import flattop_cosine_waveform

        if self.flat_length is None and self.rise_fall_length is None:
            self.flat_length = 0
        if self.flat_length is not None and self.rise_fall_length is not None:
            raise ValueError("Provide either flat_length or rise_fall_length, not both")
        flat_length, rise_fall_length = self.flat_length, self.rise_fall_length
        if flat_length is None:
            flat_length = self.length - rise_fall_length * 2
        if rise_fall_length is None:
            rise_fall_length = (self.length - flat_length) // 2
        if flat_length + 2 * rise_fall_length != self.length:
            raise ValueError(
                f"FlatTopCosinePulse requires (length - flat_length) to be even ({self.length=} {flat_length=})"
            )

        wf = flattop_cosine_waveform(
            amplitude=self.amplitude,
            flat_length=flat_length,
            rise_fall_length=rise_fall_length,
            return_part="all",
        )
        wf = np.array(wf)
        if self.axis_angle is not None:
            wf = wf * np.exp(1j * self.axis_angle)
        return wf


@quam_dataclass
class GaussianFilteredSquarePulse(Pulse):
    """Square core with symmetric zero pads, then 1D Gaussian filter, peak-renormalized.

    Zeros are placed left and right so the pre-filter layout is
    ``[zeros | amplitude plateau | zeros]`` over total ``length``, then
    ``gaussian_filter1d`` is applied to the **entire** array, then the real envelope
    is scaled so its peak equals ``amplitude``, then optional ``axis_angle``.

    Args:
        pulse_length (int): Samples in the constant-amplitude **core** of the
            pre-filter layout (between symmetric zero pads), not the length of a
            separately filtered segment.
        post_zero_padding_length (int): Extra samples included in the total length
            budget (default 0). Together with ``pulse_length``, total ``length`` is
            ``ceil((pulse_length + post_zero_padding_length) / 4) * 4``. Remaining
            samples relative to the core are filled with zeros split symmetrically
            left and right before filtering.
        digital_marker (str, list, optional): The digital marker to use for the pulse.
        amplitude (float): Peak amplitude in volts; after filtering, the real envelope
            is scaled by a global gain so its maximum equals this value.
        gaussian_filter_frequency_mhz (float): Frequency in MHz; filter width uses
            sigma (samples) = sample_rate / (2 * pi * f_hz) with f_hz in Hz.
        sample_rate (float): Sample rate in Hz used only for that sigma mapping
            (default 1e9). Not used for IF modulation.
        axis_angle (float, optional): IQ axis angle of the output pulse in radians.
            If None (default), the pulse is meant for a single channel or the I port
            of an IQ channel
            If not None, the pulse is meant for an IQ channel (0 is X, pi/2 is Y).
        length (int): Total waveform length in samples; inferred from
            ``pulse_length + post_zero_padding_length`` rounded up to a multiple of 4.

    Note:
        Padded regions are **not** exactly zero after filtering; the Gaussian kernel
        spreads energy from the plateau into the flanks.

        With ``f_hz = gaussian_filter_frequency_mhz * 1e6``, the Gaussian width in
        samples is ``sigma = sample_rate / (2 * pi * f_hz)``. As a rule of thumb,
        aim for each symmetric flank (roughly half of ``length - pulse_length``) to
        be at least on the order of **~5 sigma** so the smoothed waveform can decay
        toward the window edges; increase ``post_zero_padding_length`` (and thus
        inferred ``length``) if needed. Too little padding can leave significant
        amplitude at the first or last samples. This is guidance only, not enforced.
    """

    pulse_length: int
    padding_length: int = 0
    amplitude: float
    gaussian_filter_frequency_mhz: float
    sample_rate: float = 1e9
    axis_angle: float = None
    length: int = "#./inferred_length"  # pyright: ignore

    @property
    def inferred_length(self) -> int:
        return int(np.ceil((self.pulse_length + self.padding_length) / 4) * 4)

    def waveform_function(self):
        if self.pulse_length <= 0:
            raise ValueError("GaussianFilteredSquarePulse.pulse_length must be positive")
        if self.padding_length < 0:
            raise ValueError(
                "GaussianFilteredSquarePulse.post_zero_padding_length must be non-negative"
            )
        if self.gaussian_filter_frequency_mhz <= 0:
            raise ValueError(
                "GaussianFilteredSquarePulse.gaussian_filter_frequency_mhz must be positive (MHz)"
            )
        if self.sample_rate <= 0:
            raise ValueError("GaussianFilteredSquarePulse.sample_rate must be positive (Hz)")

        if self.amplitude == 0:
            return np.zeros(self.length, dtype=np.float64)

        from scipy.ndimage import gaussian_filter1d

        zero_pad_len = self.length - self.pulse_length
        left_pad = zero_pad_len // 2
        right_pad = zero_pad_len - left_pad
        env = np.concatenate(
            (
                np.zeros(left_pad, dtype=np.float64),
                self.amplitude * np.ones(self.pulse_length, dtype=np.float64),
                np.zeros(right_pad, dtype=np.float64),
            )
        )
        f_hz = self.gaussian_filter_frequency_mhz * 1e6
        sigma = self.sample_rate / (2.0 * np.pi * f_hz)
        env = gaussian_filter1d(env, sigma=sigma)
        peak = float(np.max(np.abs(env)))
        if peak > 0:
            env = env * (abs(self.amplitude) / peak)
        else:
            env = np.zeros(self.length, dtype=np.float64)

        if self.axis_angle is not None:
            env = env * np.exp(1j * self.axis_angle)
        return env


@quam_dataclass
class DrachmaReadoutPulse(ReadoutPulse):
    """DRACHMA readout scheme, as described in Jerger et al.,
    "Dispersive Qubit Readout with Intrinsic Resonator Reset" (arXiv:2406.04891).

    The pulse is built from the analytic trial function a_T(t) = sin^3(pi t / Tp)
    and inverted through the state-dependent resonator response, following
    Eqs. (6)-(7) of the paper:ø

        a_in(t) = [ prod_j (kappa/2 + i*chi_j + d/dt) ] a_T(t) / kappa^(N/2)

    where chi_j are the dispersive shifts of each computational state relative
    to the drive carrier and kappa is the resonator linewidth. For N=2 states
    this is just a second-order differential operator acting on a_T(t), so we
    apply it directly in the time domain -- no FFT/deconvolution required.

    IMPORTANT: detuning_ground_hz / detuning_excited_hz are defined relative
    to the drive carrier, which the paper places halfway between the
    ground- and excited-state resonator frequencies (detuning_{0,1} = +-chi
    in the paper's notation, where chi is the dispersive shift).

    NOTE: the paper itself uses a single shared kappa for all states in Eq. (7)
    above -- there is no per-state kappa_j anywhere in Jerger et al. The split
    into kappa_ground_hz / kappa_excited_hz below is OUR OWN extension, not a
    result from the paper. It is motivated by the generic input-output equation
    for a driven-dissipative resonator conditioned on state j,
    da_j/dt = -(kappa_j/2 + i*chi_j)*a_j + sqrt(kappa_j)*a_in(t), which gives
    each factor in the product its own kappa_j when the resonator linewidth is
    state-dependent in practice (e.g. state-dependent Purcell decay or extra
    loss channels when the qubit is excited). We generalize the normalization
    from kappa^(N/2) in Eq. (7) to sqrt(kappa_ground_hz * kappa_excited_hz),
    which reduces to the original formula when kappa_ground_hz == kappa_excited_hz.
    This extension has not been validated against the paper or experimentally;
    treat it as a heuristic, not a derived result.

    SELF-KERR (zeta_ground_hz / zeta_excited_hz, optional, default 0): the paper's
    Section II.4 documents a real state-dependent effect -- self-Kerr -- where the
    dispersive shift becomes amplitude-dependent: chi_j -> chi_j + 4*zeta_j*|a_j(t)|^2
    (their Eq. 8), with measured zeta_0/2pi = -175 Hz, zeta_1/2pi = -56 Hz in their
    device. We implement their single-pass (non-iterative) correction, Eqs. (9)-(10),
    generalized with our per-state kappa_j:

        a_j~(t) = [kappa_k/2 + i*chi_k + d/dt] a_T(t) / sqrt(kappa_k),  k = 1-j  (Eq. 9)
        a_in(t) = [prod_j (kappa_j/2 + i*(chi_j + 4*zeta_j*|a_j~(t)|^2) + d/dt)]
                  a_T(t) / sqrt(kappa_ground_hz * kappa_excited_hz)        (Eq. 10)

    AMPLITUDE AND FIELD SCALE: the target cavity envelope is s*a_T(t), and the
    played waveform a_in is built from it with no rescaling afterwards. s is chosen
    in closed form so that the no-Kerr waveform has max|a_in| = amplitude. The same
    s*a_T(t) feeds the field estimate a_j~(t) of Eq. 9, so that estimate is the
    field the played waveform produces, in AWG-amplitude units. The unknown line
    gain G between the AWG and the resonator therefore only enters through
    zeta_phys * G^2: zeta_*_hz is an effective per-setup value that must be fitted
    (as in the paper), but once fitted it transfers across amplitude and length.
    Leaving zeta_ground_hz and zeta_excited_hz at their default of 0 exactly
    recovers the no-Kerr waveform. If self-Kerr pushes max|I| or max|Q| above 1,
    waveform_function raises.

    OPTIONAL EXTENSION (not implemented): with self-Kerr the actual peak drifts from
    amplitude, since s ignores the Kerr term. With paper-like kappa/chi this stays
    within ~0.1% for Kerr shifts of tens of kHz and ~1% near 100 kHz. If an exact
    peak is ever needed, solve max|a_in(s)| = amplitude for s with a bracketed
    root-find (e.g. scipy.optimize.brentq), at ~0.4 ms per pulse plus a one-time
    scipy import of ~200 ms.

    kappa_*_hz, detuning_*_hz, and zeta_*_hz are given in Hz and converted internally
    (via a factor of 1/sample_rate) to the per-sample units used by kappa/2pi,
    chi/2pi, zeta/2pi in the paper (e.g. for sample_rate = 1e9 Sa/s, kappa/2pi =
    0.5647 MHz -> kappa_ground_hz = 564700).

    Args:
        sample_rate (float): Sample rate in Hz used to convert kappa_*_hz,
            detuning_*_hz, and zeta_*_hz to per-sample units (default 1e9, i.e. 1
            sample = 1 ns).
        padding (tuple): ``(value, length_ns)`` (default ``(0, 0)``, i.e. none). The
            last ``length_ns`` of the pulse is a constant ``value`` (|value| <= 1)
            appended after the DRACHMA waveform. ``length`` remains the TOTAL
            length, so the DRACHMA core spans ``length - length_ns`` samples and
            the amplitude normalization applies to the core only.
    """

    amplitude: float  # peak of |a_in| of the no-Kerr waveform, within [0, 0.99]; with self-Kerr the actual peak can drift slightly
    kappa_ground_hz: float  # kappa_g/(2*pi), resonator linewidth for |g>, Hz
    kappa_excited_hz: float  # kappa_e/(2*pi), resonator linewidth for |e>, Hz
    detuning_ground_hz: float  # detuning of ground state relative to carrier, Hz
    detuning_excited_hz: float  # detuning of excited state relative to carrier, Hz
    zeta_ground_hz: float = 0.0  # ground-state self-Kerr coeff, zeta_0/(2*pi), Hz
    zeta_excited_hz: float = 0.0  # excited-state self-Kerr coeff, zeta_1/(2*pi), Hz
    depletion_time_ns: int = (
        16  # extra time after the pulse to wait for the resonator to decay before measurement
    )
    # (value, length_ns): constant padding appended to the end of the pulse. A list is accepted
    # because tuples are stored as JSON lists in the QUAM state.
    padding: Union[tuple, list] = (0, 0)
    sample_rate: float = 1e9

    def __post_init__(self) -> None:
        self._validate_amplitude()
        self._validate_padding()
        return super().__post_init__()

    def _padding_samples(self):
        """Return ``(value, n_pad)``: the padding level and its length in samples.
        ``padding`` may be a tuple or a list (JSON round-trip)."""
        try:
            value, length_ns = self.padding
        except (TypeError, ValueError):
            raise ValueError(
                f"DrachmaReadoutPulse.padding must be (value, length_ns) (got {self.padding!r})"
            ) from None
        return value, int(round(length_ns * self.sample_rate / 1e9))

    def _validate_padding(self):
        if isinstance(self.padding, str) or any(isinstance(x, str) for x in (self.padding or ())):
            return  # unresolved QUAM reference
        value, n_pad = self._padding_samples()
        if n_pad < 0:
            raise ValueError(
                f"DrachmaReadoutPulse.padding length_ns must be non-negative (got {self.padding})"
            )
        if abs(value) > 1:
            raise ValueError(
                f"DrachmaReadoutPulse.padding value must be within [-1, 1] (got {value})"
            )

    def _validate_amplitude(self):
        if isinstance(self.amplitude, str):
            return
        if not 0 <= self.amplitude <= MAX_DRACHMA_AMPLITUDE:
            raise ValueError(
                f"DrachmaReadoutPulse.amplitude must be within [0, {MAX_DRACHMA_AMPLITUDE}] "
                f"(got {self.amplitude})"
            )

    def _trial_function(self, n_samples=None):
        """sin^3(pi t / Tp), sampled so BOTH endpoints are exactly zero.
        (Needed because the smoothness condition requires a_T and its first
        N-1 derivatives to vanish at t=0 and t=Tp; np.arange(n)/n
        never actually reaches the second boundary.)"""
        n_samples = self.length if n_samples is None else n_samples
        theta = np.pi * np.arange(n_samples) / (n_samples - 1)
        return np.sin(theta) ** 3

    @staticmethod
    def _apply_first_order_operator(signal, kappa, detuning, dt=1.0):
        """Apply (kappa/2 + i*detuning + d/dt) to signal via a centered finite
        difference for d/dt. detuning may be a scalar (constant chi_j) or a
        per-sample array (Kerr-corrected, time-varying chi_j(t))."""
        return (kappa / 2 + 1j * detuning) * signal + np.gradient(signal, dt)

    def _kerr_shifted_detunings(self, a_T, scale):
        """Eq. (9) generalized with per-state kappa_j: a one-shot (non-iterative)
        estimate of each state's intracavity field, used only to evaluate the
        self-Kerr correction chi_j -> chi_j + 4*zeta_j*|a_j~(t)|^2 (Eq. 10). No-op
        (returns the plain constant detunings) when zeta_ground_hz and
        zeta_excited_hz are both 0.

        The field in state j is built with the OTHER state's operator: solving
        L_j a_j = sqrt(kappa_j) * a_in with a_in = L_0 L_1 a_T / sqrt(kappa_0 kappa_1)
        cancels L_j, leaving a_j = L_{1-j} a_T / sqrt(kappa_{1-j}). The paper writes
        Eq. (9) with matching indices, which gives the same |a_j~| only when kappa
        is shared and chi_0 = -chi_1.

        ``scale`` must be the same factor applied to a_T when building the played
        waveform, so the field estimate is the field that waveform produces."""
        a_T_scaled = scale * a_T
        to_per_sample = 2 * np.pi / self.sample_rate
        kappas = (
            self.kappa_ground_hz * to_per_sample,
            self.kappa_excited_hz * to_per_sample,
        )
        detunings = (
            self.detuning_ground_hz * to_per_sample,
            self.detuning_excited_hz * to_per_sample,
        )
        zetas = (self.zeta_ground_hz * to_per_sample, self.zeta_excited_hz * to_per_sample)
        corrected_detunings = []
        for j in range(2):
            other = 1 - j
            a_tilde = self._apply_first_order_operator(a_T_scaled, kappas[other], detunings[other])
            a_tilde = a_tilde / np.sqrt(kappas[other])
            corrected_detunings.append(detunings[j] + 4 * zetas[j] * np.abs(a_tilde) ** 2)
        return corrected_detunings

    def _waveform_at_scale(self, a_T, scale, include_kerr=True):
        """a_in for the target cavity envelope ``scale * a_T``, with no rescaling."""
        kappa_ground = 2 * np.pi * self.kappa_ground_hz / self.sample_rate
        kappa_excited = 2 * np.pi * self.kappa_excited_hz / self.sample_rate
        if include_kerr:
            detuning_ground_t, detuning_excited_t = self._kerr_shifted_detunings(a_T, scale)
        else:
            detuning_ground_t = 2 * np.pi * self.detuning_ground_hz / self.sample_rate
            detuning_excited_t = 2 * np.pi * self.detuning_excited_hz / self.sample_rate

        a_in = self._apply_first_order_operator(scale * a_T, kappa_excited, detuning_excited_t)
        a_in = self._apply_first_order_operator(a_in, kappa_ground, detuning_ground_t)
        return a_in / np.sqrt(kappa_ground * kappa_excited)

    def waveform_function(self):
        """Constructs a_in(t) per Eq. (7)/Eq. (10), applying the state factors
        as first-order differential operators sequentially on a_T(t) =
        sin^3(pi t / Tp). Sequential (rather than expanding the product into a
        constant-coefficient polynomial in D) is required because the
        self-Kerr-corrected chi_j(t) (see _kerr_shifted_detunings) is a
        per-sample array, not a scalar, when zeta_ground_hz/zeta_excited_hz are
        nonzero; with zeta=0 this reduces exactly to the plain Eq. (7) waveform.

        prod_{j=0}^{1} acting on a_T means operator_0 . operator_1, so the
        excited-state (j=1) factor is applied first, then the ground-state
        (j=0) factor is applied to that result.
        """
        self._validate_padding()
        pad_value, n_pad = self._padding_samples()
        n_core = self.length - n_pad
        if n_core < 2:
            raise ValueError(
                "DrachmaReadoutPulse core length (length - padding) must be at least 2 samples "
                f"(got {n_core}); the trial function is undefined for length == 1."
            )
        if self.kappa_ground_hz <= 0:
            raise ValueError(
                f"DrachmaReadoutPulse.kappa_ground_hz must be positive (got {self.kappa_ground_hz})"
            )
        if self.kappa_excited_hz <= 0:
            raise ValueError(
                f"DrachmaReadoutPulse.kappa_excited_hz must be positive (got {self.kappa_excited_hz})"
            )
        if self.sample_rate <= 0:
            raise ValueError(
                f"DrachmaReadoutPulse.sample_rate must be positive (got {self.sample_rate})"
            )

        self._validate_amplitude()
        padding = np.full(n_pad, pad_value, dtype=complex)
        if self.amplitude == 0:
            return np.concatenate([np.zeros(n_core, dtype=complex), padding])

        a_T = self._trial_function(n_core)
        linear_peak = np.max(np.abs(self._waveform_at_scale(a_T, 1.0, include_kerr=False)))
        if linear_peak == 0:
            raise ValueError(
                "DrachmaReadoutPulse waveform_function produced an all-zero waveform "
                "before normalization; cannot normalize to the requested amplitude."
            )
        a_in = self._waveform_at_scale(a_T, self.amplitude / linear_peak)

        peak_i = np.max(np.abs(a_in.real))
        peak_q = np.max(np.abs(a_in.imag))
        if peak_i > 1 or peak_q > 1:
            raise ValueError(
                f"DrachmaReadoutPulse waveform exceeds the [-1, 1] output range "
                f"(max|I| = {peak_i:.4f}, max|Q| = {peak_q:.4f}, amplitude = {self.amplitude}). "
                "Self-Kerr (zeta_ground_hz / zeta_excited_hz) is the likely cause: it pushes "
                "the peak above the no-Kerr estimate used to scale the pulse. Reduce zeta "
                "or the amplitude."
            )
        return np.concatenate([a_in, padding])


# Hann kernel: full width w divided by the 10-90% rise time of the edge it produces.
_HANN_WIDTH_PER_RISE_TIME = 2.0737


@quam_dataclass
class SteppedDepletionReadoutPulse(ReadoutPulse):
    """Smoothed +A / -A / +A readout pulse that leaves the resonator empty for both qubit states.

    For a drive bounded by |a_in| <= A, the g/e separation integral |a_g - a_e|^2 dt is largest
    when the drive always sits at the bound. With both states required to end empty, this gives
    +A on [0, t1), -A on [t1, t2), +A on [t2, Ts], where t1 and t2 solve

        exp(lam*t2) - exp(lam*t1) = (exp(lam*Ts) - 1) / 2,    lam = kappa/2 + i*chi

    and 2*chi = 2*pi*resonator_splitting_hz. The drive is real and the carrier sits halfway between
    the g and e resonator frequencies, so a_e = conj(a_g) and one solution empties both states.

    SMOOTHING: the ideal steps are convolved with a unit-area Hann kernel of width w, and the ideal
    pulse is shortened to Ts = length - w. The resonator is linear and time-invariant, so its
    response is convolved with the same kernel: it is still zero from Ts + w = length onwards, and
    t1, t2 need no re-solving for the edge shape. The cost is separation, through the shorter Ts.

    WHEN TO USE: pulses of about 4/kappa to 5/kappa. There, with resonator_splitting_hz / kappa_hz
    up to about 4.5, it separates more than DrachmaReadoutPulse both at the same amplitude and at the
    same peak photon number. It is not optimal at a fixed photon number: t1 and t2 are chosen for a
    drive limited by the output range. Much shorter pulses only gain when limited by the amplitude.

    CHOOSING rise_time_ns: slow enough not to excite resonators on the same feed line, and no slower.
    The kernel spectrum has its first null at 2/w, i.e. a detuning of about 0.96 / rise_time_ns GHz.

    ASSUMPTIONS AND POSSIBLE EXTENSIONS (not implemented):
        - State-dependent kappa: t1 and t2 cannot empty both states when kappa_g != kappa_e. Letting
          the phases of the second and third segments vary as well gives 4 unknowns for the 4 real
          conditions (a root find starting from the present solution) at the same peak amplitude.
        - Carrier away from the midpoint: multiply the smoothed waveform by
          exp(-i*(detuning_g + detuning_e)/2*t), with detunings as in DrachmaReadoutPulse. The g/e
          difference then rotates in time and needs complex integration weights.
        - A fourth segment: increases the separation at fixed amplitude once
          resonator_splitting_hz * length is above about 2.3 (e.g. 5/kappa with splitting/kappa > 3).
          It leaves one free switching time, which needs a 1D optimization.
        - Self-Kerr: not corrected; it makes the resonator nonlinear, so depletion is approximate.

    Args:
        amplitude (float): Plateau level A, within [0, 0.99]. |waveform| never exceeds it.
        kappa_hz (float): Resonator linewidth kappa/(2*pi) in Hz, shared by both states.
        resonator_splitting_hz (float): Full distance |f_g - f_e| between the resonator frequencies
            with the qubit in g and in e, in Hz. This is TWICE the chi of Jerger et al.
            (arXiv:2406.04891) and twice |qubit.chi|; it equals
            |detuning_ground_hz - detuning_excited_hz| of DrachmaReadoutPulse.
        rise_time_ns (float): 10-90% rise time of the edges in ns (default 14).
        t1_shift_ns (float): Added to the computed t1, to tune the depletion on hardware (default 0).
        t2_shift_ns (float): Added to the computed t2 (default 0).
        depletion_time_ns (int): Extra wait after the pulse, as in DrachmaReadoutPulse (default 16).
        sample_rate (float): Sample rate in Hz (default 1e9).
    """

    amplitude: float
    kappa_hz: float
    resonator_splitting_hz: float
    rise_time_ns: float = 14.0
    t1_shift_ns: float = 0.0
    t2_shift_ns: float = 0.0
    depletion_time_ns: int = 16
    sample_rate: float = 1e9

    def __post_init__(self) -> None:
        self._validate_amplitude()
        return super().__post_init__()

    def _validate_amplitude(self):
        if isinstance(self.amplitude, str):
            return  # unresolved QUAM reference
        if not 0 <= self.amplitude <= MAX_DRACHMA_AMPLITUDE:
            raise ValueError(
                f"SteppedDepletionReadoutPulse.amplitude must be within "
                f"[0, {MAX_DRACHMA_AMPLITUDE}] (got {self.amplitude})"
            )

    def _validate(self):
        self._validate_amplitude()
        for name in ("kappa_hz", "resonator_splitting_hz", "rise_time_ns", "sample_rate"):
            if getattr(self, name) <= 0:
                raise ValueError(
                    f"SteppedDepletionReadoutPulse.{name} must be positive "
                    f"(got {getattr(self, name)})"
                )

    @staticmethod
    def _solve_switching_times(kappa, chi, duration):
        """t1, t2 of the ideal (unsmoothed) pulse; ``lam = kappa/2 + i*chi`` in rad per time unit.

        For a given t1, the modulus of the depletion condition fixes t2, which leaves one real
        equation (the phase) for t1. Several solutions exist only for splitting/kappa above about 6;
        the one with the largest separation is returned."""
        from scipy.optimize import brentq

        lam = kappa / 2 + 1j * chi
        # Condition multiplied by exp(-lam*duration), so that long pulses do not overflow.
        target = (1 - np.exp(-lam * duration)) / 2

        def t2_and_phase_error(t1):
            z = target + np.exp(lam * (t1 - duration))
            t2 = duration + 2 / kappa * np.log(np.abs(z))
            return t2, np.exp(1j * (np.angle(z) - chi * (t2 - duration)))

        grid = np.linspace(0, duration, 4001)
        _, error = t2_and_phase_error(grid)
        crossings = np.flatnonzero(
            (error.imag[:-1] * error.imag[1:] < 0) & (error.real[:-1] > 0) & (error.real[1:] > 0)
        )
        solutions = []
        for i in crossings:
            t1 = brentq(lambda t: t2_and_phase_error(t)[1].imag, grid[i], grid[i + 1])
            t2 = t2_and_phase_error(t1)[0]
            # t1 = 0, t2 = duration is not a solution, only guard against end-point round-off.
            if 1e-6 * duration < t1 < t2 < (1 - 1e-6) * duration:
                solutions.append((t1, t2))
        if not solutions:
            raise ValueError(
                "SteppedDepletionReadoutPulse found no switching times that empty the resonator for "
                f"both states (kappa = {kappa}, chi = {chi}, duration = {duration})."
            )

        def separation(times):
            field = np.zeros_like(grid, dtype=complex)
            for start, step in ((0, 1), (times[0], -2), (times[1], 2)):
                field += step * (1 - np.exp(-lam * np.clip(grid - start, 0, None)))
            return np.sum((field / lam).imag ** 2)

        return max(solutions, key=separation)

    def _timing(self):
        """``(t1, t2, ideal_length, kernel_width)`` in samples, with the hardware shifts applied."""
        samples_per_ns = self.sample_rate / 1e9
        width = _HANN_WIDTH_PER_RISE_TIME * self.rise_time_ns * samples_per_ns
        ideal_length = self.length - width
        if ideal_length <= 0:
            raise ValueError(
                f"SteppedDepletionReadoutPulse.rise_time_ns = {self.rise_time_ns} needs a smoothing "
                f"width of {width:.1f} samples, which does not fit in length = {self.length}."
            )
        t1, t2 = self._solve_switching_times(
            kappa=2 * np.pi * self.kappa_hz / self.sample_rate,
            chi=np.pi * self.resonator_splitting_hz / self.sample_rate,  # half the splitting
            duration=ideal_length,
        )
        t1 += self.t1_shift_ns * samples_per_ns
        t2 += self.t2_shift_ns * samples_per_ns
        if not 0 < t1 < t2 < ideal_length:
            raise ValueError(
                "SteppedDepletionReadoutPulse t1_shift_ns / t2_shift_ns break the order "
                f"0 < t1 < t2 < {ideal_length:.1f} (t1 = {t1:.1f}, t2 = {t2:.1f} samples)."
            )
        return t1, t2, ideal_length, width

    def waveform_function(self):
        self._validate()
        t1, t2, ideal_length, width = self._timing()
        if min(t1, t2 - t1, ideal_length - t2) < width:
            warnings.warn(
                f"SteppedDepletionReadoutPulse: a segment is shorter than the smoothing width "
                f"({width:.0f} samples), so it may not reach the full amplitude. The resonator is "
                "still emptied, but separation is lost; reduce rise_time_ns or increase length.",
                stacklevel=2,
            )

        # The convolution is done analytically (integral of the Hann kernel) and sampled mid-sample.
        t = np.arange(self.length) + 0.5

        def edge(start):
            u = np.clip((t - start) / width, 0, 1)
            return u - np.sin(2 * np.pi * u) / (2 * np.pi)

        return self.amplitude * (edge(0) - 2 * edge(t1) + 2 * edge(t2) - edge(ideal_length))
