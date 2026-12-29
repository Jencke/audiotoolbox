"""Definition for the Signal class."""

from typing import Any, Type, cast, Union

import numpy as np
from scipy.signal import hilbert

from . import base_signal
from .freqdomain_signal import FrequencyDomainSignal
from .stats import SignalStats
from .time_frequency import TimeFrequency
from .viz import Visualization
import warnings

# Import all mixins
from .signal_mixins import (
    AnalysisMixin,
    GenerationMixin,
    ModificationMixin,
    IOMixin,
    FilteringMixin,
)


class Signal(
    base_signal.BaseSignal,
    AnalysisMixin,
    GenerationMixin,
    ModificationMixin,
    IOMixin,
    FilteringMixin,
):
    """Base class for signals in the timedomain.

    Parameters
    ----------
    n_channels : int or tuple
        Number of channels to be used, can be N-dimensional
    duration : float
        Stimulus duration in seconds
    fs : int
        Sampling rate  in Hz
    dtype : type, optional
        Datatype of the array (default is float)

    Returns
    -------
    Signal : The new signal object.

    Examples
    --------
    Create a 1 second long signal with two channels at a sampling rate
    of 48 kHz

    >>> sig = audiotoolbox.Signal(2, 1, 48000)
    >>> print(sig.shape)
    (4800, 2)

    """

    def __new__(
        cls: Type[base_signal.BaseSignal],
        n_channels: Union[int, tuple, list],
        duration: float,
        fs: int,
        dtype: Any = float,
    ):
        """Create new objects."""
        obj = super().__new__(cls, n_channels, duration, fs, dtype)
        return cast(Signal, obj)

    def __array_finalize__(self, obj):
        """Finalyze signal."""
        # Finalize Array __new__ is only called when directly
        # creating a new object.  When copying or templating, __new__ is
        # not called which is why init code should be put in
        # __array_finalize__

        base_signal.BaseSignal.__array_finalize__(self, obj)

        if obj is None:
            # When creating new array
            self.time_offset = 0
        else:
            # When copying or slicing
            self.time_offset = getattr(obj, "time_offset", None)

        return obj

    @property
    def stats(self) -> SignalStats:
        """Statistical properties of the signal."""
        if not hasattr(self, "_stats") or self._stats.sig is not self:
            self._stats = SignalStats(self)
        return self._stats

    @property
    def time_frequency(self) -> TimeFrequency:
        """Time-frequency analysis methods for the signal."""
        if (
            not hasattr(self, "_time_frequency")
            or self._time_frequency.sig is not self
        ):
            self._time_frequency = TimeFrequency(self)
        return self._time_frequency

    @property
    def viz(self) -> Visualization:
        """Visualization methods for the signal."""
        if not hasattr(self, "_viz") or self._viz.sig is not self:
            self._viz = Visualization(self)
        return self._viz

    @property
    def time(self):
        r"""Time vector for the signal."""
        dt = 1.0 / self.fs
        nsamp = self.n_samples
        time = np.arange(nsamp) * dt

        time += self.time_offset
        return time

    def plot(self, ax=None):
        warnings.warn(
            "Use sig.viz.plot() instead of sig.plot()", DeprecationWarning, stacklevel=2
        )
        fig, ax = self.viz.plot(ax=ax)
        return fig, ax

    def to_freqdomain(self):
        r"""Convert to frequency domain by applying a DFT.

        This function returns a frequency domain representation of the
        signal.

        As opposed to most methods, this conversion is not in-place
        but a new :meth:`audiotoolbox.FrequencyDomainSignal` object is
        returned

        Returns
        -------
        FrequencyDomainSignal :
            The frequency domain representation of the signal

        """
        fd = FrequencyDomainSignal(
            self.n_channels, self.duration, self.fs, dtype=complex
        )
        fd.from_timedomain(self)

        return fd

    def to_analytical(self):
        r"""Convert to analytical signal representation.

        This function converts the signal into its analytical
        representation. The function is not applied inplace but a new
        signal with datatype complex is returned

        Returns
        -------
        The analytical signal : Signal

        """
        if np.iscomplexobj(self):
            fd_signal = self.to_freqdomain()
            return fd_signal.to_analytical().to_timedomain()

        analytical = hilbert(np.asarray(self), axis=0)
        return as_signal(analytical, self.fs)


def as_signal(signal, fs) -> Signal:
    """Convert Numpy array to Signal class.

    Parameters
    ----------
    signal : ndarray
        The input array
    fs : int
        The sampling rate in Hz

    Returns
    -------
    The converted signal : Signal

    """
    # if already signal class
    if isinstance(signal, Signal):
        return signal
    else:
        duration = len(signal) / fs
        if np.ndim(signal) == 0:
            n_channels = 1
        else:
            n_channels = signal.shape[1:]

        sig_out = Signal(n_channels, duration, fs, dtype=signal.dtype)
        sig_out[:] = signal
    return sig_out


__all__ = ["Signal", "as_signal"]
