"""Multi-tone signals and white Gaussian noise. Frequencies are in cycles/sample, Nyquist = 0.5."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToneBand:
    f_lo: float = 0.01
    f_hi: float = 0.15
    n_tones: int = 3
    amp_lo: float = 0.5
    amp_hi: float = 1.0

    def __post_init__(self):
        if not 0.0 <= self.f_lo < self.f_hi < 0.5:
            raise ValueError("need 0 <= f_lo < f_hi < 0.5 cycles/sample")
        if self.n_tones < 1:
            raise ValueError("need at least one tone")


def multitone(n, freqs, amps, phases):
    """x[n] = sum_k A_k sin(2 pi f_k n + phi_k)."""
    t = np.arange(n)[:, None]
    freqs, amps, phases = (np.asarray(v, dtype=np.float64)[None, :] for v in (freqs, amps, phases))
    return (amps * np.sin(2 * np.pi * freqs * t + phases)).sum(axis=1)


def random_multitone(n, band, rng):
    """One draw of K tones in the band. Returns the signal and its tone parameters."""
    freqs = rng.uniform(band.f_lo, band.f_hi, band.n_tones)
    amps = rng.uniform(band.amp_lo, band.amp_hi, band.n_tones)
    phases = rng.uniform(0.0, 2 * np.pi, band.n_tones)
    return multitone(n, freqs, amps, phases), {"freqs": freqs, "amps": amps, "phases": phases}


def power(x):
    return float(np.mean(np.square(x)))


def add_awgn(x, snr_db, rng):
    """Add white Gaussian noise scaled to this signal's measured power. Returns (noisy, noise)."""
    sigma2 = power(x) / 10 ** (snr_db / 10)
    w = rng.normal(0.0, np.sqrt(sigma2), size=np.shape(x))
    return x + w, w


def snr_db(clean, estimate):
    """10 log10 of signal power over error power."""
    err = np.sum(np.square(np.asarray(clean) - np.asarray(estimate)))
    if err == 0:
        return float("inf")
    return float(10 * np.log10(np.sum(np.square(clean)) / err))


def make_dataset(n_examples, length, snr_range_db, band=ToneBand(), seed=0):
    """Clean and noisy arrays of shape (n_examples, length), float32, plus each example's input SNR."""
    rng = np.random.default_rng(seed)
    lo, hi = snr_range_db
    clean = np.empty((n_examples, length), dtype=np.float64)
    noisy = np.empty_like(clean)
    snrs = rng.uniform(lo, hi, n_examples)
    for i in range(n_examples):
        clean[i], _ = random_multitone(length, band, rng)
        noisy[i], _ = add_awgn(clean[i], snrs[i], rng)
    return clean.astype(np.float32), noisy.astype(np.float32), snrs
