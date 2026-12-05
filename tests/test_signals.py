import numpy as np
import pytest

from src.signals import ToneBand, add_awgn, make_dataset, multitone, power, random_multitone, snr_db


def test_bin_centered_tone_peaks_at_its_bin():
    n, k = 1024, 50
    x = multitone(n, [k / n], [1.0], [0.3])
    spectrum = np.abs(np.fft.rfft(x))
    assert int(np.argmax(spectrum)) == k
    # A bin-centered tone has no leakage: every other bin is near zero.
    assert np.max(np.delete(spectrum, k)) < 1e-9 * spectrum[k]


def test_tone_power_is_half_amplitude_squared():
    n, a = 4096, 0.8
    x = multitone(n, [64 / n], [a], [1.1])
    assert power(x) == pytest.approx(a**2 / 2, rel=1e-12)


def test_two_tone_powers_add():
    n = 4096
    x = multitone(n, [64 / n, 300 / n], [1.0, 0.5], [0.0, 2.0])
    assert power(x) == pytest.approx(0.5 + 0.125, rel=1e-12)


def test_snr_db_uses_power_ratio():
    # Error power 0.01 against signal power 1: 10 log10(100) = 20 dB, not 40.
    x = np.ones(1000)
    assert snr_db(x, x + 0.1) == pytest.approx(20.0, abs=1e-9)
    assert snr_db(2 * x, 2 * x - 0.2) == pytest.approx(20.0, abs=1e-9)


@pytest.mark.parametrize("target", [-5.0, 0.0, 10.0])
def test_awgn_noise_power_matches_formula(target):
    rng = np.random.default_rng(6)
    x = multitone(65536, [0.07], [1.0], [0.0])
    _, w = add_awgn(x, target, rng)
    # Expected noise power is 0.5 / 10**(target/10), checked without snr_db.
    assert np.var(w) == pytest.approx(0.5 / 10 ** (target / 10), rel=0.03)


@pytest.mark.parametrize("target", [-5.0, 0.0, 10.0, 20.0])
def test_awgn_hits_target_snr(target):
    rng = np.random.default_rng(1)
    x = multitone(65536, [0.05, 0.11], [1.0, 0.7], [0.0, 1.0])
    noisy, w = add_awgn(x, target, rng)
    assert snr_db(x, noisy) == pytest.approx(target, abs=0.1)
    assert np.allclose(noisy - x, w)


def test_awgn_noise_is_white():
    rng = np.random.default_rng(2)
    _, w = add_awgn(np.ones(65536), 0.0, rng)
    acf = np.correlate(w[:4096], w[:4096], "full")[4095:] / np.dot(w[:4096], w[:4096])
    # Off-zero lags of white noise stay within about 4/sqrt(N).
    assert np.max(np.abs(acf[1:20])) < 4 / np.sqrt(4096)


def test_random_tones_stay_in_band():
    band = ToneBand(f_lo=0.02, f_hi=0.1, n_tones=5)
    rng = np.random.default_rng(3)
    for _ in range(50):
        _, p = random_multitone(256, band, rng)
        assert np.all((p["freqs"] >= 0.02) & (p["freqs"] <= 0.1))
        assert np.all((p["amps"] >= 0.5) & (p["amps"] <= 1.0))


def test_bad_band_rejected():
    with pytest.raises(ValueError):
        ToneBand(f_lo=0.2, f_hi=0.1)
    with pytest.raises(ValueError):
        ToneBand(f_hi=0.5)


def test_dataset_shape_dtype_and_seed():
    c1, n1, s1 = make_dataset(8, 512, (0, 10), seed=7)
    c2, n2, s2 = make_dataset(8, 512, (0, 10), seed=7)
    c3, _, _ = make_dataset(8, 512, (0, 10), seed=8)
    assert c1.shape == n1.shape == (8, 512)
    assert c1.dtype == np.float32
    assert np.array_equal(c1, c2) and np.array_equal(n1, n2) and np.array_equal(s1, s2)
    assert not np.array_equal(c1, c3)
    assert np.all((s1 >= 0) & (s1 <= 10))


def test_dataset_per_example_snr_matches_label():
    clean, noisy, snrs = make_dataset(64, 8192, (-5, 15), seed=4)
    measured = np.array([snr_db(c.astype(np.float64), y.astype(np.float64)) for c, y in zip(clean, noisy)])
    # 8192 samples gives about 0.07 dB std per example.
    assert np.max(np.abs(measured - snrs)) < 0.4
    assert np.mean(measured - snrs) == pytest.approx(0.0, abs=0.05)


def test_ensemble_spectrum_is_flat_in_band_and_empty_outside():
    band = ToneBand(f_lo=0.05, f_hi=0.2, n_tones=3)
    clean, _, _ = make_dataset(400, 1024, (10, 10), band=band, seed=5)
    win = np.hanning(1024)
    psd = np.mean(np.abs(np.fft.rfft(clean * win, axis=1)) ** 2, axis=0)
    f = np.fft.rfftfreq(1024)
    # Single bins hold about 8 tones each, so compare sub-band means, not bins.
    edges = np.linspace(0.07, 0.18, 5)
    sub = np.array([psd[(f >= a) & (f < b)].mean() for a, b in zip(edges[:-1], edges[1:])])
    outside = psd[(f > 0.3)]
    assert sub.min() / sub.max() > 0.7
    assert outside.max() < 1e-3 * sub.mean()
