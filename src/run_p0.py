"""P0: check the signal generator and save figures plus metrics.json to results/p0/."""
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
import scipy
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.signals import ToneBand, add_awgn, make_dataset, multitone, power, random_multitone, snr_db  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "p0"
SEED = 0
BAND = ToneBand()


def snr_accuracy(rng):
    rows = []
    x = multitone(65536, [0.05, 0.11], [1.0, 0.7], [0.0, 1.0])
    for target in (-5.0, 0.0, 5.0, 10.0, 20.0):
        noisy, _ = add_awgn(x, target, rng)
        m = snr_db(x, noisy)
        rows.append({"target_db": target, "measured_db": round(m, 4), "error_db": round(m - target, 4)})
    return rows


def ensemble_psd(n_examples=400, length=1024):
    clean, noisy, _ = make_dataset(n_examples, length, (0, 0), band=BAND, seed=SEED)
    win = np.hanning(length)
    f = np.fft.rfftfreq(length)
    ps = lambda a: np.mean(np.abs(np.fft.rfft(a * win, axis=1)) ** 2, axis=0)  # noqa: E731
    return f, ps(clean.astype(np.float64)), ps((noisy - clean).astype(np.float64))


def wiener_gain(snr_lo_db, snr_hi_db, band=BAND, n_grid=20001):
    """In-band Wiener gain g = 1 / (1 + 2B E[sigma^2]/E[P_x]) for SNR uniform in dB over [lo, hi]."""
    s = np.linspace(snr_lo_db, snr_hi_db, n_grid)
    ratio = float(np.mean(10 ** (-s / 10)))
    return 1.0 / (1.0 + 2 * (band.f_hi - band.f_lo) * ratio), ratio


def ideal_mask_snr(gain, snr_in_db=0.0, n_examples=200, length=4096, seed=1):
    """Mean output SNR of an ideal FFT mask: gain in band, 0 outside."""
    clean, noisy, _ = make_dataset(n_examples, length, (snr_in_db, snr_in_db), band=BAND, seed=seed)
    f = np.abs(np.fft.fftfreq(length))
    mask = np.where((f >= BAND.f_lo) & (f <= BAND.f_hi), gain, 0.0)
    out = np.real(np.fft.ifft(np.fft.fft(noisy.astype(np.float64), axis=1) * mask, axis=1))
    return float(np.mean([snr_db(c.astype(np.float64), y) for c, y in zip(clean, out)]))


def fig_example(rng):
    n = 512
    x, p = random_multitone(n, BAND, rng)
    y, _ = add_awgn(x, 5.0, rng)
    f = np.fft.rfftfreq(n)
    win = np.hanning(n)
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.5), constrained_layout=True)
    ax[0].plot(y[:200], color="#BFBFBF", lw=1, label="noisy, SNR 5 dB")
    ax[0].plot(x[:200], color="#1A1A1A", lw=1.5, label="clean")
    ax[0].set(xlabel="n (samples)", ylabel="amplitude", title="One example, first 200 samples")
    ax[0].legend(loc="upper right", frameon=False)
    db = lambda a: 20 * np.log10(np.abs(np.fft.rfft(a * win)) + 1e-12)  # noqa: E731
    ax[1].plot(f, db(y), color="#BFBFBF", lw=1, label="noisy")
    ax[1].plot(f, db(x), color="#1A1A1A", lw=1.5, label="clean")
    for fk in p["freqs"]:
        ax[1].axvline(fk, color="#6AA3F7", lw=1, ls="--")
    ax[1].set(xlabel="f (cycles/sample)", ylabel="|X(f)| (dB)", xlim=(0, 0.5), ylim=(-40, None),
              title="Spectrum, Hann window; dashed lines are the drawn tone frequencies")
    ax[1].legend(loc="upper right", frameon=False)
    return fig, p


def fig_ensemble(f, s, w):
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    ax.axvspan(BAND.f_lo, BAND.f_hi, color="#DBEEF3", label="tone band")
    ax.plot(f, 10 * np.log10(s + 1e-12), color="#1A1A1A", lw=1.5, label="signal, mean over 400 draws")
    ax.plot(f, 10 * np.log10(w + 1e-12), color="#F59D56", lw=1.5, label="noise at SNR 0 dB")
    ax.set(xlabel="f (cycles/sample)", ylabel="power (dB)", xlim=(0, 0.5),
           title="Ensemble spectra: flat signal in band, flat noise everywhere")
    ax.legend(loc="upper right", frameon=False)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    acc = snr_accuracy(rng)
    fig, p = fig_example(rng)
    fig.savefig(OUT / "example.png", dpi=150, metadata={"Software": None})
    n_avg = 400
    f, s, w = ensemble_psd(n_examples=n_avg)
    fig2 = fig_ensemble(f, s, w)
    fig2.savefig(OUT / "ensemble_psd.png", dpi=150, metadata={"Software": None})
    amp = 0.8
    tone = multitone(4096, [64 / 4096], [amp], [1.1])
    b = BAND.f_hi - BAND.f_lo
    brickwall_db = 10 * np.log10(0.5 / b)
    g0, _ = wiener_gain(0.0, 0.0)
    g_mix, ratio_mix = wiener_gain(-5.0, 15.0)
    metrics = {
        "seed": SEED,
        "band": {"f_lo": BAND.f_lo, "f_hi": BAND.f_hi, "n_tones": BAND.n_tones, "amp_lo": BAND.amp_lo, "amp_hi": BAND.amp_hi},
        "snr_accuracy_65536_samples": acc,
        "max_abs_snr_error_db": max(abs(r["error_db"]) for r in acc),
        "tone_power_check": {"amp": amp, "expected": round(amp**2 / 2, 10), "measured": round(power(tone), 10)},
        "noise_psd_bin_rel_std": {"measured": round(float(np.std(w[1:-1]) / np.mean(w[1:-1])), 4),
                                  "expected_white": round(1 / np.sqrt(n_avg), 4), "n_averages": n_avg},
        "prediction_brickwall_snr_gain_db": round(float(brickwall_db), 2),
        "prediction_wiener_at_0db": {"g": round(g0, 4), "snr_gain_db": round(float(brickwall_db + 10 * np.log10(1 / g0)), 2)},
        "prediction_wiener_mixed_snr_m5_to_15db": {"mean_noise_to_signal_ratio": round(ratio_mix, 4), "g": round(g_mix, 4)},
        "ideal_mask_check_at_0db": {"brickwall_out_snr_db": round(ideal_mask_snr(1.0), 2),
                                    "wiener_out_snr_db": round(ideal_mask_snr(g0), 2)},
        "example_tones": {k: [round(float(v), 4) for v in p[k]] for k in ("freqs", "amps", "phases")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "torch": torch.__version__, "matplotlib": matplotlib.__version__},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
