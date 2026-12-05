# What a learned 1D conv encoder learns

EE102A final project. A small 1D conv denoiser is trained, then analyzed as an LTI system.

## Question
- Each 1D conv layer is LTI with impulse response h[n].
  - Therefore the FFT of h[n] is its frequency response.
- Does a learned denoiser converge to a low-pass or band-pass filter, and how does it compare to a windowed-sinc FIR?
- The ML stays minimal. It is the system under study. The report focuses on convolution, frequency response, filtering, and the FFT.

## Status
| Step | What | Status |
| --- | --- | --- |
| P0 | Multi-tone signal generator, white Gaussian noise, SNR metric | done |
| P1 | Linear 31-tap conv denoiser, checked against the closed-form least-squares filter | done |
| P2 | Frequency response of the learned h[n] | open |
| P3 | Windowed-sinc baseline | open |
| P4 | Output SNR vs input SNR, learned vs classical | open |
| P5 | Sinusoids as eigenfunctions of the learned filter | open |
| X1, X2 | Strided conv and aliasing; multi-channel filter banks | parked |

## Results so far
- P0: noise hits each example's SNR label within 0.03 dB. Predicted Wiener in-band gain for training SNR -5 to 15 dB: 0.840.
- P1: trained taps match least squares within 0.065%. h[n] is symmetric (linear phase) and sinc-shaped. In-band gain 0.823. Mean validation SNR 4.85 dB to 9.26 dB.
- Every number comes from `results/p<n>/metrics.json`.

## Setup
Python 3.13.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -m pytest -q
```

## Run a step
Each step is one seeded script that writes `results/p<n>/`.

```bash
.venv/bin/python -m src.run_p0
```

```bash
.venv/bin/python -m src.run_p1
```

## Layout
| Path | What it holds |
| --- | --- |
| `src/signals.py` | Multi-tone signals, AWGN, `snr_db`, `make_dataset` |
| `src/model.py` | `LinearDenoiser`, least-squares weights, edge handling |
| `src/run_p<n>.py` | One experiment per step |
| `tests/` | pytest checks of the DSP facts |
| `results/p<n>/` | Figures (PNG) and `metrics.json` |

## Conventions
- Frequency in cycles/sample. Nyquist is 0.5.
- SNR is signal power over MSE, in dB with 10 log10.
- PyTorch `Conv1d` is cross-correlation, so h[n] is the flipped weight.
- The (K-1)/2 samples at each end see zero padding and are left out of every loss and SNR.
