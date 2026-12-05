"""P1: train the linear conv denoiser, compare to the least-squares optimum, save to results/p1/."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.model import LinearDenoiser, apply_weights, interior, interior_mse, least_squares_weights  # noqa: E402
from src.signals import make_dataset, snr_db  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "p1"
K = 31
SNR_RANGE = (-5.0, 15.0)
N_TRAIN, N_VAL, LENGTH = 4000, 500, 1024
EPOCHS, BATCH, LR = 40, 64, 3e-3
SEED = 0


def mean_snr(clean, est):
    return float(np.mean([snr_db(c, e) for c, e in zip(interior(clean, K), interior(est, K))]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    clean_tr, noisy_tr, _ = make_dataset(N_TRAIN, LENGTH, SNR_RANGE, seed=SEED)
    clean_va, noisy_va, _ = make_dataset(N_VAL, LENGTH, SNR_RANGE, seed=SEED + 1)
    xt, yt = torch.from_numpy(noisy_tr), torch.from_numpy(clean_tr)
    xv, yv = torch.from_numpy(noisy_va), torch.from_numpy(clean_va)

    model = LinearDenoiser(K)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    gen = torch.Generator().manual_seed(SEED)
    hist = {"train": [], "val": []}
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(N_TRAIN, generator=gen)
        total = 0.0
        for i in range(0, N_TRAIN, BATCH):
            idx = perm[i:i + BATCH]
            loss = interior_mse(model(xt[idx]), yt[idx], K)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            hist["train"].append(total / N_TRAIN)
            hist["val"].append(interior_mse(model(xv), yv, K).item())

    w = model.weights()
    h = model.impulse_response()
    w_ls = least_squares_weights(noisy_tr, clean_tr, K)
    h_ls = w_ls[::-1].copy()
    out_learned = apply_weights(noisy_va, w)
    out_ls = apply_weights(noisy_va, w_ls)
    cv, nv = clean_va.astype(np.float64), noisy_va.astype(np.float64)
    mse = lambda a: float(np.mean((interior(a, K) - interior(cv, K)) ** 2))  # noqa: E731
    ct = clean_tr.astype(np.float64)
    mse_tr = lambda w_: float(np.mean((interior(apply_weights(noisy_tr, w_), K) - interior(ct, K)) ** 2))  # noqa: E731
    nfft = 4096
    f = np.fft.rfftfreq(nfft)
    mag = np.abs(np.fft.rfft(h, nfft))
    band = (f >= 0.01) & (f <= 0.15)
    np.save(OUT / "kernel.npy", h)
    np.save(OUT / "kernel_ls.npy", h_ls)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    ep = np.arange(1, EPOCHS + 1)
    ax[0].semilogy(ep, hist["train"], color="#1A1A1A", lw=1.5, label="train")
    ax[0].semilogy(ep, hist["val"], color="#F59D56", lw=1.5, ls="--", label="validation")
    ax[0].axhline(mse(out_ls), color="#6AA3F7", lw=1, label="least-squares optimum (val)")
    ax[0].set(xlabel="epoch", ylabel="MSE, interior samples", title="Loss")
    ax[0].legend(frameon=False)
    n = np.arange(K) - K // 2
    ax[1].stem(n, h, linefmt="#1A1A1A", markerfmt="o", basefmt="#BFBFBF", label="learned h[n]")
    ax[1].plot(n, h_ls, "x", color="#6AA3F7", ms=8, mew=2, label="least squares")
    ax[1].set(xlabel="n (taps, centered)", ylabel="h[n]", title="Impulse response, flipped Conv1d weight")
    ax[1].legend(frameon=False)
    fig.savefig(OUT / "loss_and_kernel.png", dpi=150, metadata={"Software": None})

    metrics = {
        "seed": SEED, "k": K, "snr_range_db": list(SNR_RANGE),
        "n_train": N_TRAIN, "n_val": N_VAL, "length": LENGTH,
        "epochs": EPOCHS, "batch": BATCH, "lr": LR, "optimizer": "Adam, cosine schedule",
        "final_train_mse": round(mse_tr(w), 6),
        "ls_train_mse": round(mse_tr(w_ls), 6),
        "train_mse_gap_pct": round(100 * (mse_tr(w) / mse_tr(w_ls) - 1), 5),
        "final_val_mse": round(mse(out_learned), 6),
        "ls_val_mse": round(mse(out_ls), 6),
        "val_mse_gap_pct_ls_fit_on_train": round(100 * (mse(out_learned) / mse(out_ls) - 1), 3),
        "kernel_rel_error_vs_ls": round(float(np.linalg.norm(h - h_ls) / np.linalg.norm(h_ls)), 5),
        "kernel_symmetry_error": round(float(np.linalg.norm(h - h[::-1]) / np.linalg.norm(h)), 5),
        "ls_kernel_symmetry_error": round(float(np.linalg.norm(h_ls - h_ls[::-1]) / np.linalg.norm(h_ls)), 5),
        "h_at_f0_below_band": round(float(h.sum()), 4),
        "in_band_mean_gain_0p01_to_0p15": round(float(mag[band].mean()), 4),
        "predicted_in_band_gain_wiener": 0.8401,
        "val_mean_snr_in_db": round(mean_snr(cv, nv), 2),
        "val_mean_snr_out_db": round(mean_snr(cv, out_learned), 2),
        "loss_history": {k: [round(v, 6) for v in vals] for k, vals in hist.items()},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "loss_history"}, indent=2))


if __name__ == "__main__":
    main()
