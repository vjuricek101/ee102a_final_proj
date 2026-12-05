import numpy as np
import pytest
import torch

from src.model import LinearDenoiser, apply_weights, interior, least_squares_weights


def make_model(k, seed=0):
    torch.manual_seed(seed)
    return LinearDenoiser(k).double()


def test_even_kernel_rejected():
    with pytest.raises(ValueError):
        LinearDenoiser(30)


def test_delta_in_gives_impulse_response_out():
    m = make_model(7)
    x = torch.zeros(1, 41, dtype=torch.float64)
    x[0, 20] = 1.0
    y = m(x).detach().numpy()[0]
    # A delta at n=20 returns h centered on 20: y[20 + j] = h[3 + j].
    assert np.allclose(y[17:24], m.impulse_response())
    assert np.allclose(np.delete(y, range(17, 24)), 0.0)


def test_model_matches_numpy_convolution():
    m = make_model(31)
    x = np.random.default_rng(0).normal(size=(3, 500))
    y = m(torch.from_numpy(x)).detach().numpy()
    ref = np.stack([np.convolve(r, m.impulse_response(), mode="same") for r in x])
    assert np.allclose(y, ref)
    assert np.allclose(y, apply_weights(x, m.weights()))


def test_asymmetric_kernel_proves_flip():
    m = make_model(5)
    with torch.no_grad():
        m.conv.weight[:] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).view(1, 1, 5)
    assert np.array_equal(m.impulse_response(), [5.0, 4.0, 3.0, 2.0, 1.0])
    x = torch.zeros(1, 11, dtype=torch.float64)
    x[0, 5] = 1.0
    assert np.allclose(m(x).detach().numpy()[0, 3:8], [5, 4, 3, 2, 1])


def test_least_squares_recovers_known_filter():
    rng = np.random.default_rng(1)
    w_true = rng.normal(size=9)
    x = rng.normal(size=(20, 400))
    y = apply_weights(x, w_true)
    assert np.allclose(least_squares_weights(x, y, k=9), w_true, atol=1e-10)


def test_least_squares_ignores_padded_edges():
    rng = np.random.default_rng(2)
    w_true = rng.normal(size=5)
    x = rng.normal(size=(10, 200))
    y = apply_weights(x, w_true)
    y[:, :2] += 100.0
    y[:, -2:] -= 100.0
    assert np.allclose(least_squares_weights(x, y, k=5), w_true, atol=1e-10)


def test_interior_drops_half_kernel_each_end():
    a = np.arange(20)
    assert np.array_equal(interior(a, 7), np.arange(3, 17))
