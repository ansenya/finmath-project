# The unit tests in this file were written with a generative AI assistant (Claude, Anthropic).
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abm import options as o  # noqa: E402
from abm.metrics import garch11  # noqa: E402
from abm.model import dealer_signs, draw, heston_path, simulate  # noqa: E402
from abm.params import Params  # noqa: E402

SMALL = Params(T=120, burn_in=20)


def test_put_call_parity():
    S, K, tau, sig = 100.0, np.array([90.0, 100.0, 110.0]), 0.25, 0.2
    assert np.allclose(o.bs_call(S, K, tau, sig) - o.bs_put(S, K, tau, sig), S - K)


def test_delta_and_gamma_match_finite_differences():
    S, K, tau, sig, h = 100.0, 103.0, 0.1, 0.25, 1e-3
    num_delta = (o.straddle_price(S + h, K, tau, sig) - o.straddle_price(S - h, K, tau, sig)) / (2 * h)
    num_gamma = (o.straddle_price(S + h, K, tau, sig) - 2 * o.straddle_price(S, K, tau, sig)
                 + o.straddle_price(S - h, K, tau, sig)) / h**2
    assert num_delta == pytest.approx(o.straddle_delta(S, K, tau, sig), abs=1e-6)
    assert num_gamma == pytest.approx(o.straddle_gamma(S, K, tau, sig), rel=1e-4)


def test_leland_raises_writer_volatility_and_flattens_gamma():
    sig = 0.2
    s_short = o.leland_volatility(sig, 0.005, 1 / 252, -1)
    assert s_short > sig
    assert o.bs_gamma(100, 100, 0.05, s_short) < o.bs_gamma(100, 100, 0.05, sig)
    assert o.leland_volatility(sig, 0.0, 1 / 252, -1) == pytest.approx(sig)


def test_same_seed_same_run_and_common_random_numbers():
    a = simulate(SMALL.with_(book="short"), [1, 2])
    b = simulate(SMALL.with_(book="short"), [1, 2])
    c = simulate(SMALL.with_(book="long"), [1, 2])
    assert np.array_equal(a["log_price"], b["log_price"])
    assert np.array_equal(a["log_fundamental"], c["log_fundamental"])  # same Heston path in every book
    assert not np.array_equal(a["log_price"], c["log_price"])


def test_replication_does_not_depend_on_batch():
    one = simulate(SMALL, [7])["log_price"][0]
    batch = simulate(SMALL, [3, 7, 9])["log_price"][1]
    assert np.allclose(one, batch)


def test_neutral_book_has_zero_net_position():
    assert dealer_signs(Params(book="neutral")).sum() == 0
    assert (dealer_signs(Params(book="short")) == -1).all()


def test_feedback_sign_follows_book():
    s = simulate(SMALL.with_(book="short"), [1])["feedback"][0, 20:]
    l = simulate(SMALL.with_(book="long"), [1])["feedback"][0, 20:]
    assert (s > 0).all() and (l < 0).all()


def test_dealers_stay_delta_neutral():
    out = simulate(SMALL.with_(book="short", T=60, burn_in=0), [5])
    # pre-trade exposure equals the change in book delta since last step: small relative to the book
    book_delta_scale = SMALL.open_interest * SMALL.n_agents * 3 * 2
    assert np.abs(out["net_delta"][0, 1:]).max() < 0.2 * book_delta_scale


def test_heston_variance_stays_non_negative():
    d = draw(SMALL.with_(xi=2.0), [1, 2, 3])
    _, v = heston_path(SMALL.with_(xi=2.0), d)
    assert (v >= 0).all()


def test_garch_recovers_parameters():
    g = np.random.default_rng(0)
    omega, alpha, beta, n = 0.05, 0.08, 0.9, 4000
    e, s2 = np.empty(n), omega / (1 - alpha - beta)
    for t in range(n):
        e[t] = np.sqrt(s2) * g.standard_normal()
        s2 = omega + alpha * e[t] ** 2 + beta * s2
    fit = garch11(e)
    assert fit["persistence"] == pytest.approx(alpha + beta, abs=0.03)
