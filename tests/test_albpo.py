import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from albpo_lab import (action_variance, approx_critic_census, baseline_census,
                       census_gain, decompose, mean_estimator, mixture_variance,
                       optimal_mu, optimal_mu_vec, second_moment,
                       support_census, trace_second_moment)

PI3 = [F(1, 3)] * 3
G = [F(2), F(-1), F(1, 2)]


class TestAlbpo(unittest.TestCase):
    def test_decomposition_state_term_irreducible(self):
        d = [F(1, 3), F(2, 3)]
        pis = [[F(1, 2), F(1, 3), F(1, 6)]] * 2
        gs = [[F(2), F(-1), F(1, 2)], [F(-1), F(3), F(0)]]
        total_on, state_on, action_on = decompose(d, pis, gs, pis)
        mus = [optimal_mu(p, g) for p, g in zip(pis, gs)]
        total_al, state_al, action_al = decompose(d, pis, gs, mus)
        self.assertEqual((total_on, state_on, action_on),
                         (F(401, 144), F(1, 72), F(133, 48)))
        self.assertEqual(state_al, state_on)  # state term khong doi
        self.assertEqual((total_al, action_al), (F(395, 216), F(49, 27)))

    def test_optimal_mu_formula_and_min_second_moment(self):
        mu = optimal_mu(PI3, G)
        self.assertEqual(mu, [F(4, 7), F(2, 7), F(1, 7)])
        # min E[g_hat^2] = (sum pi|g|)^2
        self.assertEqual(second_moment(PI3, G, mu), (F(7, 6)) ** 2)
        self.assertEqual(action_variance(PI3, G, mu), F(10, 9))
        self.assertEqual(action_variance(PI3, G, PI3), F(3, 2))

    def test_same_sign_zero_variance(self):
        # g cung dau => sum pi|g| = |sum pi g| => phuong sai toi uu = 0
        for g in product([F(-2), F(-1), F(1), F(2)], repeat=3):
            if all(x > 0 for x in g) or all(x < 0 for x in g):
                self.assertEqual(
                    action_variance(PI3, g, optimal_mu(PI3, g)), F(0))
            else:
                self.assertGreater(
                    action_variance(PI3, g, optimal_mu(PI3, g)), F(0))

    def test_census_gain(self):
        s = census_gain([F(-2), F(-1), F(-1, 2), F(0), F(1, 2), F(1), F(2)])
        self.assertEqual(s["total"], 343)
        self.assertEqual(s["zero_gain"], 25)
        self.assertEqual(s["zero_var_opt"], 120)
        self.assertEqual(s["gain_gt_2"], 12)
        self.assertEqual(s["max_gain"], F(21, 8))
        self.assertEqual(s["sum_gain"] / s["n_gain"], F(227, 160))

    def test_baseline_zeroes_action_variance(self):
        # b <= min(g): g-b cung dau khong am => var toi uu = 0,
        # trong khi var on-policy bat bien theo b (pi deu)
        for b in [F(-1), F(-2)]:
            gg = [x - b for x in G]
            self.assertEqual(action_variance(PI3, gg, optimal_mu(PI3, gg)), F(0))
        for b in [F(-1), F(0), F(1, 2), F(1)]:
            gg = [x - b for x in G]
            self.assertEqual(action_variance(PI3, gg, PI3), F(3, 2))
        total, diff = baseline_census(
            [F(-1), F(0), F(1), F(2)],
            [F(-1), F(-1, 2), F(0), F(1, 2), F(1), F(3, 2)])
        self.assertEqual((total, diff), (64, 0))

    def test_approx_critic(self):
        worse, equal, better, biased, worst = approx_critic_census(
            G, PI3, [F(-1, 4), F(0), F(1, 4)])
        self.assertEqual((worse, equal, better, biased), (0, 0, 27, 0))
        worse, equal, better, biased, worst = approx_critic_census(
            G, PI3, [F(-1), F(-1, 2), F(0), F(1, 2), F(1)])
        self.assertEqual((worse, equal, better, biased), (14, 2, 64, 45))
        self.assertEqual(worst, F(25, 18))

    def test_mixture_monotone(self):
        vals = [mixture_variance(PI3, G, lam)
                for lam in [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]]
        self.assertEqual(vals[0], F(3, 2))
        self.assertEqual(vals[-1], F(10, 9))
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))

    def test_support_mismatch_bias(self):
        biased, total, best = support_census(PI3, G)
        self.assertEqual((biased, total, best), (6, 7, F(3, 2)))
        mu = [F(1, 2), F(1, 2), F(0)]
        self.assertIsNone(action_variance(PI3, G, mu))
        self.assertNotEqual(mean_estimator(PI3, G, mu), sum(p * g for p, g in zip(PI3, G)))

    def test_vector_gradient(self):
        gvecs = [(F(3), F(4)), (F(1), F(0)), (F(0), F(2))]
        mu = optimal_mu_vec(PI3, gvecs)
        self.assertEqual(mu, [F(5, 8), F(1, 8), F(1, 4)])
        self.assertEqual(trace_second_moment(PI3, gvecs, PI3), F(10))
        self.assertEqual(trace_second_moment(PI3, gvecs, mu), F(64, 9))

    def test_state_term_dominance(self):
        for shift, frac in [(F(1), F(9, 29)), (F(2), F(9, 14)),
                            (F(4), F(36, 41)), (F(8), F(144, 149))]:
            gs = [G, [x + shift for x in G]]
            mus = [optimal_mu(PI3, x) for x in gs]
            total, state, action = decompose([F(1, 2)] * 2, [PI3, PI3], gs, mus)
            self.assertEqual(state / total, frac)
            self.assertEqual(action, F(5, 9))  # action term bat bien theo shift

    def test_skewed_pi_rare_important_action(self):
        pi = [F(3, 5), F(3, 10), F(1, 10)]
        g = [F(0), F(1), F(4)]
        self.assertEqual(optimal_mu(pi, g), [F(0), F(3, 7), F(4, 7)])
        self.assertEqual(action_variance(pi, g, pi), F(141, 100))
        self.assertEqual(action_variance(pi, g, optimal_mu(pi, g)), F(0))

    def test_zero_gain_when_abs_g_constant(self):
        # |g| hang so tren support pi => mu* = pi, gain = 1
        g = [F(2), F(-2), F(2)]
        self.assertEqual(optimal_mu(PI3, g), PI3)
        self.assertEqual(action_variance(PI3, g, PI3),
                         action_variance(PI3, g, optimal_mu(PI3, g)))


if __name__ == "__main__":
    unittest.main()
