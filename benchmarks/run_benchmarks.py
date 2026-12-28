"""Bang so lieu exact cho albpo-lab. Chay: python3 benchmarks/run_benchmarks.py"""
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from albpo_lab import (action_variance, approx_critic_census, baseline_census,
                       census_gain, decompose, mixture_variance, optimal_mu,
                       optimal_mu_vec, second_moment, support_census,
                       trace_second_moment)


def show(x):
    return f"{x} (~{float(x):.4f})" if isinstance(x, F) else str(x)


print("== 1. Phan ra phuong sai: 2 trang thai x 3 hanh dong ==")
d = [F(1, 3), F(2, 3)]
pis = [[F(1, 2), F(1, 3), F(1, 6)]] * 2
gs = [[F(2), F(-1), F(1, 2)], [F(-1), F(3), F(0)]]
for label, mus in [("on-policy", pis),
                   ("AL-BPO toi uu", [optimal_mu(p, g) for p, g in zip(pis, gs)])]:
    total, state, action = decompose(d, pis, gs, mus)
    print(f"{label}: tong={show(total)} state={show(state)} action={show(action)}")

print("\n== 2. Census gain: pi deu 1/3, g trong {-2,-1,-1/2,0,1/2,1,2}^3 ==")
s = census_gain([F(-2), F(-1), F(-1, 2), F(0), F(1, 2), F(1), F(2)])
print(s)
print("gain trung binh (ca co gain huu han):", show(s["sum_gain"] / s["n_gain"]))

print("\n== 3. Dau cua g: cung dau vs tron dau (g trong {-2,-1,1,2}^3) ==")
pi3 = [F(1, 3)] * 3
for label, pred in [("cung dau", lambda g: all(x > 0 for x in g) or all(x < 0 for x in g)),
                    ("tron dau", lambda g: not (all(x > 0 for x in g) or all(x < 0 for x in g)))]:
    gains = []
    n_zero_var = n_total = 0
    for g in product([F(-2), F(-1), F(1), F(2)], repeat=3):
        if not pred(g):
            continue
        n_total += 1
        v_on = action_variance(pi3, g, pi3)
        v_opt = action_variance(pi3, g, optimal_mu(pi3, g))
        if v_opt == 0:
            n_zero_var += 1
        else:
            gains.append(v_on / v_opt)
    line = f"{label}: n={n_total}, var toi uu = 0 o {n_zero_var} ca"
    if gains:
        line += f", gain TB={show(sum(gains) / len(gains))}, max={show(max(gains))}"
    print(line)

print("\n== 4. Baseline: baseline toi uu on-policy vs AL-BPO co trung nhau? ==")
total, diff = baseline_census([F(-1), F(0), F(1), F(2)],
                              [F(-1), F(-1, 2), F(0), F(1, 2), F(1), F(3, 2)])
print(f"{diff}/{total} ca baseline tot nhat hai phia khac nhau")
g = [F(2), F(-1), F(1, 2)]
for b in [F(-1), F(-1, 2), F(0), F(1, 2), F(1)]:
    gg = [x - b for x in g]
    print(f"b={b}: var on={show(action_variance(pi3, gg, pi3))} "
          f"var opt={show(action_variance(pi3, gg, optimal_mu(pi3, gg)))}")

print("\n== 5. Critic xap xi: mu toi uu theo g+eps, phuong sai that ==")
g = [F(2), F(-1), F(1, 2)]
print("var on-policy:", show(action_variance(pi3, g, pi3)),
      "var toi uu exact:", show(action_variance(pi3, g, optimal_mu(pi3, g))))
for errs in [[F(-1, 4), F(0), F(1, 4)], [F(-1, 2), F(0), F(1, 2)],
             [F(-1), F(-1, 2), F(0), F(1, 2), F(1)]]:
    worse, equal, better, biased, worst = approx_critic_census(g, pi3, errs)
    print(f"eps trong {errs}: te hon {worse}, bias {biased}, bang {equal}, tot hon {better}, "
          f"ti le te nhat {show(worst)}")

print("\n== 6. Tron mu = (1-lam)pi + lam mu* (tham so hoa / mot buoc cap nhat) ==")
for lam in [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]:
    print(f"lam={lam}: var={show(mixture_variance(pi3, g, lam))}")

print("\n== 7. Support mismatch: mu deu tren tap con cua 3 hanh dong ==")
biased, total_sub, best = support_census(pi3, g)
print(f"{biased}/{total_sub} tap con gay bias; var khong-bias nho nhat (mu deu)={show(best)}")

print("\n== 8. Gradient vector 2D: mu* ti le pi*||g|| ==")
gvecs = [(F(3), F(4)), (F(1), F(0)), (F(0), F(2))]
mu_star = optimal_mu_vec(pi3, gvecs)
print("mu* =", mu_star)
print("trace 2nd moment on-policy:", show(trace_second_moment(pi3, gvecs, pi3)),
      "toi uu:", show(trace_second_moment(pi3, gvecs, mu_star)))

print("\n== 9. State term chiem bao nhieu? do khac biet giua trang thai ==")
for shift in [F(0), F(1), F(2), F(4), F(8)]:
    gs2 = [[F(2), F(-1), F(1, 2)], [F(2) + shift, F(-1) + shift, F(1, 2) + shift]]
    mus = [optimal_mu(pi3, x) for x in gs2]
    total, state, action = decompose([F(1, 2), F(1, 2)], [pi3, pi3], gs2, mus)
    print(f"shift={shift}: state/tong={show(state / total)} "
          f"(state={show(state)}, action={show(action)})")

print("\n== 10. So mau can thiet: ti le phuong sai = ti le so mau (SGD) ==")
s2 = census_gain([F(-2), F(-1), F(0), F(1), F(2)])
print("luoi {-2..2}^3:", s2)
print("gain TB:", show(s2["sum_gain"] / s2["n_gain"]))

print("\n== 11. pi lech: pi=(3/5,3/10,1/10), g=(0,1,4) hanh dong hiem quan trong ==")
pi_skew = [F(3, 5), F(3, 10), F(1, 10)]
g_skew = [F(0), F(1), F(4)]
print("mu* =", optimal_mu(pi_skew, g_skew))
print("var on:", show(action_variance(pi_skew, g_skew, pi_skew)),
      "var opt:", show(action_variance(pi_skew, g_skew, optimal_mu(pi_skew, g_skew))))
