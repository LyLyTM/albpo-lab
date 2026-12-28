"""albpo-lab: census exact ve phan ra phuong sai policy gradient mot buoc
va phan phoi lay mau hanh dong toi uu (AL-BPO do choi).

Mo hinh: trang thai s ~ d(s) (on-policy, giu nguyen), hanh dong
a ~ mu(.|s) (behavior policy, duoc toi uu), uoc luong importance-sampled
    g_hat = pi(a|s)/mu(a|s) * g(s,a)
trong do g(s,a) la score-weighted critic (vo huong; ban vector o muc
trace). Moi dai luong tinh exact bang Fraction.
"""
from fractions import Fraction
from itertools import product

F = Fraction


def second_moment(pi, g, mu):
    """E_mu[(pi/mu * g)^2] tai mot trang thai co dinh."""
    total = F(0)
    for p, gv, m in zip(pi, g, mu):
        if m == 0:
            if p * gv != 0:
                return None  # support mismatch: uoc luong lech (bias)
            continue
        total += p * p * gv * gv / m
    return total


def mean_estimator(pi, g, mu):
    """E_mu[pi/mu * g]; bang sum(pi*g) neu mu phu het support can thiet."""
    return sum(p * gv for p, gv, m in zip(pi, g, mu) if m > 0)


def optimal_mu(pi, g):
    """mu*(a) ti le pi(a)*|g(a)|; None neu g dong nhat 0 (moi mu nhu nhau)."""
    w = [p * abs(gv) for p, gv in zip(pi, g)]
    z = sum(w)
    if z == 0:
        return None
    return [x / z for x in w]


def action_variance(pi, g, mu):
    """Phuong sai co dieu kien theo trang thai: E[g_hat^2] - (E g_hat)^2."""
    sm = second_moment(pi, g, mu)
    if sm is None:
        return None
    m = mean_estimator(pi, g, mu)
    return sm - m * m


def decompose(d, pis, gs, mus):
    """Phan ra tong phuong sai = state term (khong kiem soat duoc)
    + action term (kiem soat duoc qua mu). Tra (total, state, action)."""
    means = [mean_estimator(pi, g, mu) for pi, g, mu in zip(pis, gs, mus)]
    grad = sum(ds * m for ds, m in zip(d, means))
    state = sum(ds * (m - grad) ** 2 for ds, m in zip(d, means))
    action = sum(ds * action_variance(pi, g, mu)
                 for ds, pi, g, mu in zip(d, pis, gs, mus))
    return state + action, state, action


def census_gain(values, n_actions=3):
    """pi deu; g chay tren luoi `values`. Ti le phuong sai hanh dong
    on-policy / toi uu (chi khi phuong sai toi uu > 0)."""
    pi = [F(1, n_actions)] * n_actions
    stats = {"total": 0, "zero_gain": 0, "zero_var_opt": 0,
             "gain_gt_2": 0, "max_gain": F(0), "sum_gain": F(0), "n_gain": 0}
    for g in product(values, repeat=n_actions):
        stats["total"] += 1
        mu_star = optimal_mu(pi, g)
        var_on = action_variance(pi, g, pi)
        if mu_star is None:
            stats["zero_gain"] += 1
            continue
        var_opt = action_variance(pi, g, mu_star)
        if var_opt == 0:
            if var_on > 0:
                stats["zero_var_opt"] += 1
            else:
                stats["zero_gain"] += 1
            continue
        gain = var_on / var_opt
        stats["sum_gain"] += gain
        stats["n_gain"] += 1
        if gain == 1:
            stats["zero_gain"] += 1
        if gain > 2:
            stats["gain_gt_2"] += 1
        if gain > stats["max_gain"]:
            stats["max_gain"] = gain
    return stats


def baseline_census(values, baselines, n_actions=3):
    """g' = g - b: baseline doi ca phuong sai on-policy lan mu toi uu.
    Dem so ca baseline tot nhat (theo phuong sai toi uu) khac 0 va
    baseline toi uu cho on-policy khac baseline toi uu cho AL-BPO."""
    pi = [F(1, n_actions)] * n_actions
    diff_best = 0
    total = 0
    for g in product(values, repeat=n_actions):
        total += 1
        best_on = min(baselines,
                      key=lambda b: action_variance(pi, [x - b for x in g], pi))
        def var_opt(b):
            gg = [x - b for x in g]
            mu = optimal_mu(pi, gg)
            return F(0) if mu is None else action_variance(pi, gg, mu)
        best_al = min(baselines, key=var_opt)
        if best_on != best_al:
            diff_best += 1
    return total, diff_best


def approx_critic_census(g, pi, errors):
    """mu toi uu theo critic xap xi g+eps, danh gia phuong sai that.
    Dem ca te hon on-policy / bang / tot hon tren luoi eps."""
    var_on = action_variance(pi, g, pi)
    worse = equal = better = biased = 0
    worst_ratio = F(0)
    for eps in product(errors, repeat=len(g)):
        g_hat_critic = [gv + e for gv, e in zip(g, eps)]
        mu = optimal_mu(pi, g_hat_critic)
        if mu is None:
            mu = pi
        var = action_variance(pi, g, mu)
        if var is None:
            biased += 1
            continue
        if var > var_on:
            worse += 1
            if var / var_on > worst_ratio:
                worst_ratio = var / var_on
        elif var == var_on:
            equal += 1
        else:
            better += 1
    return worse, equal, better, biased, worst_ratio


def mixture_variance(pi, g, lam):
    """mu = (1-lam)*pi + lam*mu*: phuong sai theo he so tron lam."""
    mu_star = optimal_mu(pi, g)
    if mu_star is None:
        return action_variance(pi, g, pi)
    mu = [(1 - lam) * p + lam * m for p, m in zip(pi, mu_star)]
    return action_variance(pi, g, mu)


def trace_second_moment(pi, gvecs, mu):
    """Gradient vector: E||pi/mu * g_vec||^2 = sum pi^2||g||^2/mu."""
    total = F(0)
    for p, gv, m in zip(pi, gvecs, mu):
        norm2 = sum(x * x for x in gv)
        if m == 0:
            if p * norm2 != 0:
                return None
            continue
        total += p * p * norm2 / m
    return total


def optimal_mu_vec(pi, gvecs):
    """mu*(a) ti le pi(a)*||g(a)|| — chi exact khi ||g|| huu ti."""
    import math
    w = []
    for p, gv in zip(pi, gvecs):
        norm2 = sum(x * x for x in gv)
        r = math.isqrt(norm2.numerator), math.isqrt(norm2.denominator)
        if r[0] * r[0] != norm2.numerator or r[1] * r[1] != norm2.denominator:
            return None
        w.append(p * F(r[0], r[1]))
    z = sum(w)
    if z == 0:
        return None
    return [x / z for x in w]


def support_census(pi, g):
    """Moi tap con support cua mu (mu deu tren tap con): dem tap con
    gay bias (bo sot a voi pi*g != 0) va phuong sai nho nhat khong bias."""
    n = len(pi)
    biased = 0
    best = None
    for mask in range(1, 1 << n):
        supp = [i for i in range(n) if mask >> i & 1]
        mu = [F(1, len(supp)) if i in supp else F(0) for i in range(n)]
        var = action_variance(pi, g, mu)
        if var is None:
            biased += 1
        elif best is None or var < best:
            best = var
    return biased, (1 << n) - 1, best
