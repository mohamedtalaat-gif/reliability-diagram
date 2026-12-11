"""
Reference values for the tests of reliability-diagram, worked out by other people's code: numpy, scipy, scikit-learn and
statsmodels. The Node tests compare the page's own arithmetic with them, so the page is never checked against itself.

    python3 scripts/make-reference-values.py        writes test/reference-values.json

Everything here is synthetic and seeded. The versions used are written into the file. Nothing in it comes from a laboratory.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
import statsmodels
from scipy import integrate, special, stats
from sklearn.isotonic import IsotonicRegression
from statsmodels.stats.proportion import proportion_confint

SEED = 20261211
rng = np.random.default_rng(SEED)
out = {"versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                    "scikit-learn": sklearn.__version__, "statsmodels": statsmodels.__version__}, "seed": SEED}

# ---- the normal distribution ---------------------------------------------------------------------------------------
grid = sorted(set([float(v) for v in np.linspace(-8, 8, 65)] + [0.0, 1e-9, -1e-9, 0.5, 1.0, 1.5, 1.4999, 1.5001, 2.0, 3.0, 5.0, 10.0, 20.0, 26.0]))
out["erfc"] = [[x, float(special.erfc(x))] for x in grid]
out["norm_cdf"] = [[x, float(stats.norm.cdf(x))] for x in grid if abs(x) <= 8.5]
ts = [0.5, 0.45, 0.4, 0.3, 0.25, 0.2, 0.1, 0.05, 0.025, 0.01, 0.005, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12, 1e-15, 1e-20, 1e-50, 1e-100, 1e-200, 1e-300]
out["norm_isf"] = [[t, float(stats.norm.isf(t))] for t in ts]
ps = [1e-10, 1e-6, 1e-3, 0.0125, 0.05, 0.1, 0.25, 0.3, 0.5, 0.7, 0.9, 0.975, 0.995, 0.999999, 1 - 1e-10]
out["norm_ppf"] = [[p, float(stats.norm.ppf(p))] for p in ps]
levels = [0.05, 0.1, 0.25, 0.5, 0.68, 0.8, 0.9, 0.95, 0.99, 0.999]
out["z_for_level"] = [[L, float(stats.norm.ppf(0.5 + L / 2))] for L in levels]

# ---- Wilson interval -----------------------------------------------------------------------------------------------
cases = [(0, 1), (1, 1), (0, 10), (10, 10), (1, 10), (9, 10), (5, 10), (3, 7), (0, 100), (100, 100), (37, 100), (50, 100), (999, 1000), (1, 1000), (412, 1000), (20000, 20000), (19500, 20000), (7, 200000)]
out["wilson"] = []
for k, n in cases:
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    # the formula written out, with the 1.96 that rounded tables use
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    out["wilson"].append({"k": k, "n": n, "lo": float(lo), "hi": float(hi), "lo196": centre - half, "hi196": centre + half})
out["wilson_levels"] = []
for k, n, alpha in [(30, 100, 0.10), (30, 100, 0.01), (7, 12, 0.5), (0, 50, 0.1), (50, 50, 0.1)]:
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    out["wilson_levels"].append({"k": k, "n": n, "confidence": 1 - alpha, "lo": float(lo), "hi": float(hi)})


# ---- isotonic regression and the decomposition of the Brier score -----------------------------------------------------
def probability_case(name, n, ties, shape, extremes=False):
    if ties:
        x = np.round(rng.beta(2, 2, n), 2)
    else:
        x = rng.uniform(size=n)
    if extremes:
        x[: n // 5] = 0.0
        x[n // 5: 2 * n // 5] = 1.0
    p = np.clip(shape(x), 0, 1)
    y = (rng.uniform(size=n) < p).astype(int)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
    fit = iso.fit_transform(x, y)
    s = float(np.mean((x - y) ** 2))
    src = float(np.mean((fit - y) ** 2))
    ybar = float(y.mean())
    sc = ybar * (1 - ybar)
    ux = np.unique(x)
    ufit = iso.predict(ux)
    return {"name": name, "forecast": [float(v) for v in x], "outcome": [int(v) for v in y],
            "unique": [float(v) for v in ux], "fit": [float(v) for v in ufit],
            "brier": s, "brier_recalibrated": src, "brier_climatology": sc,
            "mcb": s - src, "dsc": sc - src, "unc": sc}


out["probability"] = [
    probability_case("overconfident with ties", 300, True, lambda x: 0.5 + 0.55 * (x - 0.5)),
    probability_case("continuous, mildly off", 1000, False, lambda x: x ** 1.4),
    probability_case("with forecasts of exactly 0 and 1", 60, True, lambda x: 0.1 + 0.8 * x, extremes=True),
    probability_case("calibrated", 800, False, lambda x: x),
]

# ---- Spearman ------------------------------------------------------------------------------------------------------
out["spearman"] = []
for n, ties in [(60, False), (200, True), (500, True)]:
    a = rng.normal(size=n)
    b = 0.6 * a + rng.normal(size=n)
    if ties:
        a = np.round(a, 1)
        b = np.round(b, 1)
    out["spearman"].append({"x": [float(v) for v in a], "y": [float(v) for v in b], "rho": float(stats.spearmanr(a, b)[0])})

# ---- CRPS of a normal forecast, by numerical integration of the definition ----------------------------------------------
def crps_numeric(mu, s, y):
    f = lambda t: (stats.norm.cdf((t - mu) / s) - (1.0 if t >= y else 0.0)) ** 2
    lo, hi = min(mu, y) - 14 * s, max(mu, y) + 14 * s
    a = integrate.quad(f, lo, y, limit=800, epsabs=1e-14, epsrel=1e-13)[0]
    b = integrate.quad(f, y, hi, limit=800, epsabs=1e-14, epsrel=1e-13)[0]
    return a + b


out["crps"] = [[mu, s, y, crps_numeric(mu, s, y)] for mu, s, y in
               [(0, 1, 0), (0, 1, 1), (0, 1, -2.5), (1.3, 0.4, 2.0), (-2, 3, 5.5), (0.2, 0.05, 0.9), (10, 2, 10.5), (0, 1, 4)]]

# ---- the conformal quantile, numpy's "higher" rule ---------------------------------------------------------------------
out["conformal"] = []
for n in [3, 5, 9, 10, 11, 19, 20, 21, 39, 40, 99, 100, 101, 199, 200, 201, 500]:
    sc = np.round(np.abs(rng.normal(size=n)), 3) if n % 2 else np.abs(rng.normal(size=n))
    row = {"scores": [float(v) for v in sc], "levels": {}}
    for L in [0.5, 0.8, 0.9, 0.95, 0.99]:
        q_level = min(1.0, math.ceil((n + 1) * L) / n)
        row["levels"][str(L)] = float(np.quantile(sc, q_level, method="higher"))
    out["conformal"].append(row)

# ---- a table of four groups, the way a committee's predictions come in --------------------------------------------------
sizes = [45, 38, 30, 40]
inflate = [2.2, 1.6, 1.3, 1.0]  # the stated spread is too small by this factor, more in the first groups
mu, sd, y, grp = [], [], [], []
for g, (m, f) in enumerate(zip(sizes, inflate)):
    mm = rng.normal(0, 1.0, m)
    ss = rng.uniform(0.15, 0.6, m)
    yy = mm + f * ss * rng.standard_t(8, m) * math.sqrt(6 / 8)
    mu += [float(v) for v in mm]
    sd += [float(v) for v in ss]
    y += [float(v) for v in yy]
    grp += [f"round {g + 1}"] * m
mu_a, sd_a, y_a = np.array(mu), np.array(sd), np.array(y)


def wilson196(k, n):
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def coverage(yv, mv, sv, level):
    z = stats.norm.ppf(0.5 + level / 2)
    inside = np.abs(yv - mv) <= z * sv
    k, n = int(inside.sum()), len(yv)
    lo, hi = wilson196(k, n)
    return {"k": k, "n": n, "observed": k / n, "lo": lo, "hi": hi}


def conformal_q(scores, level):
    n = len(scores)
    q_level = min(1.0, math.ceil((n + 1) * level) / n)
    return float(np.quantile(scores, q_level, method="higher"))


table = {"mean": mu, "sd": sd, "observed": y, "group": grp, "pooled": {}, "groups": {}, "loro": {}}
for L in (0.9, 0.95):
    table["pooled"][str(L)] = coverage(y_a, mu_a, sd_a, L)
grp_a = np.array(grp)
for g in sorted(set(grp)):
    idx = grp_a == g
    table["groups"][g] = {str(L): coverage(y_a[idx], mu_a[idx], sd_a[idx], L) for L in (0.9, 0.95)}
for L in (0.9, 0.95):
    per, inside_all = {}, []
    for g in sorted(set(grp)):
        cal = grp_a != g
        test = grp_a == g
        cs = np.abs(y_a[cal] - mu_a[cal]) / sd_a[cal]
        q = conformal_q(cs, L)
        ts_ = np.abs(y_a[test] - mu_a[test]) / sd_a[test]
        inside = ts_ <= q
        k, n = int(inside.sum()), int(test.sum())
        lo, hi = wilson196(k, n)
        per[g] = {"n": n, "n_calibration": int(cal.sum()), "q_hat": q, "k": k, "observed": k / n, "lo": lo, "hi": hi}
        inside_all += inside.tolist()
    kp, npool = sum(inside_all), len(inside_all)
    lo, hi = wilson196(kp, npool)
    table["loro"][str(L)] = {"per_group": per, "pooled": {"k": kp, "n": npool, "observed": kp / npool, "lo": lo, "hi": hi}}
curve_levels = [round(0.05 * k, 2) for k in range(1, 20)]
table["curve"] = {"levels": curve_levels, "k": [int((np.abs(y_a - mu_a) <= stats.norm.ppf(0.5 + L / 2) * sd_a).sum()) for L in curve_levels]}
z = (y_a - mu_a) / sd_a
u = stats.norm.cdf(z)
table["pit_counts_10"] = [int(v) for v in np.bincount(np.minimum((u * 10).astype(int), 9), minlength=10)]
table["mean_z"] = float(z.mean())
table["rms_z"] = float(math.sqrt((z ** 2).mean()))
table["spread_error_spearman"] = float(stats.spearmanr(sd_a, np.abs(y_a - mu_a))[0])
table["mean_crps"] = float(np.mean([crps_numeric(m, s, v) for m, s, v in zip(mu, sd, y)]))
table["mean_sd"] = float(sd_a.mean())
out["table"] = table

path = Path(__file__).resolve().parents[1] / "test" / "reference-values.json"
path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
print(f"wrote {path} ({path.stat().st_size} bytes)")
