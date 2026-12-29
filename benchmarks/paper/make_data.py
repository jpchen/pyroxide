"""Generate the datasets shared by the pyroxide, NumPyro and Stan harnesses.

    python benchmarks/paper/make_data.py

Writes CSV files under benchmarks/paper/data/ (not committed; deterministic).
"""
import os

import numpy as np

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(here, exist_ok=True)

# --- SBC for eight schools: columns mu, tau, y_1..y_8 (prior predictive draws)
rng = np.random.default_rng(1)
N = 10000
sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
mu = rng.normal(0, 5, N)
tau = np.abs(5 * rng.standard_cauchy(N))
theta = mu[:, None] + tau[:, None] * rng.normal(size=(N, 8))
y = theta + sigma * rng.normal(size=(N, 8))
np.savetxt(os.path.join(here, "sbc.csv"), np.column_stack([mu, tau, y]), delimiter=",", fmt="%.10g")

# --- logistic regression sweep: 100k x 10, first N rows are used
rng = np.random.default_rng(2)
N, D = 100_000, 10
X = rng.standard_normal((N, D))
coef = np.linspace(-1.0, 1.0, D)
p = 1 / (1 + np.exp(-(X @ coef)))
yb = (rng.random(N) < p).astype(float)
np.savetxt(os.path.join(here, "sweep_X.csv"), X, delimiter=",", fmt="%.8f")
np.savetxt(os.path.join(here, "sweep_y.csv"), yb, delimiter=",", fmt="%.0f")

# --- AR(2) series for leave-future-out cross-validation
rng = np.random.default_rng(3)
T = 200
ar = np.zeros(T)
for t in range(2, T):
    ar[t] = 0.3 + 0.6 * ar[t - 1] - 0.3 * ar[t - 2] + 0.5 * rng.normal()
np.savetxt(os.path.join(here, "ar2.csv"), ar, delimiter=",", fmt="%.10f")

# --- Hudson's Bay lynx-hare pelts (thousands), 1900-1920, as in Stan's
# predator-prey case study (Carpenter 2018) -- columns: year, hare, lynx
lynxhare = """1900,30.0,4.0
1901,47.2,6.1
1902,70.2,9.8
1903,77.4,35.2
1904,36.3,59.4
1905,20.6,41.7
1906,18.1,19.0
1907,21.4,13.0
1908,22.0,8.3
1909,25.4,9.1
1910,27.1,7.4
1911,40.3,8.0
1912,57.0,12.3
1913,76.6,19.5
1914,52.3,45.7
1915,19.5,51.1
1916,11.2,29.7
1917,7.6,15.8
1918,14.6,9.7
1919,16.2,10.1
1920,24.7,8.6
"""
with open(os.path.join(here, "lynxhare.csv"), "w") as f:
    f.write(lynxhare)
print("wrote", sorted(os.listdir(here)))
