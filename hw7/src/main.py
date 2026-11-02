"""
Лекция 22. Гребневая регрессия и лассо, полином степени p=11.
Целевые функции как в лекции:
  ridge: RSS + lam * sum(b^2)      lasso: RSS + lam * sum(|b|)
Свободный член не штрафуется.

pip install numpy matplotlib scikit-learn
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Lasso

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# warnings.filterwarnings("ignore")

X = np.array([-2.0, -1, 0, 1, 2])
Y = np.array([-7.0, 0, 1, 2, 9])
P = 11
LAMS = [10, 1, 0.1, 0.01, 0.001]
SIGMAS = [0.1, 0.2, 0.3]
NAMES = ["1"] + [f"x^{k}" for k in range(1, P + 1)]
LAM = 0.1  # рабочее значение штрафа для задания 3
tt = np.linspace(-2.2, 2.2, 400)


def design(x):
    return np.column_stack([x ** k for k in range(1, P + 1)])


def ridge(F, y, lam):
    fm, ym = F.mean(0), y.mean()
    Fc = F - fm
    b = np.linalg.solve(Fc.T @ Fc + lam * np.eye(P), Fc.T @ (y - ym))
    return ym - fm @ b, b


def lasso(F, y, lam):
    # sklearn минимизирует RSS/(2n) + alpha*|b|  =>  alpha = lam/(2n)
    m = Lasso(alpha=lam / (2 * len(y)), max_iter=10 ** 5, tol=1e-9).fit(F, y)
    return m.intercept_, m.coef_


METHODS = {"Гребневая": ridge, "Лассо": lasso}


def predict(b0, b, t):
    return b0 + design(t) @ b


def rss(fit, F, y):
    return float(np.sum((y - predict(*fit, X)) ** 2))


def terms(b0, b, eps=1e-6):
    c = np.r_[b0, b]
    return ", ".join(f"{NAMES[i]}:{c[i]:.4g}" for i in range(len(c))
                     if abs(c[i]) > eps)


# ---------------- Задание 2 ----------------
F = design(X)
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, method) in zip(axs, METHODS.items()):
    print(f"\n{name}, p={P}")
    for lam in LAMS:
        fit = method(F, Y, lam)
        print(f"lam={lam:<6} RSS={rss(fit, F, Y):<10.4g} {terms(*fit)}")
        ax.plot(tt, predict(*fit, tt), label=f"λ={lam}")
    ax.scatter(X, Y, c="k", zorder=3)
    ax.set(title=name, xlabel="x", ylabel="y", ylim=(-10, 12))
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.savefig("task2.png", dpi=150)

# ---------------- Задание 3 ----------------
lam_best = {n: LAM for n in METHODS}
clean = {n: np.r_[m(F, Y, lam_best[n])[0], m(F, Y, lam_best[n])[1]]
         for n, m in METHODS.items()}
rng = np.random.default_rng(0)

fig, axs = plt.subplots(2, 3, figsize=(15, 8))
print(f"\nШум, lam={LAM}")
for j, s in enumerate(SIGMAS):
    yn = Y + rng.normal(0, s, len(Y))
    for i, (name, method) in enumerate(METHODS.items()):
        lam = lam_best[name]
        fit = method(F, yn, lam)
        print(f"sigma={s} {name}: {terms(*fit)}")
        ax = axs[i, j]
        ax.plot(tt, predict(*fit, tt), "r")
        ax.scatter(X, yn, c="k", zorder=3)
        ax.set(title=f"{name}, σ={s}, λ={lam:.3g}", ylim=(-10, 12))
        ax.grid(True)

    # средний сдвиг коэффициентов относительно случая без шума (100 реализаций)
    dev = {n: [] for n in METHODS}
    for _ in range(100):
        yr = Y + rng.normal(0, s, len(Y))
        for n, m in METHODS.items():
            b0, b = m(F, yr, lam_best[n])
            dev[n].append(np.linalg.norm(np.r_[b0, b] - clean[n]))
    print(f"  ||b_шум - b_без шума||: "
          + ", ".join(f"{n}={np.mean(v):.4g}" for n, v in dev.items()))
plt.tight_layout()
plt.savefig("task3.png", dpi=150)
plt.show()