"""
Лекции 17-18. Регрессионный анализ.
Задания 1-4: простая линейная регрессия (вручную по формулам лекции)
и мультипликативная нелинейная модель Y = alpha * X^gamma * eps.

Зависимости: numpy, matplotlib, scipy
    pip install numpy matplotlib scipy
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
#1: рост (см) и вес (кг), 5-10 взрослых людей
HEIGHT = [158, 164, 170, 173, 176, 180, 183, 188]
WEIGHT = [52, 59, 66, 70, 72, 78, 84, 91]

# 4: возраст (лет) и вес (кг), 10-20 значений.
AGE = [3, 6, 9, 12, 15, 18, 22, 27, 33, 38, 45, 52, 58, 65, 72]
AGE_WEIGHT = [14, 21, 30, 42, 56, 64, 70, 73, 76, 79, 80, 80, 78, 76, 73]


def mean(v):
    return sum(v) / len(v)


def simple_linear_regression(x, y):
    """МНК-оценки по формулам лекции:
    b1 = sum((xi-xm)(yi-ym)) / sum((xi-xm)^2),  b0 = ym - b1*xm
    и все характеристики адекватности модели."""
    n = len(x)
    xm, ym = mean(x), mean(y)

    sxy = sum((xi - xm) * (yi - ym) for xi, yi in zip(x, y))
    sxx = sum((xi - xm) ** 2 for xi in x)
    syy = sum((yi - ym) ** 2 for yi in y)

    b1 = sxy / sxx
    b0 = ym - b1 * xm

    y_hat = [b0 + b1 * xi for xi in x]
    residuals = [yi - yh for yi, yh in zip(y, y_hat)]

    rss = sum(e ** 2 for e in residuals)          # сумма квадратов остатков
    tss = syy                                     # полная изменчивость отклика
    rse = math.sqrt(rss / (n - 2))                # стандартная ошибка остатков
    eta2 = (tss - rss) / tss                      # корреляционное отношение R^2
    r = sxy / math.sqrt(sxx * syy)                # коэффициент Пирсона

    # Стандартные ошибки оценок (sigma^2 заменяем на RSE^2)
    se_b1 = math.sqrt(rse ** 2 / sxx)
    se_b0 = math.sqrt(rse ** 2 * (1 / n + xm ** 2 / sxx))

    # t-статистика для H0: b1 = 0 и p-значение (t-распределение, n-2 ст. св.)
    t_stat = b1 / se_b1
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 2))

    return {
        "n": n, "b0": b0, "b1": b1, "y_hat": y_hat, "residuals": residuals,
        "rss": rss, "tss": tss, "rse": rse, "eta2": eta2, "r": r,
        "se_b0": se_b0, "se_b1": se_b1, "t": t_stat, "p": p_value,
        "ci_b0": (b0 - 2 * se_b0, b0 + 2 * se_b0),   # 95% ДИ по лекции: +-2*SE
        "ci_b1": (b1 - 2 * se_b1, b1 + 2 * se_b1),
    }


def print_report(res, title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    print(f"n = {res['n']}")
    print(f"b0 = {res['b0']:.4f}   (SE = {res['se_b0']:.4f}, "
          f"95% ДИ: [{res['ci_b0'][0]:.4f}; {res['ci_b0'][1]:.4f}])")
    print(f"b1 = {res['b1']:.4f}   (SE = {res['se_b1']:.4f}, "
          f"95% ДИ: [{res['ci_b1'][0]:.4f}; {res['ci_b1'][1]:.4f}])")
    print(f"t = {res['t']:.3f},  p-value = {res['p']:.3e}")
    print(f"RSS = {res['rss']:.4f}")
    print(f"TSS = {res['tss']:.4f}")
    print(f"RSE = {res['rse']:.4f}")
    print(f"eta^2 (R^2) = {res['eta2']:.4f}")
    print(f"r (Пирсон) = {res['r']:.4f},  r^2 = {res['r'] ** 2:.4f}")


# Задания 1-3

def tasks_1_to_3():
    # --- Задание 1: таблица ---
    print("ЗАДАНИЕ 1: Таблица: рост и вес")
    print(f"{'№':>3} {'Рост, см':>10} {'Вес, кг':>10}")
    for i, (h, w) in enumerate(zip(HEIGHT, WEIGHT), 1):
        print(f"{i:>3} {h:>10} {w:>10}")

    # --- Задание 2: модель вес = b0 + b1 * рост (вручную) ---
    res = simple_linear_regression(HEIGHT, WEIGHT)
    print("\nЗАДАНИЕ 2: Модель простой линейной регрессии")
    print(f"Вес = {res['b0']:.3f} + {res['b1']:.4f} * Рост")

    plt.figure(figsize=(8, 5))
    plt.scatter(HEIGHT, WEIGHT, color="black", label="Исходные точки", zorder=3)
    xs = [min(HEIGHT) - 2, max(HEIGHT) + 2]
    plt.plot(xs, [res["b0"] + res["b1"] * v for v in xs], color="red",
             linewidth=2,
             label=f"y = {res['b0']:.2f} + {res['b1']:.3f}x")
    plt.xlabel("Рост, см")
    plt.ylabel("Вес, кг")
    plt.title("Задание 2. Линейная регрессия: вес от роста")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("task2_linear.png", dpi=150)

    print_report(res, "ЗАДАНИЕ 3: Характеристики адекватности линейной модели")

    print("\nВыводы:")
    if res["p"] < 0.01:
        print("- p-значение < 1%: гипотеза H0: b1 = 0 отвергается, "
              "связь между ростом и весом статистически значима.")
    elif res["p"] < 0.05:
        print("- p-значение < 5%: H0 отвергается на уровне 5%.")
    else:
        print("- p-значение >= 5%: H0 не отвергается, связь не доказана.")
    print(f"- eta^2 = {res['eta2']:.3f}: линейная модель объясняет "
          f"{res['eta2'] * 100:.1f}% изменчивости веса.")
    if res["eta2"] > 0.7:
        print("- Значение близко к 1 -> линейная модель адекватна.")
    elif res["eta2"] > 0.3:
        print("- Модель объясняет часть изменчивости, адекватность умеренная.")
    else:
        print("- Значение близко к 0 -> модель неадекватна или велика "
              "дисперсия ошибок.")
    print(f"- RSE = {res['rse']:.3f} кг: типичное отклонение фактического "
          f"веса от прогноза модели.")
    print(f"- Проверка: eta^2 = r^2 -> {res['eta2']:.4f} = {res['r'] ** 2:.4f}")



def task_4():
    print("\n\nЗАДАНИЕ 4: Таблица: возраст и вес")
    print(f"{'№':>3} {'Возраст':>9} {'Вес, кг':>9}")
    for i, (a, w) in enumerate(zip(AGE, AGE_WEIGHT), 1):
        print(f"{i:>3} {a:>9} {w:>9}")

    # замена переменных
    Z = [math.log(a) for a in AGE]
    V = [math.log(w) for w in AGE_WEIGHT]

    lin = simple_linear_regression(Z, V)
    print_report(lin, "Линеаризованная модель: ln(Вес) = b0 + b1 * ln(Возраст)")

    alpha = math.exp(lin["b0"])
    gamma = lin["b1"]
    print(f"\nПараметры исходной модели: alpha = exp(b0) = {alpha:.4f}, "
          f"gamma = b1 = {gamma:.4f}")
    print(f"Вес = {alpha:.4f} * Возраст^{gamma:.4f}")

    # Адекватность в исходных переменных (после обратного преобразования)
    y_pred = [alpha * a ** gamma for a in AGE]
    n = len(AGE)
    ym = mean(AGE_WEIGHT)
    rss = sum((y - yp) ** 2 for y, yp in zip(AGE_WEIGHT, y_pred))
    tss = sum((y - ym) ** 2 for y in AGE_WEIGHT)
    rse = math.sqrt(rss / (n - 2))
    eta2 = (tss - rss) / tss
    print("\nАдекватность в исходных переменных (вес, кг):")
    print(f"RSS = {rss:.3f},  TSS = {tss:.3f},  RSE = {rse:.3f} кг,  "
          f"R^2 = {eta2:.4f}")

    # График
    plt.figure(figsize=(8, 5))
    plt.scatter(AGE, AGE_WEIGHT, color="black", label="Исходные точки", zorder=3)
    xs = np.linspace(min(AGE), max(AGE), 300)
    plt.plot(xs, alpha * xs ** gamma, color="red", linewidth=2,
             label=f"y = {alpha:.2f}·x^{gamma:.3f}")
    plt.xlabel("Возраст, лет")
    plt.ylabel("Вес, кг")
    plt.title("Задание 4. Мультипликативная модель: вес от возраста")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("task4_multiplicative.png", dpi=150)

    # График в лог-координатах (там модель линейна)
    plt.figure(figsize=(8, 5))
    plt.scatter(Z, V, color="black", label="ln(вес) vs ln(возраст)", zorder=3)
    zs = [min(Z), max(Z)]
    plt.plot(zs, [lin["b0"] + lin["b1"] * z for z in zs], color="red",
             linewidth=2, label="Линейная регрессия в лог-координатах")
    plt.xlabel("ln(Возраст)")
    plt.ylabel("ln(Вес)")
    plt.title("Задание 4. Линеаризованная модель")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("task4_loglog.png", dpi=150)

    # График остатков (проверка адекватности: не должно быть структуры)
    plt.figure(figsize=(8, 4))
    plt.scatter(AGE, [y - yp for y, yp in zip(AGE_WEIGHT, y_pred)],
                color="blue")
    plt.axhline(0, color="red")
    plt.xlabel("Возраст, лет")
    plt.ylabel("Остаток, кг")
    plt.title("Остатки мультипликативной модели")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("task4_residuals.png", dpi=150)

    # Выводы
    print(f"- p-значение для gamma: {lin['p']:.3e} "
          f"({'значим' if lin['p'] < 0.05 else 'не значим'} на уровне 5%).")
    print(f"- R^2 в лог-координатах = {lin['eta2']:.3f}, "
          f"в исходных переменных = {eta2:.3f}.")


if __name__ == "__main__":
    tasks_1_to_3()
    task_4()
    plt.show()