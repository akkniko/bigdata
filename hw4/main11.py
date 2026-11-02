import csv
import json
import datetime as dtm
import urllib.request

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os, sys
import io

np.random.seed(1)
Z_CRIT = 1.96
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


# МЕТОД ПРОНИ
def prony(x, m, dt):
    x = np.asarray(x, dtype=complex)
    n = len(x)
    if n <= 2 * m:
        raise ValueError("нужно n > 2m")

    X = np.array([[x[i - k] for k in range(1, m + 1)] for i in range(m, n)])
    b = -x[m:n]
    a, *_ = np.linalg.lstsq(X, b, rcond=None)

    z = np.roots(np.concatenate(([1.0], a)))
    lam = np.log(np.abs(z)) / dt
    omega = np.arctan2(z.imag, z.real) / (2 * np.pi * dt)

    V = z[None, :] ** np.arange(n)[:, None]
    hc, *_ = np.linalg.lstsq(V, x, rcond=None)
    A = np.abs(hc)
    phi = np.arctan2(hc.imag, hc.real)

    return dict(a=a, z=z, lam=lam, omega=omega, h=hc, A=A, phi=phi, V=V)


def prony_reconstruct(res):
    return (res["V"] @ res["h"]).real


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def task1():
    print("=" * 78)
    print("ЗАДАНИЕ 1 (Лекция 11): метод Прони для модельного ряда")
    print("=" * 78)

    h = 0.02
    n = 200
    i = np.arange(1, n + 1)
    t = h * i
    x = sum(k * np.exp(-t / k) * np.cos(4 * np.pi * k * t + np.pi / k) for k in (1, 2, 3))

    m = 4
    res = prony(x, m, h)

    pos = np.where(res["omega"] > 0)[0]
    pos = pos[np.argsort(res["omega"][pos])]

    h0 = res["h"] / res["z"]

    print(f"\nОтсчётов n = {n}, модальная глубина m = {m} (n > 2m)")
    print("Корни характеристического полинома, |z| (для затухающих компонент < 1):")
    print("   ", np.round(np.abs(res["z"]), 5))

    print("\nОценённые параметры компонент (положительные частоты) и точные значения:")
    print(f"{'k':>2}{'частота ω':>14}{'λ=ln|z|/dt':>15}{'амплитуда 2|h|':>17}{'фаза φ':>14}")
    for k, idx in zip((1, 2, 3), pos):
        amp = 2 * np.abs(h0[idx])          # вещественная амплитуда: сумма пары сопряжённых
        ph = np.angle(h0[idx])
        print(f"{k:>2}{res['omega'][idx]:>14.5f}{res['lam'][idx]:>15.5f}{amp:>17.5f}{ph:>14.5f}")
        print(f"{'':>2}{2 * k:>14.5f}{-1.0 / k:>15.5f}{k:>17.5f}{np.pi / k:>14.5f}   <- точное значение")
        dphi = wrap(ph - np.pi / k)
        print(f"{'':>2}   ошибки:  Δω = {res['omega'][idx] - 2 * k:+.2e},  Δλ = {res['lam'][idx] + 1.0 / k:+.2e},  "
              f"ΔA = {amp - k:+.2e},  Δφ = {dphi:+.2e}")

    x_rec = prony_reconstruct(res)
    err = np.max(np.abs(x - x_rec))
    print(f"\nМаксимальная ошибка восстановления ряда по модели Прони: {err:.2e}")

    fig, axes = plt.subplots(3, 1, figsize=(11, 10))
    axes[0].plot(i, x, "b-", lw=2, label="модельный ряд")
    axes[0].plot(i, x_rec, "r--", lw=1.5, label="восстановлено по Прони")
    axes[0].set_xlabel("i"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_title("Метод Прони: ряд и его восстановление")

    A_f = np.abs(np.fft.fft(x))
    f_axis = np.arange(n) / (n * h)
    half = n // 2
    axes[1].plot(f_axis[:half], A_f[:half], "k-")
    axes[1].set_xlabel("частота, Гц"); axes[1].set_ylabel("|X(f)|")
    axes[1].set_title("Спектр Фурье"); axes[1].grid(alpha=0.3)

    freqs = res["omega"][pos]
    amps = 2 * np.abs(h0[pos])
    axes[2].stem(freqs, amps, basefmt=" ")
    axes[2].set_xlim(axes[1].get_xlim())
    axes[2].set_xlabel("частота, Гц"); axes[2].set_ylabel("амплитуда")
    axes[2].set_title("Спектр Прони (точные частоты 2, 4, 6 Гц)"); axes[2].grid(alpha=0.3)
    fig.tight_layout()


#критерии случайности
def turning_points_test(x):
    x = np.asarray(x)
    n = len(x)
    a, b, c = x[:-2], x[1:-1], x[2:]
    p = int((((a < b) & (b > c)) | ((a > b) & (b < c))).sum())
    Ep = 2.0 * (n - 2) / 3.0
    sp = np.sqrt((16.0 * n - 29.0) / 90.0)
    return p, Ep, sp, (p - Ep) / sp


def kendall_tau_test(x):
    x = np.asarray(x)
    n = len(x)
    P = int(np.triu(x[None, :] > x[:, None], k=1).sum())
    tau = 4.0 * P / (n * (n - 1)) - 1.0
    s_tau = np.sqrt(2.0 * (2 * n + 5) / (9.0 * n * (n - 1)))
    return tau, s_tau, tau / s_tau


def randomness_report(name, r):
    p, Ep, sp, zp = turning_points_test(r)
    tau, s_tau, zt = kendall_tau_test(r)
    if abs(zp) < Z_CRIT:
        vp = "ряд случаен"
    elif p > Ep:
        vp = "ряд быстро колеблется (p > E(p))"
    else:
        vp = "соседние значения положительно коррелированы (p < E(p))"
    if abs(zt) < Z_CRIT:
        vt = "тренда нет"
    else:
        vt = "возрастающий тренд" if tau > 0 else "падающий тренд"
    print(f"  {name}")
    print(f"     поворотные точки: p = {p}, E(p) = {Ep:.1f}, s(p) = {sp:.2f}, (p-E(p))/s(p) = {zp:+.2f} -> {vp}")
    print(f"     коэф. Кендэла:    tau = {tau:+.4f}, s(tau) = {s_tau:.4f}, tau/s(tau) = {zt:+.2f} -> {vt}")


#  ДАННЫЕ ДЛЯ ЗАДАНИЯ 2
CITY = "Санкт-Петербург"
LAT, LON = 59.94, 30.31
START, END = "2024-01-01", "2025-12-31"
CSV_PATH = "temperature_daily.csv"       # файл с данными (дата;температура)
TRY_DOWNLOAD = True                      # пробовать скачать с Open-Meteo, если файла нет


def parse_date(s):
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y"):
        try:
            return dtm.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    raise ValueError(s)


def load_csv(path):
    """Читает CSV: первая колонка - дата (ГГГГ-ММ-ДД или ДД.ММ.ГГГГ), вторая - температура."""
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    delim = ";" if text.count(";") > text.count(",") else ","
    dates, vals = [], []
    for row in csv.reader(text.splitlines(), delimiter=delim):
        if len(row) < 2:
            continue
        try:
            d = parse_date(row[0].strip())
            v = float(row[1].strip().replace(",", ".")) if row[1].strip() else np.nan
        except ValueError:
            continue                      # заголовок или мусорная строка
        dates.append(d)
        vals.append(v)
    return dates, np.array(vals, dtype=float)


def download_open_meteo(lat, lon, start, end):
    """Среднесуточная температура (Open-Meteo Archive API, без ключа)."""
    url = ("https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
           "&daily=temperature_2m_mean&timezone=auto")
    with urllib.request.urlopen(url, timeout=30) as r:
        js = json.loads(r.read().decode("utf-8"))
    dates = [parse_date(s) for s in js["daily"]["time"]]
    vals = np.array([np.nan if v is None else v for v in js["daily"]["temperature_2m_mean"]], dtype=float)
    return dates, vals


def synthetic_demo():
    """ДЕМО: синтетический ряд (годовой цикл + небольшой тренд + коррелированный шум)."""
    d0 = parse_date(START)
    n = (parse_date(END) - d0).days + 1
    t = np.arange(n)
    noise = np.zeros(n)
    for k in range(1, n):
        noise[k] = 0.7 * noise[k - 1] + np.random.normal(0, 2.5)
    vals = 5.0 - 12.0 * np.cos(2 * np.pi * (t - 20) / 365.25) + 0.4 * t / 365.25 + noise
    return [d0 + dtm.timedelta(days=int(k)) for k in t], vals


def get_data():
    if os.path.exists(CSV_PATH):
        dates, vals = load_csv(CSV_PATH)
        return dates, vals, f"файл {CSV_PATH}"
    if TRY_DOWNLOAD:
        try:
            dates, vals = download_open_meteo(LAT, LON, START, END)
            with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["date", "temp"])
                for d, v in zip(dates, vals):
                    w.writerow([d.isoformat(), "" if np.isnan(v) else f"{v:.1f}"])
            return dates, vals, f"Open-Meteo ({CITY}), сохранено в {CSV_PATH}"
        except Exception as e:
            print(f"[!] Не удалось скачать данные ({type(e).__name__}: {e}).")
    print("[!] ИСПОЛЬЗУЕТСЯ СИНТЕТИЧЕСКИЙ ДЕМО-РЯД, а не реальные температуры!")
    print(f"    Положите свой файл {CSV_PATH} рядом со скриптом (колонки: дата, температура).")
    dates, vals = synthetic_demo()
    return dates, vals, "ДЕМО (синтетика)"


def sma_valid(x, m):
    """Простое скользящее среднее, окно 2m+1; только там, где окно целиком внутри ряда."""
    w = 2 * m + 1
    return np.arange(m, len(x) - m), np.convolve(x, np.ones(w) / w, mode="valid")


def median_valid(x, m):
    """Скользящая медиана, окно 2m+1; только там, где окно целиком внутри ряда."""
    idx = np.arange(m, len(x) - m)
    return idx, np.array([np.median(x[k - m:k + m + 1]) for k in idx])


#  ЗАДАНИЕ 2
def task2():
    print("\n" + "=" * 78)
    print("ЗАДАНИЕ 2: среднесуточные температуры за два года - тренд и сезонность")
    print("=" * 78)

    dates, x, source = get_data()
    n_raw = len(x)
    nan = np.isnan(x)
    if nan.any():                                         # пропуски - линейная интерполяция
        x[nan] = np.interp(np.flatnonzero(nan), np.flatnonzero(~nan), x[~nan])
    n = len(x)
    t = np.arange(n, dtype=float)                         # время в сутках (шаг dt = 1 сутки)
    print(f"Источник: {source}")
    print(f"Период: {dates[0]} .. {dates[-1]}, отсчётов n = {n}, пропусков заполнено: {int(nan.sum())}")
    if n < 700:
        print("[!] Меньше двух лет данных - выводы о сезонности/тренде будут слабыми.")

    m = 182                                               # окно 2m+1 = 365 суток
    i_sma, y_sma = sma_valid(x, m)
    i_med, y_med = median_valid(x, m)
    i_mon, y_mon = sma_valid(x, 15)                       # окно 31 сутки - для наглядности

    print(f"\n1) Скользящее среднее/медиана с окном {2 * m + 1} суток (полный период сезонного цикла):")
    print(f"   определены для {len(i_sma)} центральных точек из {n}")
    lr = stats.linregress(i_sma / 365.25, y_sma)
    print(f"   изменение скользящего среднего на этом отрезке: {y_sma[-1] - y_sma[0]:+.2f} °C "
          f"(линейный наклон {lr.slope:+.2f} °C/год)")

    T = 365.25
    D = np.column_stack([np.ones(n), t / T, np.cos(2 * np.pi * t / T), np.sin(2 * np.pi * t / T)])
    beta, *_ = np.linalg.lstsq(D, x, rcond=None)
    fit = D @ beta
    resid = x - fit
    r1 = np.corrcoef(resid[:-1], resid[1:])[0, 1]         # автокорреляция остатков
    s2 = resid @ resid / (n - 4)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(D.T @ D)))
    inflate = np.sqrt((1 + r1) / (1 - r1))                # поправка на автокорреляцию (AR(1))
    se_adj = se[1] * inflate
    p_slope = 2 * (1 - stats.t.cdf(abs(beta[1] / se_adj), n - 4))
    amp = np.hypot(beta[2], beta[3])
    day_max = (np.arctan2(beta[3], beta[2]) / (2 * np.pi) * T) % T
    date_max = dates[0] + dtm.timedelta(days=int(round(day_max)))

    print("\n2) Модель: x(t) = a + b*t + c*cos(2πt/T) + d*sin(2πt/T), T = 365.25 суток (МНК):")
    print(f"   среднее значение a = {beta[0]:.2f} °C")
    print(f"   тренд b = {beta[1]:+.2f} °C/год, стд. ошибка (с поправкой на автокорреляцию, r1 = {r1:.2f}) = {se_adj:.2f}, "
          f"p-value = {p_slope:.3f} -> {'тренд значим' if p_slope < 0.05 else 'значимого тренда нет'}")
    print(f"   сезонная амплитуда = {amp:.2f} °C, максимум года около {date_max:%d.%m}")
    print(f"   доля дисперсии, объяснённая моделью: R^2 = {1 - resid.var() / x.var():.3f}")

    # ---------------- 3. критерии Кендэла и поворотных точек ----------------
    seasonal = beta[2] * np.cos(2 * np.pi * t / T) + beta[3] * np.sin(2 * np.pi * t / T)
    x_ds = x - seasonal                                   # ряд без сезонности (тренд остаётся)
    print("\n3) Проверка по критериям из лекции 9 (уровень 5 %):")
    randomness_report("исходный ряд (сезонность маскирует тренд)", x)
    randomness_report("ряд без сезонной компоненты", x_ds)
    randomness_report("остатки полной модели (тренд + сезонность)", resid)

    # ---------------- 4. спектр Фурье (лекция 10) ----------------
    x0 = x - x.mean()
    A = np.abs(np.fft.fft(x0))
    half = n // 2
    j = np.arange(1, half)
    j_max = int(j[np.argmax(A[1:half])])
    print("\n4) Амплитудный спектр Фурье:")
    print(f"   главный пик j = {j_max}: частота {j_max / n:.5f} 1/сут, период = {n / j_max:.1f} суток; "
          f"амплитуда 2|X|/n = {2 * A[j_max] / n:.2f} °C")

    # ---------------- 5. метод Прони (лекция 11) ----------------
    mp = 8
    res = prony(x0, mp, 1.0)
    h0 = res["h"] / res["z"]
    pos = np.where(res["omega"] > 0)[0]
    pos = pos[np.argsort(-np.abs(h0[pos]))]
    print(f"\n5) Метод Прони (m = {mp}, dt = 1 сутки), компоненты с положительной частотой по убыванию амплитуды:")
    print(f"   {'период, сут':>12}{'амплитуда 2|h|':>16}{'λ=ln|z|, 1/сут':>17}")
    for idx in pos[:5]:
        print(f"   {1 / res['omega'][idx]:>12.1f}{2 * np.abs(h0[idx]):>16.2f}{res['lam'][idx]:>17.5f}")
    print("   (на реальных зашумлённых данных малые компоненты Прони неустойчивы; "
          "доверять стоит главной)")

    # ---------------- графики ----------------
    xd = np.array([(d - dates[0]).days for d in dates])
    fig, ax = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(xd, x, color="lightgray", lw=1, label="среднесуточная температура")
    ax[0].plot(i_mon, y_mon, "g-", lw=1.2, label="скользящее среднее, окно 31")
    ax[0].plot(i_sma, y_sma, "r-", lw=2.5, label="скользящее среднее, окно 365 (тренд)")
    ax[0].plot(i_med, y_med, "b-", lw=2, label="скользящая медиана, окно 365")
    ax[0].plot(xd, fit, "k--", lw=1.2, label="тренд + годовая гармоника (МНК)")
    ax[0].set_ylabel("°C"); ax[0].legend(fontsize=8, loc="lower center", ncol=2); ax[0].grid(alpha=0.3)
    ax[0].set_title(f"Температура, {CITY if 'ДЕМО' not in source else 'ДЕМО-ряд'}")
    ax[1].plot(xd, x_ds, color="gray", lw=1, label="ряд без сезонной компоненты")
    ax[1].plot(xd, beta[0] + beta[1] * t / T, "r-", lw=2, label=f"линейный тренд {beta[1]:+.2f} °C/год")
    ax[1].set_xlabel("сутки от начала ряда"); ax[1].set_ylabel("°C")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.tight_layout()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(j / n, A[1:half], "k-")
    ax[0].axvline(j_max / n, color="r", ls="--", label=f"период {n / j_max:.0f} сут")
    ax[0].set_xlabel("частота j/n, 1/сут"); ax[0].set_ylabel("|X(j)|")
    ax[0].set_title("Амплитудный спектр Фурье"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].stem(res["omega"][pos], 2 * np.abs(h0[pos]), basefmt=" ")
    ax[1].set_xlabel("частота, 1/сут"); ax[1].set_ylabel("амплитуда")
    ax[1].set_title("Спектр Прони"); ax[1].grid(alpha=0.3)
    fig.tight_layout()


if __name__ == "__main__":
    task1()
    task2()
    plt.show()