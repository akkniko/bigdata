import io
import sys
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats

sys.stdout.reconfigure(encoding='utf-8')

def compute_ema(series_values, alpha):
    """Экспоненциальное скользящее среднее (EMA)."""
    y = np.zeros_like(series_values)
    y[0] = series_values[0]  # Начальное условие y_1 = x_1
    for i in range(1, len(series_values)):
        y[i] = alpha * series_values[i] + (1 - alpha) * y[i - 1]
    return y


def turning_points_test(res):
    """Критерий поворотных точек Кендалла (проверка на случайность/белый шум)."""
    res = np.asarray(res)
    res = res[~np.isnan(res)]
    n = len(res)

    p = np.sum(
        ((res[1:-1] > res[:-2]) & (res[1:-1] > res[2:]))
        | ((res[1:-1] < res[:-2]) & (res[1:-1] < res[2:]))
    )

    E_p = (2 / 3) * (n - 2)
    D_p = (16 * n - 29) / 90
    std_p = np.sqrt(D_p)
    z_score = (p - E_p) / std_p if std_p > 0 else 0
    p_val = 2 * (1 - stats.norm.cdf(abs(z_score)))

    return p, E_p, std_p, z_score, p_val


def kendall_rank_correlation(res):
    """Ранговая корреляция Кендалла (проверка на отсутствие остаточного тренда)."""
    res = np.asarray(res)
    res = res[~np.isnan(res)]
    n = len(res)
    time_indices = np.arange(n)

    tau, p_val = stats.kendalltau(time_indices, res)
    D_tau = (2 * (2 * n + 5)) / (9 * n * (n - 1))
    std_tau = np.sqrt(D_tau)

    return tau, std_tau, p_val


# Генерация модельного ряда x_k = sqrt(k*h) + noise
np.random.seed(42)
n_points = 501
k = np.arange(n_points)
h = 0.1

true_trend = 0.5*np.sin(k * h)
noise = np.random.normal(0, 1, size=n_points)
x = true_trend + noise

alphas = [0.01, 0.05, 0.1, 0.3]
results_ema = {}

plt.figure(figsize=(12, 6))
plt.plot(k, x, label="Исходный ряд $x_k$", color="gray", alpha=0.5)
plt.plot(
    k,
    true_trend,
    label=r"Истинный тренд $\sqrt{k \cdot h}$",
    color="black",
    linewidth=2,
)

for alpha in alphas:
    ema_trend = compute_ema(x, alpha)
    results_ema[alpha] = ema_trend
    plt.plot(k, ema_trend, label=f"EMA ($\\alpha={alpha}$)")

plt.title("Выделение тренда методом экспоненциального скользящего среднего")
plt.xlabel("k")
plt.ylabel("$x_k$")
plt.legend()
plt.grid(True)
plt.show()

#Вычисление амплитудного спектра Фурье и главной частоты
fft_vals = np.fft.fft(x)
amplitudes = np.abs(fft_vals)
freqs = np.fft.fftfreq(n_points, d=h)

half_n = n_points // 2
pos_freqs = freqs[1:half_n]
pos_amplitudes = amplitudes[1:half_n]

main_freq_idx = np.argmax(pos_amplitudes)
main_freq = pos_freqs[main_freq_idx]

plt.figure(figsize=(10, 4))
plt.stem(pos_freqs, pos_amplitudes)
plt.title(f"Амплитудный спектр Фурье (Главная частота: {main_freq:.4f} Гц)")
plt.xlabel("Частота (Гц)")
plt.ylabel("Амплитуда")
plt.grid(True)
plt.show()

print("РЕЗУЛЬТАТЫ")
print(
    f"Главная частота модельного ряда: {main_freq:.4f} Гц (амплитуда = {pos_amplitudes[main_freq_idx]:.2f})\n"
)
for alpha, trend in results_ema.items():
    mse = np.mean((trend - true_trend) ** 2)
    residuals = x - trend

    # Случайность остатков
    p, E_p, std_p, z_p, p_val_p = turning_points_test(residuals)
    tau, std_tau, p_val_tau = kendall_rank_correlation(residuals)

    # Несмещенность среднего (t-test)
    res_mean = np.mean(residuals)
    _, p_val_t = stats.ttest_1samp(residuals, 0)

    # Нормальность распределения (Шапиро-Уилк)
    shapiro_stat, p_val_shapiro = stats.shapiro(residuals)

    print(f"--- EMA alpha = {alpha} ---")
    print(f"  MSE (ошибка относительно тренда): {mse:.4f}")
    print(f"  Среднее остатков: {res_mean:.4f} (t-test p-value = {p_val_t:.4f})")
    print(
        f"  Критерий поворотных точек: количество = {p}, "
        f"Z-статистика = {z_p:.2f}, p-value = {p_val_p:.4f} "
        # f"({'Нет оснований отвергнуть случайность' if p_val_p > 0.05 else 'Есть основания отвергнуть случайность'})"
    )
    print(
        f"  Корреляция Кендалла: tau = {tau:.4f}, p-value = {p_val_tau:.4f} "
        # f"({'Нет оснований отвергнуть отсутствие тренда' if p_val_tau > 0.05 else 'Есть остаточный тренд'})"
    )
    print(
        f"  Нормальность (Шапиро-Уилк): W = {shapiro_stat:.4f}, "
        f"p-value = {p_val_shapiro:.4f} "
        # f"({'Нет оснований отвергнуть нормальность' if p_val_shapiro > 0.05 else 'Нормальность отвергается'})\n"
    )