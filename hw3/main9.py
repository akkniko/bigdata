import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import sys
sys.stdout.reconfigure(encoding='utf-8')


np.random.seed(42)  
n_points = 501      
k = np.arange(n_points)
h = 0.05

true_trend = np.sqrt(k * h)
noise = np.random.normal(0, 1, size=n_points)
x = true_trend + noise

def sma_edges(x, m):
    n = len(x)
    y = np.empty(n)
    for i in range(n):
        mm = min(m, i, n - 1 - i)
        y[i] = x[i - mm:i + mm + 1].mean()
    return y

def median_edges(x, m):
    n = len(x)
    y = np.empty(n)
    for i in range(n):
        mm = min(m, i, n - 1 - i)
        y[i] = np.median(x[i - mm:i + mm + 1])
    y[0] = np.median([x[0], x[1], 3 * x[1] - 2 * x[2]])
    y[-1] = np.median([x[-1], x[-2], 3 * x[-2] - 2 * x[-3]])
    return y

def turning_points_test(res):
    """
    Критерий поворотных точек Кендалла.
    """
    res = np.asarray(res)
    res = res[~np.isnan(res)]
    n = len(res)
    
    # Считаем поворотные точки: локальные максимумы и минимумы
    p = np.sum(((res[1:-1] > res[:-2]) & (res[1:-1] > res[2:])) | 
               ((res[1:-1] < res[:-2]) & (res[1:-1] < res[2:])))
    
    E_p = (2 / 3) * (n - 2)
    D_p = (16 * n - 29) / 90
    std_p = np.sqrt(D_p)
    z_score = (p - E_p) / std_p if std_p > 0 else 0
    p_val = 2 * (1 - stats.norm.cdf(abs(z_score)))
    
    return p, E_p, std_p, z_score, p_val

def kendall_rank_correlation(res):
    """
    Ранговая корреляция Кендалла для проверки наличия тренда в остатках.
    """
    res = np.asarray(res)
    res = res[~np.isnan(res)]
    n = len(res)
    time_indices = np.arange(n)
    
    tau, p_val = stats.kendalltau(time_indices, res) #τ = 4P/(n(n−1)) − 1
    
    E_tau = 0.0
    D_tau = (2 * (2 * n + 5)) / (9 * n * (n - 1))
    std_tau = np.sqrt(D_tau)
    z_tau = (tau - E_tau) / std_tau  # ИСПРАВЛЕНО: добавлена Z-статистика τ/s(τ), как в лекции
    
    return tau, E_tau, std_tau, z_tau, p_val

m_values = [10, 25, 55] #окна 21, 51, 111

# общий отрезок k = 55...445, где определены все окна, для сравнения MSE
common = slice(max(m_values), n_points - max(m_values))

results_sma = {}
results_median = {}

fig, axes = plt.subplots(len(m_values), 1, figsize=(14, 10), sharex=True)

print("ЗАДАНИЯ 1")

for ax, m in zip(axes, m_values):
    window = 2 * m + 1
    
    sma_trend = sma_edges(x, m)
    results_sma[window] = sma_trend
    
    median_trend = median_edges(x, m)
    results_median[window] = median_trend
    
    ax.plot(k, x, label='Исходный ряд x_k', color='gray', alpha=0.5)
    ax.plot(k, true_trend, label='Истинный тренд sqrt(k*h)', color='black', linewidth=2)
    ax.plot(k, sma_trend, label=f'SMA (окно {window})')
    ax.plot(k, median_trend, '--', label=f'Медиана (окно {window})')
    ax.set_ylabel('x_k')
    ax.legend(loc='upper left')
    ax.grid(True)

axes[0].set_title('Сглаживание временного ряда: SMA и Скользящая медиана')
axes[-1].set_xlabel('k')
plt.tight_layout()
plt.show()

# 4 и 5. Оценка качества и проверка остатков
print("\n--- Анализ простого скользящего среднего (SMA) ---")
for window, trend in results_sma.items():
    mse_common = np.mean((trend[common] - true_trend[common]) ** 2)
    mse_all = np.mean((trend - true_trend) ** 2)
    residuals = x - trend
    
    p, E_p, std_p, z_p, p_val_p = turning_points_test(residuals)
    tau, E_tau, std_tau, z_tau, p_val_tau = kendall_rank_correlation(residuals)
    
    print(f"\nОкно {window} (m={window//2}):")
    print(f"  MSE относительно истинного тренда (k=55..445): {mse_common:.4f}, по всему ряду: {mse_all:.4f}")
    print(f"  Поворотные точки: p={p}, E(p)={E_p:.2f}, std(p)={std_p:.2f}, Z={z_p:.2f}, p-value={p_val_p:.4f}")
    print(f"  Кендалл tau: tau={tau:.4f}, std(tau)={std_tau:.4f}, Z={z_tau:.2f}, p-value={p_val_tau:.4f}")

print("\n--- Анализ скользящей медианы ---")
for window, trend in results_median.items():
    mse_common = np.mean((trend[common] - true_trend[common]) ** 2)
    mse_all = np.mean((trend - true_trend) ** 2)
    residuals = x - trend
    
    p, E_p, std_p, z_p, p_val_p = turning_points_test(residuals)
    tau, E_tau, std_tau, z_tau, p_val_tau = kendall_rank_correlation(residuals)
    
    print(f"\nОкно {window} (m={window//2}):")
    print(f"  MSE относительно истинного тренда (k=55..445): {mse_common:.4f}, по всему ряду: {mse_all:.4f}")
    print(f"  Поворотные точки: p={p}, E(p)={E_p:.2f}, std(p)={std_p:.2f}, Z={z_p:.2f}, p-value={p_val_p:.4f}")
    print(f"  Кендалл tau: tau={tau:.4f}, std(tau)={std_tau:.4f}, Z={z_tau:.2f}, p-value={p_val_tau:.4f}")

# графики рядов остатков
fig, axes = plt.subplots(2, len(m_values), figsize=(14, 6), sharey=True)
for j, window in enumerate(results_sma):
    for i, (name, res_dict) in enumerate((('SMA', results_sma), ('Медиана', results_median))):
        axes[i, j].plot(k, x - res_dict[window], 'k-', linewidth=0.7)
        axes[i, j].axhline(0, color='r', linewidth=0.8)
        axes[i, j].set_title(f'Остатки: {name}, окно {window}')
        axes[i, j].grid(True)
plt.tight_layout()
plt.show()

