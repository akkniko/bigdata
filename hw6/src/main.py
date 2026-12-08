
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

RANDOM_SEED = 42
OUTPUT_DIR = Path("bigdata_lab_results")
SIGNIFICANCE_LEVEL = 0.05
MAX_POLYNOMIAL_DEGREE = 8
TEMPERATURE_POINT_COUNT = 30
SIMULATION_SEED = 2026
SIMULATION_START_YEAR = 1996

def multiple_linear_regression() -> None:
    print("\n" + "=" * 72)
    print("ЧАСТЬ 1–2. МНОЖЕСТВЕННАЯ ЛИНЕЙНАЯ РЕГРЕССИЯ")
    print("=" * 72)

    rng = np.random.default_rng(RANDOM_SEED)
    n = 20

    # Генерируем 20 различных наборов факторов.
    # Равномерное распределение факторов не противоречит условию задачи:
    # нормальным должно быть распределение случайной ошибки e.
    factors = rng.uniform(low=-5, high=5, size=(n, 3))
    while np.unique(factors, axis=0).shape[0] != n:
        factors = rng.uniform(low=-5, high=5, size=(n, 3))

    x1 = factors[:, 0]
    x2 = factors[:, 1]
    x3 = factors[:, 2]

    # Случайная ошибка e ~ N(0, 1).
    errors = rng.normal(loc=0, scale=1, size=n)

    # Истинная зависимость из условия.
    y = 1 + 3 * x1 - 2 * x2 + x3 + errors

    data = pd.DataFrame({
        "x1": x1,
        "x2": x2,
        "x3": x3,
        "e": errors,
        "y": y,
    })
    data.insert(0, "k", np.arange(1, n + 1))

    print("\nСгенерированные наблюдения:")
    print(data.round(4).to_string(index=False))
    data.to_csv(OUTPUT_DIR / "regression_sample.csv", index=False)

    # Строим модель y = b0 + b1*x1 + b2*x2 + b3*x3.
    X = sm.add_constant(data[["x1", "x2", "x3"]])
    model = sm.OLS(data["y"], X).fit()
    y_pred = model.predict(X)
    residuals = data["y"] - y_pred

    # Показатели качества модели.
    rss = float(np.sum(residuals ** 2))
    tss = float(np.sum((data["y"] - data["y"].mean()) ** 2))
    r_squared = 1 - rss / tss if tss > 0 else np.nan

    # n - p - 1 = 20 - 3 - 1 = 16 степеней свободы.
    p = 3
    rse = float(np.sqrt(rss / (n - p - 1)))

    true_coefficients = pd.Series(
        {"const": 1.0, "x1": 3.0, "x2": -2.0, "x3": 1.0},
        name="Истинное значение",
    )
    estimated_coefficients = model.params.rename("Оценка модели")
    coefficient_table = pd.concat(
        [true_coefficients, estimated_coefficients], axis=1
    )

    print("\nОценённые коэффициенты регрессии:")
    print(coefficient_table.round(5).to_string())
    print("\nУравнение оценённой регрессии:")
    print(
        "ŷ = "
        f"{model.params['const']:.4f} "
        f"+ ({model.params['x1']:.4f}) * x1 "
        f"+ ({model.params['x2']:.4f}) * x2 "
        f"+ ({model.params['x3']:.4f}) * x3"
    )

    print("\nПоказатели качества:")
    print(f"RSS = {rss:.6f}")
    print(f"RSE = sqrt(RSS / (n - p - 1)) = {rse:.6f}")
    print(f"R² (η²) = {r_squared:.6f} ({r_squared * 100:.2f}%)")
    print(f"F-статистика общей значимости = {model.fvalue:.6f}")
    print(f"p-value общей значимости = {model.f_pvalue:.6g}")

    print("\nВывод:")
    print(
        f"Модель объясняет примерно {r_squared * 100:.2f}% изменчивости отклика. "
        f"Типичный размер остатка (RSE) составляет {rse:.4f}."
    )
    if model.f_pvalue < SIGNIFICANCE_LEVEL:
        print(
            "Общая регрессия статистически значима на уровне 0.05 "
            "(p-value < 0.05)."
        )
    else:
        print(
            "Общая регрессия не является статистически значимой на уровне 0.05 "
            "(p-value >= 0.05). При 20 наблюдениях такое возможно из-за случайной ошибки."
        )
    print(
        "Поскольку данные сгенерированы по линейной зависимости из условия, "
        "линейная модель соответствует заданному механизму генерации данных. "
        "Однако R² и F-тест характеризуют качество объяснения и общую значимость, "
        "а не доказывают адекватность модели во всех возможных смыслах."
    )

    # График фактических и предсказанных значений.
    plt.figure(figsize=(8, 5))
    plt.scatter(data["y"], y_pred, label="Наблюдения")
    low = min(data["y"].min(), y_pred.min())
    high = max(data["y"].max(), y_pred.max())
    plt.plot([low, high], [low, high], linestyle="--", label="y = ŷ")
    plt.xlabel("Фактические значения y")
    plt.ylabel("Предсказанные значения ŷ")
    plt.title("Множественная линейная регрессия")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "multiple_regression.png", dpi=160)
    plt.close()


# ---------------------------------------------------------------------------
# Часть 3. Формирование модельной выборки температур
# ---------------------------------------------------------------------------

def load_annual_temperatures() -> pd.DataFrame:
    """Создаёт воспроизводимую модельную выборку из 30 годовых значений.

 нения с небольшой временной зависимостью.
    """
    print("\nФормирование модельной выборки температур Санкт-Петербурга...")

    years = np.arange(
        SIMULATION_START_YEAR,
        SIMULATION_START_YEAR + TEMPERATURE_POINT_COUNT,
        dtype=int,
    )

    rng = np.random.default_rng(SIMULATION_SEED)

    # Условный плавный тренд от 5.5 °C с ежегодным изменением 0.045 °C.
    trend = 5.5 + 0.045 * (years - years[0])

    innovations = rng.normal(loc=0.0, scale=0.85, size=TEMPERATURE_POINT_COUNT)
    anomalies = np.zeros(TEMPERATURE_POINT_COUNT, dtype=float)
    anomalies[0] = innovations[0]
    for i in range(1, TEMPERATURE_POINT_COUNT):
        anomalies[i] = 0.35 * anomalies[i - 1] + innovations[i]

    temperatures = np.clip(trend + anomalies, 3.0, 9.0)
    temperatures = np.round(temperatures, 1)

    result = pd.DataFrame({
        "year": years,
        "temperature": temperatures,
    })

    result.to_csv(
        OUTPUT_DIR / "spb_annual_temperatures_model.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Сформировано {len(result)} модельных годовых значений "
        f"за {years.min()}–{years.max()} гг."
    )
    print(
        f"Диапазон температур: {temperatures.min():.1f}–"
        f"{temperatures.max():.1f} °C; среднее: {temperatures.mean():.2f} °C."
    )
    print("Модельные наблюдения:")
    print(result.to_string(index=False))
    return result


# ---------------------------------------------------------------------------
# Часть 3. Полиномиальная регрессия и прямой отбор степени
# ---------------------------------------------------------------------------

def make_polynomial_design(z: np.ndarray, degree: int) -> pd.DataFrame:
    """Создаёт матрицу регрессоров: 1, z, z², ..., z^degree."""
    z = np.asarray(z, dtype=float)
    design = {"const": np.ones(len(z))}
    for power in range(1, degree + 1):
        design[f"z^{power}"] = z ** power
    return pd.DataFrame(design)


def forward_polynomial_selection(
    years: np.ndarray,
    temperatures: np.ndarray,
    alpha: float = SIGNIFICANCE_LEVEL,
    max_degree: int = MAX_POLYNOMIAL_DEGREE,
):
    """Последовательно добавляет степени полинома по частному F-тесту.

    Модель степени d сравнивается с принятой моделью степени d-1.
    Степень принимается, если добавление нового члена статистически
    значимо на заданном уровне alpha.
    """
    years = np.asarray(years, dtype=float)
    temperatures = np.asarray(temperatures, dtype=float)

    # Центрирование и масштабирование времени улучшают численную устойчивость.
    year_mean = years.mean()
    year_std = years.std()
    if year_std == 0:
        raise ValueError("Все годы совпадают: полиномиальную регрессию построить нельзя.")
    z = (years - year_mean) / year_std

    current_degree = 0
    current_design = make_polynomial_design(z, current_degree)
    current_model = sm.OLS(temperatures, current_design).fit()
    accepted_models = [(current_degree, current_model)]
    selection_rows = [{
        "degree": 0,
        "RSS": float(np.sum(current_model.resid ** 2)),
        "R2": float(current_model.rsquared),
        "F_statistic": np.nan,
        "p_value": np.nan,
        "decision": "базовая модель",
    }]

    upper_degree = min(max_degree, len(years) - 2)

    for degree in range(1, upper_degree + 1):
        candidate_design = make_polynomial_design(z, degree)
        candidate_model = sm.OLS(temperatures, candidate_design).fit()

        # Частный F-тест сравнивает две вложенные модели на одной выборке.
        f_statistic, p_value, _ = candidate_model.compare_f_test(current_model)
        candidate_rss = float(np.sum(candidate_model.resid ** 2))
        accepted = bool(np.isfinite(p_value) and p_value < alpha)

        selection_rows.append({
            "degree": degree,
            "RSS": candidate_rss,
            "R2": float(candidate_model.rsquared),
            "F_statistic": float(f_statistic),
            "p_value": float(p_value),
            "decision": "принята" if accepted else "не принята; остановка",
        })

        if accepted:
            current_degree = degree
            current_model = candidate_model
            accepted_models.append((degree, candidate_model))
        else:
            # При прямом последовательном отборе останавливаемся,
            # когда очередное добавление не даёт значимого улучшения.
            break

    selection_table = pd.DataFrame(selection_rows)
    return (
        current_degree,
        current_model,
        accepted_models,
        selection_table,
        year_mean,
        year_std,
    )


def polynomial_regression() -> None:
    print("\n" + "=" * 72)
    print("ЧАСТЬ 3. ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ ТЕМПЕРАТУРЫ")
    print("=" * 72)

    temperature_data = load_annual_temperatures()
    years = temperature_data["year"].to_numpy(dtype=float)
    temperatures = temperature_data["temperature"].to_numpy(dtype=float)

    (
        selected_degree,
        selected_model,
        accepted_models,
        selection_table,
        year_mean,
        year_std,
    ) = forward_polynomial_selection(years, temperatures)

    selection_table.to_csv(
        OUTPUT_DIR / "polynomial_selection.csv", index=False
    )

    print("\nРезультаты прямого отбора степени полинома:")
    print(selection_table.round(6).to_string(index=False))
    print(f"\nВыбранная степень полинома: {selected_degree}")
    print(f"R² выбранной модели: {selected_model.rsquared:.6f}")
    print(f"RSS выбранной модели: {np.sum(selected_model.resid ** 2):.6f}")

    # Выводим уравнение в центрированном и масштабированном времени z.
    equation = f"T̂ = {selected_model.params['const']:.5f}"
    for power in range(1, selected_degree + 1):
        coefficient = selected_model.params[f"z^{power}"]
        equation += f" {coefficient:+.5f}·z^{power}"
    print("Уравнение выбранной модели:")
    print(equation)
    print(f"где z = (год - {year_mean:.2f}) / {year_std:.2f}")

    # График фактических температур и всех принятых моделей.
    year_grid = np.linspace(years.min(), years.max(), 700)
    z_grid = (year_grid - year_mean) / year_std

    plt.figure(figsize=(12, 6))
    plt.scatter(
        years,
        temperatures,
        s=18,
        alpha=0.55,
        label="Модельная среднегодовая температура",
    )
    for degree, model in accepted_models:
        prediction = model.predict(make_polynomial_design(z_grid, degree))
        plt.plot(year_grid, prediction, linewidth=1.8, label=f"Степень {degree}")

    plt.xlabel("Год")
    plt.ylabel("Среднегодовая температура, °C")
    plt.title("Полиномиальная регрессия: модельные температуры Санкт-Петербурга")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "temperature_polynomial_models.png", dpi=170)
    plt.close()

    # График изменения R² при последовательном добавлении степеней.
    plt.figure(figsize=(8, 5))
    plt.plot(
        selection_table["degree"],
        selection_table["R2"],
        marker="o",
        label="R²",
    )
    plt.axvline(
        selected_degree,
        linestyle="--",
        label=f"Выбранная степень: {selected_degree}",
    )
    plt.xlabel("Степень полинома")
    plt.ylabel("R²")
    plt.title("Изменение R² при прямом отборе степени полинома")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "polynomial_selection.png", dpi=160)
    plt.close()

    print("\nГрафики и таблицы сохранены в папку:", OUTPUT_DIR.resolve())



def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    multiple_linear_regression()
    polynomial_regression()
    print("\nЛабораторная работа выполнена.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nВо время выполнения возникла ошибка: {error}")
        raise
