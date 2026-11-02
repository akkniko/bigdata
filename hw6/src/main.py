"""
Зависимости:
    pip install numpy pandas matplotlib statsmodels requests lxml
"""

from io import StringIO
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

RANDOM_SEED = 42
OUTPUT_DIR = Path("bigdata_lab_results")
TEMPERATURE_URL = "https://www.pogodaiklimat.ru/history/26063.htm"
SIGNIFICANCE_LEVEL = 0.05
MAX_POLYNOMIAL_DEGREE = 8


def multiple_linear_regression() -> None:
    print("\n" + "=" * 72)
    print("ЧАСТЬ 1–2. МНОЖЕСТВЕННАЯ ЛИНЕЙНАЯ РЕГРЕССИЯ")
    print("=" * 72)

    rng = np.random.default_rng(RANDOM_SEED)
    n = 20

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
# Загрузка среднегодовых температур Санкт-Петербурга
# ---------------------------------------------------------------------------

def normalize_column_name(column: object) -> str:
    if isinstance(column, tuple):
        parts = [str(part).strip() for part in column]
        return " ".join(part for part in parts if part and not part.startswith("Unnamed"))
    return str(column).strip()


def to_numeric_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace("\u00a0", "", regex=False)
    cleaned = cleaned.str.replace(",", ".", regex=False)
    cleaned = cleaned.str.replace(r"[^0-9eE+\-.]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def find_year_column(frame: pd.DataFrame) -> tuple[object, pd.Series] | None:
    best_column = None
    best_values = None
    best_count = 0

    for column in frame.columns:
        values = to_numeric_series(frame[column])
        is_year = (
            values.notna()
            & values.between(1700, 2035)
            & (np.abs(values - np.round(values)) < 1e-8)
        )
        count = int(is_year.sum())
        if count > best_count:
            best_column = column
            best_values = values
            best_count = count

    if best_count < 5:
        return None
    return best_column, best_values


def load_annual_temperatures() -> pd.DataFrame:
    print("\nЗагружаю исторические температуры Санкт-Петербурга...")

    response = requests.get(
        TEMPERATURE_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; StudentResearch/1.0)"},
        timeout=30,
    )
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "utf-8"

    tables = pd.read_html(StringIO(response.text))
    candidates = []

    for original_frame in tables:
        frame = original_frame.reset_index()
        year_result = find_year_column(frame)
        if year_result is None:
            continue

        year_column, years = year_result
        other_columns = [column for column in frame.columns if column != year_column]
        if not other_columns:
            continue

        # Предпочитаем явно обозначенный столбец «за год».
        annual_columns = [
            column for column in other_columns
            if "за год" in normalize_column_name(column).lower()
            or "среднегод" in normalize_column_name(column).lower()
        ]

        ordered_columns = annual_columns or [other_columns[-1]]
        for annual_column in ordered_columns:
            temperatures = to_numeric_series(frame[annual_column])
            valid = (
                years.notna()
                & temperatures.notna()
                & years.between(1700, 2035)
                & (np.abs(years - np.round(years)) < 1e-8)
                & temperatures.between(-60, 60)
                & (temperatures != 999.9)
            )
            count = int(valid.sum())
            if count:
                candidates.append((count, years[valid], temperatures[valid]))

    if not candidates:
        raise ValueError(
            "Не удалось найти таблицу с годами и среднегодовой температурой. "
            "Возможно, сайт изменил структуру страницы. Откройте страницу "
            f"{TEMPERATURE_URL} и проверьте названия столбцов."
        )

    # Выбираем таблицу с наибольшим числом корректных годовых наблюдений.
    _, years, temperatures = max(candidates, key=lambda item: item[0])
    result = pd.DataFrame({
        "year": years.astype(int).to_numpy(),
        "temperature": temperatures.astype(float).to_numpy(),
    })

    result = (
        result.groupby("year", as_index=False)["temperature"]
        .mean()
        .sort_values("year")
        .reset_index(drop=True)
    )

    if len(result) < 10:
        raise ValueError(
            f"Получено слишком мало корректных наблюдений: {len(result)}. "
            "Проверьте структуру исходной таблицы."
        )

    result.to_csv(OUTPUT_DIR / "spb_annual_temperatures.csv", index=False)
    print(
        f"Загружено {len(result)} годовых наблюдений: "
        f"{result['year'].min()}–{result['year'].max()} гг."
    )
    print("Пропущенные значения и маркеры 999.9 исключены.")
    print("Первые строки таблицы:")
    print(result.head().to_string(index=False))
    return result


# ---------------------------------------------------------------------------
# 3) Полиномиальная регрессия и прямой отбор степени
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
        label="Фактическая среднегодовая температура",
    )
    for degree, model in accepted_models:
        prediction = model.predict(make_polynomial_design(z_grid, degree))
        plt.plot(year_grid, prediction, linewidth=1.8, label=f"Степень {degree}")

    plt.xlabel("Год")
    plt.ylabel("Среднегодовая температура, °C")
    plt.title("Полиномиальная регрессия среднегодовой температуры Санкт-Петербурга")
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
    except requests.RequestException as error:
        print("\nОшибка загрузки данных с сайта:", error)
        print(
            "Проверьте подключение к интернету или откройте страницу вручную: "
            f"{TEMPERATURE_URL}"
        )
    except Exception as error:
        print(f"\nВо время выполнения возникла ошибка: {error}")
        raise
