#16 presentation

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np

N_SIMULATIONS = 10_000
SAMPLE_SIZE = 100
HUBER_K = 1.44
MAD_NORMALIZATION = 1.482602218505602
SEED = 42


def huber_psi(z, k=HUBER_K):
    """Score function of the Huber location estimator."""
    return np.clip(z, -k, k)


def location_scale(samples):
    """Initial location (median) and robust scale (normalised MAD)."""
    median = np.median(samples, axis=1)
    deviations = np.abs(samples - median[:, None])
    mad = np.median(deviations, axis=1)
    scale = MAD_NORMALIZATION * mad
    scale = np.maximum(scale, np.finfo(float).eps)
    return median, scale


def huber_estimate(samples, k=HUBER_K, iterations=50):
    """Fully iterated Huber M-estimate, solved by vectorised bisection."""
    _, scale = location_scale(samples)
    lower = np.min(samples, axis=1) - k * scale
    upper = np.max(samples, axis=1) + k * scale

    for _ in range(iterations):
        middle = (lower + upper) / 2
        z = (samples - middle[:, None]) / scale[:, None]
        score = np.sum(huber_psi(z, k), axis=1)
        move_right = score > 0
        lower = np.where(move_right, middle, lower)
        upper = np.where(move_right, upper, middle)

    return (lower + upper) / 2


def two_step_estimate(samples, k=HUBER_K):
    """Two Newton steps for Huber's M-equation, starting at the median."""
    estimate, scale = location_scale(samples)

    for _ in range(2):
        z = (samples - estimate[:, None]) / scale[:, None]
        psi_sum = np.sum(huber_psi(z, k), axis=1)
        derivative_sum = np.sum(np.abs(z) < k, axis=1)
        correction = scale * psi_sum / np.maximum(derivative_sum, 1)
        estimate = estimate + correction

    return estimate


def generate_samples(rng, distribution):
    shape = (N_SIMULATIONS, SAMPLE_SIZE)

    if distribution == "N(0, 1)":
        return rng.standard_normal(shape)

    if distribution == "C(0, 1)":
        return rng.standard_cauchy(shape)

    if distribution == "0.9N(0,1) + 0.1C(0,1)":
        samples = rng.standard_normal(shape)
        contaminated = rng.random(shape) < 0.1
        samples[contaminated] = rng.standard_cauchy(np.count_nonzero(contaminated))
        return samples

    raise ValueError(f"Unknown distribution: {distribution}")


def monte_carlo_statistics(estimates):
    return np.mean(estimates), np.var(estimates, ddof=1)


def main():
    rng = np.random.default_rng(SEED)
    distributions = (
        "N(0, 1)",
        "C(0, 1)",
        "0.9N(0,1) + 0.1C(0,1)",
    )

    print(f"Monte Carlo: {N_SIMULATIONS} runs, n={SAMPLE_SIZE}, k={HUBER_K}")
    print(f"{'Распределение':<25} {'Оценка':<18} {'Среднее':>12} {'Дисперсия':>14}")
    print("-" * 73)

    for distribution in distributions:
        samples = generate_samples(rng, distribution)
        median, _ = location_scale(samples)
        estimates = {
            "Среднее": np.mean(samples, axis=1),
            "Медиана": median,
            "Хубер": huber_estimate(samples),
            "Двухэтапная": two_step_estimate(samples),
        }

        for name, values in estimates.items():
            mean_value, variance = monte_carlo_statistics(values)
            print(f"{distribution:<25} {name:<18} {mean_value:>18.12f} {variance:>18.12f}")

        print()


if __name__ == "__main__":
    main()
