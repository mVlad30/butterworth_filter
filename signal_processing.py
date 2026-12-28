import numpy as np
from numpy.typing import ArrayLike


def filter_section(signal: ArrayLike, coefficients: ArrayLike) -> np.ndarray:
    """Рекурсивная фильтрация сигнала одним каскадным звеном."""

    signal = np.asarray(signal, dtype=np.float64)
    coefficients = np.asarray(coefficients, dtype=np.float64)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Сигнал должен быть непустым одномерным массивом.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Сигнал содержит недопустимые значения.")

    if coefficients.shape != (6,):
        raise ValueError("Звено должно содержать 6 коэффициентов.")

    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Коэффициенты должны быть конечными числами.")

    b0, b1, b2, a0, a1, a2 = coefficients

    if a0 == 0:
        raise ValueError("Коэффициент a0 не может быть равен нулю.")

    # Нормализация коэффициентов
    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    # Массив выходного сигнала
    output = np.zeros_like(signal)

    # Начальные условия
    x1, x2 = 0.0, 0.0
    y1, y2 = 0.0, 0.0

    # Последовательная обработка отсчётов
    for n in range(len(signal)):
        x0 = signal[n]

        # Разностное уравнение
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        output[n] = y0

        # Обновление предыдущих входов
        x2, x1 = x1, x0

        # Обновление предыдущих выходов
        y2, y1 = y1, y0

    if not np.all(np.isfinite(output)):
        raise ValueError("При фильтрации возникла численная ошибка.")

    return output


def filter_sos(signal: ArrayLike, sos: ArrayLike) -> np.ndarray:
    """Рекурсивная фильтрация сигнала каскадом звеньев первого и второго порядка."""

    signal = np.asarray(signal, dtype=np.float64)
    sos = np.asarray(sos, dtype=np.float64)

    if sos.ndim != 2 or sos.shape[1] != 6 or sos.shape[0] == 0:
        raise ValueError("Матрица SOS должна иметь размер M x 6.")

    # Копируем исходный сигнал
    output = signal.copy()

    # Последовательное применение звеньев
    for section in sos:
        output = filter_section(output, section)

    return output


def amplitude_spectrum(signal: ArrayLike, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Расчёт одностороннего амплитудного спектра."""

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1 or signal.size < 2:
        raise ValueError("Сигнал должен содержать не менее двух отсчётов.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Сигнал содержит недопустимые значения.")

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Интервал дискретизации должен быть положительным.")

    # Количество отсчётов
    n = len(signal)

    # Быстрое преобразование Фурье
    spectrum = np.fft.rfft(signal)

    # Частотная сетка
    frequencies = np.fft.rfftfreq(n, d=dt)

    # Нормализация амплитуд
    amplitude = np.abs(spectrum) / n

    # Переход к одностороннему спектру
    if n % 2 == 0:
        amplitude[1:-1] *= 2
    else:
        amplitude[1:] *= 2

    return frequencies, amplitude


def signal_power(signal: ArrayLike) -> float:
    """Расчёт средней мощности сигнала."""

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Сигнал должен быть непустым одномерным массивом.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Сигнал содержит недопустимые значения.")

    return np.mean(signal**2)


def calculate_snr(signal: ArrayLike, noise: ArrayLike) -> float:
    """Расчёт отношения сигнал/шум в децибелах."""

    power_signal = signal_power(signal)
    power_noise = signal_power(noise)

    if power_signal == 0 and power_noise == 0:
        return np.nan

    if power_noise == 0:
        return np.inf

    if power_signal == 0:
        return -np.inf

    return 10 * np.log10(power_signal / power_noise)


def calculate_filter_metrics(
    input_signal: ArrayLike,
    filtered_signal: ArrayLike,
    sos: ArrayLike,
    clean_signal: ArrayLike | None = None,
) -> dict:

    input_signal = np.asarray(input_signal, dtype=np.float64)
    filtered_signal = np.asarray(filtered_signal, dtype=np.float64)

    if input_signal.shape != filtered_signal.shape:
        raise ValueError(
            "Размеры исходного и отфильтрованного сигналов должны совпадать."
        )

    # Мощности сигналов
    power_before = signal_power(input_signal)
    power_after = signal_power(filtered_signal)

    # Среднеквадратические значения
    rms_before = np.sqrt(power_before)
    rms_after = np.sqrt(power_after)

    # Изменение общей мощности
    if power_before > 0:
        power_reduction = (1 - power_after / power_before) * 100
    else:
        power_reduction = None

    metrics = {
        "sample_count": len(input_signal),
        "power_before": power_before,
        "power_after": power_after,
        "rms_before": rms_before,
        "rms_after": rms_after,
        "power_reduction": power_reduction,
        "snr_before": None,
        "snr_after": None,
        "snr_improvement": None,
        "noise_power_before": None,
        "noise_power_after": None,
        "noise_reduction": None,
    }

    # Если полезный сигнал неизвестен, расчёт SNR невозможен
    if clean_signal is None:
        return metrics

    clean_signal = np.asarray(clean_signal, dtype=np.float64)

    if clean_signal.shape != input_signal.shape:
        raise ValueError(
            "Размер полезного сигнала не совпадает с размером исходного сигнала."
        )

    # Помеха и шум до фильтрации
    input_noise = input_signal - clean_signal

    # Фильтрация полезного сигнала
    filtered_clean = filter_sos(clean_signal, sos)

    # Помеха и шум после фильтрации
    output_noise = filtered_signal - filtered_clean

    # Мощности помех
    noise_power_before = signal_power(input_noise)
    noise_power_after = signal_power(output_noise)

    # Отношение сигнал/шум
    snr_before = calculate_snr(clean_signal, input_noise)
    snr_after = calculate_snr(filtered_clean, output_noise)

    if np.isfinite(snr_before) and np.isfinite(snr_after):
        snr_improvement = snr_after - snr_before
    else:
        snr_improvement = None

    # Степень подавления мощности помех
    if noise_power_before > 0:
        noise_reduction = (1 - noise_power_after / noise_power_before) * 100
    else:
        noise_reduction = None

    metrics.update(
        {
            "snr_before": snr_before,
            "snr_after": snr_after,
            "snr_improvement": snr_improvement,
            "noise_power_before": noise_power_before,
            "noise_power_after": noise_power_after,
            "noise_reduction": noise_reduction,
        }
    )

    return metrics


def analyze_frequency_component(
    frequencies: ArrayLike,
    amplitude_before: ArrayLike,
    amplitude_after: ArrayLike,
    target_frequency: float,
) -> dict:

    frequencies = np.asarray(frequencies)
    amplitude_before = np.asarray(amplitude_before)
    amplitude_after = np.asarray(amplitude_after)

    if (
        frequencies.ndim != 1
        or frequencies.size == 0
        or frequencies.shape != amplitude_before.shape
        or frequencies.shape != amplitude_after.shape
    ):
        raise ValueError("Некорректные размеры массивов спектра.")

    if not np.isfinite(target_frequency):
        raise ValueError("Частота должна быть конечным числом.")

    if not 0 <= target_frequency <= frequencies[-1]:
        raise ValueError("Частота находится вне диапазона БПФ.")

    # Поиск ближайшего отсчёта спектра
    index = np.argmin(np.abs(frequencies - target_frequency))
    actual_frequency = frequencies[index]

    before = amplitude_before[index]
    after = amplitude_after[index]

    # Расчёт ослабления
    if before == 0 and after == 0:
        attenuation_db = None
    elif after == 0:
        attenuation_db = np.inf
    elif before == 0:
        attenuation_db = -np.inf
    else:
        attenuation_db = 20 * (np.log10(before) - np.log10(after))

    return {
        "requested_frequency": target_frequency,
        "actual_frequency": actual_frequency,
        "amplitude_before": before,
        "amplitude_after": after,
        "attenuation_db": attenuation_db,
    }
