import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from numpy.typing import ArrayLike

from filter_design import ButterworthFilter
from models import FilterResult, SignalData, SignalMetadata


def create_experiment_directory(base_directory: str, now: datetime) -> Path:
    base_directory = Path(base_directory)
    base_directory.mkdir(parents=True, exist_ok=True)
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    folder_name = f"experiment_{timestamp}"

    counter = 1

    while True:
        if counter == 1:
            directory = base_directory / folder_name

        else:
            directory = base_directory / f"{folder_name}_{counter}"

        try:
            directory.mkdir(exist_ok=False)
            return directory

        except FileExistsError:
            counter += 1


def save_csv(
    file_path: str | Path,
    data: ArrayLike,
    headers: list[str] | tuple[str, ...],
) -> None:
    data = np.asarray(data)

    if data.ndim != 2:
        raise ValueError("Сохраняемые данные должны быть двумерным массивом.")

    if data.shape[1] != len(headers):
        raise ValueError("Количество заголовков не совпадает с количеством столбцов.")

    np.savetxt(
        file_path,
        data,
        delimiter=",",
        header=",".join(headers),
        comments="",
        fmt="%.17g",
        encoding="utf-8",
    )


def save_signals(
    directory: Path,
    t: ArrayLike,
    input_signal: ArrayLike,
    filtered_signal: ArrayLike,
    clean_signal: ArrayLike | None = None,
    interference: ArrayLike | None = None,
    noise: ArrayLike | None = None,
) -> None:
    columns = [t, input_signal, filtered_signal]
    headers = ["time_s", "input_signal", "filtered_signal"]

    if clean_signal is not None:
        columns.append(clean_signal)
        headers.append("clean_signal")

    if interference is not None:
        columns.append(interference)
        headers.append("interference")

    if noise is not None:
        columns.append(noise)
        headers.append("noise")

    data = np.column_stack(columns)

    save_csv(directory / "signals.csv", data, headers)


def save_spectra(
    directory: Path,
    frequencies: ArrayLike,
    amplitude_before: ArrayLike,
    amplitude_after: ArrayLike,
) -> None:
    data = np.column_stack([frequencies, amplitude_before, amplitude_after])
    headers = ["frequency_hz", "amplitude_before", "amplitude_after"]
    save_csv(directory / "spectra.csv", data, headers)


def save_coefficients(directory: Path, sos: np.ndarray) -> None:
    section_numbers = np.arange(1, len(sos) + 1)
    data = np.column_stack([section_numbers, sos])
    headers = ["section", "b0", "b1", "b2", "a0", "a1", "a2"]
    save_csv(directory / "coefficients.csv", data, headers)


def save_frequency_response(
    directory: Path,
    butterworth: ButterworthFilter,
    point_count: int = 10001,
) -> None:
    frequencies = np.linspace(0, butterworth.params.f_nyquist, point_count)
    response = butterworth.frequency_response(frequencies)
    amplitude = np.abs(response)
    amplitude_db = 20 * np.log10(np.maximum(amplitude, 1e-300))
    phase = np.rad2deg(np.unwrap(np.angle(response)))

    # В точке нулевой амплитуды фаза не определена
    phase[amplitude == 0] = np.nan

    theoretical_amplitude = butterworth.theoretical_response(frequencies)

    data = np.column_stack(
        [frequencies, amplitude, amplitude_db, phase, theoretical_amplitude]
    )

    headers = [
        "frequency_hz",
        "amplitude",
        "amplitude_db",
        "phase_deg",
        "theoretical_amplitude",
    ]

    save_csv(directory / "frequency_response.csv", data, headers)


def save_frequency_analysis(directory: Path, frequency_analysis: Iterable) -> None:
    headers = [
        "requested_frequency",
        "actual_frequency",
        "amplitude_before",
        "amplitude_after",
        "attenuation_db",
        "theoretical_attenuation_db",
    ]

    file_path = directory / "frequency_analysis.csv"

    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()

        for result in frequency_analysis:
            row = {key: result.get(key) for key in headers}
            writer.writerow(row)


def collect_metrics(
    metrics: dict[str, Any],
    processing_time: float,
    dt: float,
    sample_count: int,
) -> dict[str, Any]:
    result = dict(metrics)
    result["processing_time_s"] = processing_time
    result["fft_resolution_hz"] = 1 / (sample_count * dt)
    result["sample_count"] = sample_count

    return result


def format_value(value: float | int | None, unit: str = "") -> str:
    if value is None:
        return "Не определено"

    if np.isnan(value):
        return "Не определено"

    if np.isposinf(value):
        return f"+∞ {unit}".strip()

    if np.isneginf(value):
        return f"−∞ {unit}".strip()

    return f"{value:.10g} {unit}".strip()


def save_report(
    directory: Path,
    now: datetime,
    butterworth: ButterworthFilter,
    signal_metadata: SignalMetadata | None,
    metrics: dict[str, Any],
    frequency_analysis: list,
) -> None:
    params = butterworth.params

    lines = [
        "ОТЧЁТ О ФИЛЬТРАЦИИ СИГНАЛА",
        "Низкочастотный фильтр Баттеруорта",
        "",
        "Дата и время: " + now.strftime("%d.%m.%Y %H:%M:%S"),
        "",
        "1. ПАРАМЕТРЫ ДИСКРЕТИЗАЦИИ",
        f"Интервал дискретизации: {params.dt:.10g} с",
        f"Частота дискретизации: {params.fs:.10g} Гц",
        f"Частота Найквиста: {params.f_nyquist:.10g} Гц",
        f"Количество отсчётов: {metrics['sample_count']}",
        "",
        "2. ЗАДАННЫЕ ПАРАМЕТРЫ ФИЛЬТРА",
        f"Ширина полосы пропускания по уровню 0.5: {params.f_half:.10g} Гц",
        f"Ширина переходной зоны: {params.transition_width:.10g} Гц",
        "",
        "3. РАССЧИТАННЫЕ ПАРАМЕТРЫ ФИЛЬТРА",
        f"Порядок фильтра: {butterworth.order}",
        f"Количество каскадных звеньев: {len(butterworth.sos)}",
        f"Аналоговая частота среза: {butterworth.omega_c:.10g} рад/с",
        f"Частота среза по уровню 0.7071: {butterworth.fc:.10g} Гц",
        f"Частота по уровню 0.9: {butterworth.f_09:.10g} Гц",
        f"Частота по уровню 0.1: {butterworth.f_01:.10g} Гц",
        f"Фактическая ширина переходной зоны: "
        f"{butterworth.actual_transition_width:.10g} Гц",
        f"Максимальный модуль полюса: {butterworth.max_pole_radius():.10g}",
        "Устойчивость: Фильтр "
        + ("устойчив" if butterworth.is_stable() else "неустойчив"),
        "",
        "4. ИСТОЧНИК СИГНАЛА",
    ]

    # Информация об источнике сигнала
    if signal_metadata is None:
        lines.append("Источник не указан")

    elif signal_metadata.source == "generator":
        lines.extend(
            [
                "Источник: генератор сигналов",
                f"Полезный сигнал: {signal_metadata.expression}",
            ]
        )

        # Гармоническая помеха
        if signal_metadata.interference_enabled:
            lines.append(
                "Гармоническая помеха: " f"{signal_metadata.interference_expression}"
            )
        else:
            lines.append("Гармоническая помеха: отсутствует")

        # Случайный шум
        if signal_metadata.noise_enabled:
            noise_types = {
                "gaussian": "Гауссовский",
                "uniform": "Равномерный",
            }

            noise_type = noise_types.get(
                signal_metadata.noise_type,
                signal_metadata.noise_type,
            )

            seed = (
                signal_metadata.seed if signal_metadata.seed is not None else "Не задан"
            )

            lines.extend(
                [
                    f"Случайный шум: {noise_type}",
                    f"СКО шума: {signal_metadata.noise_std}",
                    f"Seed: {seed}",
                ]
            )
        else:
            lines.append("Случайный шум: отсутствует")

    elif signal_metadata.source == "file":
        lines.extend(
            [
                "Источник: файл",
                f"Путь к файлу: {signal_metadata.file_path}",
            ]
        )

    else:
        lines.append("Источник не указан")

    # Показатели эффективности
    lines.extend(["", "5. ПОКАЗАТЕЛИ ЭФФЕКТИВНОСТИ"])

    metric_names = [
        ("Мощность исходного сигнала", "power_before", ""),
        ("Мощность отфильтрованного сигнала", "power_after", ""),
        ("RMS исходного сигнала", "rms_before", ""),
        ("RMS отфильтрованного сигнала", "rms_after", ""),
        ("Снижение общей мощности", "power_reduction", "%"),
        ("SNR до фильтрации", "snr_before", "дБ"),
        ("SNR после фильтрации", "snr_after", "дБ"),
        ("Улучшение SNR", "snr_improvement", "дБ"),
        ("Мощность помех до фильтрации", "noise_power_before", ""),
        ("Мощность помех после фильтрации", "noise_power_after", ""),
        ("Подавление мощности помех", "noise_reduction", "%"),
        ("Время фильтрации", "processing_time_s", "с"),
        ("Частотное разрешение БПФ", "fft_resolution_hz", "Гц"),
    ]

    for name, key, unit in metric_names:
        value = format_value(metrics.get(key), unit)
        lines.append(f"{name}: {value}")

    # Анализ частот
    lines.extend(["", "6. АНАЛИЗ ЧАСТОТНЫХ СОСТАВЛЯЮЩИХ"])

    if not frequency_analysis:
        lines.append("Анализ отдельных частот не проводился.")

    else:
        for result in frequency_analysis:
            lines.extend(
                [
                    "",
                    "Заданная частота: "
                    + format_value(result["requested_frequency"], "Гц"),
                    "Частота отсчёта БПФ: "
                    + format_value(result["actual_frequency"], "Гц"),
                    "Амплитуда до фильтрации: "
                    + format_value(result["amplitude_before"]),
                    "Амплитуда после фильтрации: "
                    + format_value(result["amplitude_after"]),
                    "Экспериментальное ослабление: "
                    + format_value(result["attenuation_db"], "дБ"),
                    "Теоретическое ослабление: "
                    + format_value(result["theoretical_attenuation_db"], "дБ"),
                ]
            )

    # Проверка выполнения требований
    lines.extend(["", "7. ПРОВЕРКА ПАРАМЕТРОВ ФИЛЬТРА"])
    half_amplitude = abs(butterworth.frequency_response([params.f_half])[0])
    half_level_ok = np.isclose(half_amplitude, 0.5, rtol=1e-6, atol=1e-9)

    transition_ok = butterworth.actual_transition_width <= params.transition_width * (
        1 + 1e-10
    )

    stability_ok = butterworth.is_stable()

    lines.extend(
        [
            f"Амплитуда на границе полосы: {half_amplitude:.10g}",
            "Соответствие уровню 0.5: " + ("Да" if half_level_ok else "Нет"),
            "Соответствие ширине переходной зоны: "
            + ("Да" if transition_ok else "Нет"),
            "Выполнение условия устойчивости: " + ("Да" if stability_ok else "Нет"),
        ]
    )

    file_path = directory / "report.txt"
    file_path.write_text("\n".join(lines), encoding="utf-8")


def save_figures(directory: Path, figures: dict, dpi: int = 300) -> None:
    for filename, figure in figures.items():
        if figure is None:
            continue

        figure.savefig(
            directory / filename, dpi=dpi, bbox_inches="tight", facecolor="white"
        )


def save_experiment(
    base_directory: str,
    butterworth: ButterworthFilter | None,
    signal: SignalData | None,
    result: FilterResult | None,
    amplitude_before: np.ndarray | None,
    frequency_analysis: list,
    figures: dict | None = None,
) -> Path:
    """Сохранение результатов эксперимента."""

    # Проверка наличия данных
    if butterworth is None:
        raise ValueError("Фильтр не рассчитан.")

    if signal is None:
        raise ValueError("Исходный сигнал не задан.")

    if result is None:
        raise ValueError("Фильтрация не выполнена.")

    if amplitude_before is None:
        raise ValueError("Спектр исходного сигнала не рассчитан.")

    # Проверка совместимости сигнала и фильтра
    if not np.isclose(
        signal.dt,
        butterworth.params.dt,
        rtol=1e-10,
        atol=0,
    ):
        raise ValueError("Интервалы дискретизации сигнала и фильтра " "не совпадают.")

    now = datetime.now()

    # Создание папки эксперимента
    directory = create_experiment_directory(
        base_directory,
        now,
    )

    # Сохранение сигналов
    save_signals(
        directory=directory,
        t=signal.time,
        input_signal=signal.input_signal,
        filtered_signal=result.filtered_signal,
        clean_signal=signal.clean_signal,
        interference=signal.interference,
        noise=signal.noise,
    )

    # Сохранение спектров
    save_spectra(
        directory=directory,
        frequencies=result.frequencies,
        amplitude_before=amplitude_before,
        amplitude_after=result.amplitudes,
    )

    # Сохранение коэффициентов фильтра
    save_coefficients(
        directory,
        butterworth.sos,
    )

    # Сохранение частотных характеристик
    save_frequency_response(
        directory,
        butterworth,
    )

    # Сохранение анализа частот
    save_frequency_analysis(
        directory,
        frequency_analysis,
    )

    # Формирование показателей эффективности
    metrics_data = collect_metrics(
        metrics=result.metrics,
        processing_time=result.processing_time,
        dt=signal.dt,
        sample_count=signal.n,
    )

    # Формирование текстового отчёта
    save_report(
        directory=directory,
        now=now,
        butterworth=butterworth,
        signal_metadata=signal.metadata,
        metrics=metrics_data,
        frequency_analysis=frequency_analysis,
    )

    # Сохранение графиков
    if figures is not None:
        save_figures(directory, figures)

    return directory
