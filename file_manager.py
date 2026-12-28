import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

MAX_SAMPLES = 1_000_000


@dataclass
class SignalData:
    """Данные загруженного сигнала."""

    # Массив времени
    time: np.ndarray

    # Отсчёты сигнала
    signal: np.ndarray

    # Интервал дискретизации
    dt: float

    # Путь к исходному файлу
    source_path: str = ""


def validate_dt(dt: float | None) -> float:
    """Проверка интервала дискретизации."""
    if dt is None:
        raise ValueError("Необходимо задать интервал дискретизации.")

    if not np.isfinite(dt):
        raise ValueError("Интервал дискретизации должен быть конечным числом.")

    if not 1e-6 <= dt <= 1:
        raise ValueError(
            "Интервал дискретизации должен находиться в диапазоне от 1 мкс до 1 с."
        )

    return float(dt)


def determine_dt(t: ArrayLike, tolerance: float = 1e-4) -> float:
    """Определение интервала дискретизации по массиву времени."""
    t = np.asarray(t, dtype=np.float64)

    if t.ndim != 1 or t.size < 2:
        raise ValueError("Массив времени должен содержать не менее двух отсчётов.")

    if not np.all(np.isfinite(t)):
        raise ValueError("Массив времени содержит недопустимые значения.")

    # Разности соседних временных отсчётов
    intervals = np.diff(t)

    # Проверка возрастания времени
    if np.any(intervals <= 0):
        raise ValueError("Временные отсчёты должны строго возрастать.")

    # Средний интервал дискретизации
    dt = np.mean(intervals)

    # Максимальное относительное отклонение
    relative_error = np.max(np.abs(intervals - dt)) / dt

    if relative_error > tolerance:
        raise ValueError(
            "Сигнал имеет неравномерную дискретизацию. "
            f"Максимальное отклонение: "
            f"{relative_error * 100:.6f} %."
        )

    # Учитываем погрешности округления на границах допустимого диапазона
    if np.isclose(dt, 1e-6, rtol=1e-10, atol=0):
        dt = 1e-6

    if np.isclose(dt, 1.0, rtol=1e-10, atol=0):
        dt = 1.0

    return validate_dt(dt)


def read_signal_data(
    file_path: str,
    delimiter: str | None = None,
) -> np.ndarray:
    """Построчное чтение числовых данных из файла."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise ValueError("Указанный файл не существует.")

    if file_path.suffix.lower() not in {".csv", ".txt"}:
        raise ValueError("Поддерживаются только файлы CSV и TXT.")

    encodings = ("utf-8-sig", "cp1251")

    for encoding in encodings:
        rows = []
        n_columns = None

        try:
            with file_path.open("r", encoding=encoding) as file:
                for line in file:
                    line = line.strip()

                    # Пропускаем пустые строки и комментарии
                    if not line or line.startswith("#"):
                        continue

                    # Используем только первые два столбца
                    parts = split_line(line, delimiter)[:2]

                    # Преобразуем значения в числа
                    try:
                        values = [parse_number(part) for part in parts]

                    except ValueError:
                        # Пропускаем заголовки и нечисловые строки
                        continue

                    # Определяем количество столбцов по первой числовой строке
                    if n_columns is None:
                        n_columns = len(values)

                    # Пропускаем строки с другим количеством столбцов
                    if len(values) != n_columns:
                        continue

                    rows.append(values)

                    # Прекращаем чтение при достижении ограничения
                    if len(rows) >= MAX_SAMPLES:
                        break

        except UnicodeDecodeError:
            continue

        except OSError as error:
            raise ValueError(
                f"Не удалось прочитать файл: {error}"
            ) from error

        if len(rows) < 2:
            raise ValueError(
                "Файл должен содержать не менее двух отсчётов."
            )

        data = np.asarray(rows, dtype=np.float64)

        if not np.all(np.isfinite(data)):
            raise ValueError(
                "Файл содержит NaN, бесконечность "
                "или другие недопустимые значения."
            )

        return data

    raise ValueError("Не удалось определить кодировку файла.")


def parse_number(value: str) -> float:
    """Преобразование текстового значения в число."""

    return float(value.strip().replace(",", "."))


def split_line(line: str, delimiter: str | None = None) -> list[str]:
    """Разделение строки на отдельные значения."""

    line = line.strip()

    if delimiter is not None:
        if delimiter.isspace():
            return line.split()

        return line.split(delimiter)

    return re.split(r"[,;\s]+", line)


def load_signal(
    file_path: str,
    dt: float | None = None,
    delimiter: str | None = None,
) -> SignalData:
    """Загрузка дискретного сигнала из файла."""

    # Чтение числовых данных из файла
    data = read_signal_data(file_path, delimiter)

    # Файл содержит только отсчёты сигнала
    if data.shape[1] == 1:
        dt = validate_dt(dt)

        signal = data[:, 0].copy()
        t = np.arange(signal.size, dtype=np.float64) * dt

    # Файл содержит время и отсчёты сигнала
    else:
        t = data[:, 0].copy()
        signal = data[:, 1].copy()

        detected_dt = determine_dt(t)

        # Проверяем соответствие заданного интервала
        # дискретизации данным файла
        if dt is not None:
            dt = validate_dt(dt)

            if not np.isclose(dt, detected_dt, rtol=1e-4, atol=0):
                raise ValueError(
                    "Заданный интервал дискретизации "
                    "не соответствует данным файла."
                )

        dt = detected_dt

    return SignalData(
        time=t,
        signal=signal,
        dt=dt,
        source_path=str(file_path),
    )