from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class SignalMetadata:
    """Метаданные исходного сигнала."""

    source: str

    # Параметры генерации
    expression: str = ""

    interference_enabled: bool = False
    interference_expression: str = ""

    noise_enabled: bool = False
    noise_type: str = ""
    noise_std: float = 0.0
    seed: int | None = None

    # Параметры загрузки из файла
    file_path: str | None = None
    delimiter: str | None = None


@dataclass(eq=False)
class SignalData:
    """Данные исходного сигнала."""

    time: NDArray[np.float64]
    input_signal: NDArray[np.float64]
    dt: float

    clean_signal: NDArray[np.float64] | None = None
    interference: NDArray[np.float64] | None = None
    noise: NDArray[np.float64] | None = None

    metadata: SignalMetadata | None = None
    source_name: str = "Неизвестный источник"

    @property
    def n(self) -> int:
        """Количество отсчётов."""
        return len(self.input_signal)

    @property
    def duration(self) -> float:
        """Длительность записи сигнала, с."""
        return self.n * self.dt

    @property
    def fs(self) -> float:
        """Частота дискретизации, Гц."""
        return 1.0 / self.dt

    @property
    def nyquist(self) -> float:
        """Частота Найквиста, Гц."""
        return self.fs / 2.0


@dataclass(frozen=True)
class GeneratorSettings:
    """Параметры генератора сигналов."""

    dt: float
    n: int

    expression: str

    interference_enabled: bool
    interference_expression: str

    noise_enabled: bool
    noise_type: str
    noise_std: float
    seed: int | None

    @property
    def has_random_noise(self) -> bool:
        """Используется ли случайная реализация шума."""
        return self.noise_enabled and self.noise_std > 0 and self.seed is None


@dataclass(eq=False)
class FilterResult:
    """Результаты фильтрации сигнала."""

    filtered_signal: NDArray[np.float64]

    # Спектр отфильтрованного сигнала
    frequencies: NDArray[np.float64]
    amplitudes: NDArray[np.float64]

    # Показатели эффективности
    metrics: dict[str, float | int | None]

    # Время выполнения фильтрации, с
    processing_time: float
