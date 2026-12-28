import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class FilterParameters:
    # Интервал дискретизации, с
    dt: float

    # Ширина полосы пропускания по уровню 0.5, Гц
    f_half: float

    # Ширина переходной зоны, Гц
    transition_width: float

    def __post_init__(self):
        self.validate()

    @property
    def fs(self) -> float:
        """Частота дискретизации, Гц."""
        return 1 / self.dt

    @property
    def f_nyquist(self) -> float:
        """Частота Найквиста, Гц."""
        return self.fs / 2

    @property
    def relative_transition_width(self) -> float:
        """Относительная ширина переходной зоны."""
        return self.transition_width / self.f_half

    def validate(self) -> None:
        """Проверка допустимости параметров."""
        values = (self.dt, self.f_half, self.transition_width)

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Параметры должны быть конечными числами.")

        if not 1e-6 <= self.dt <= 1:
            raise ValueError(
                "Интервал дискретизации должен "
                "находиться в диапазоне от 1 мкс до 1 с."
            )

        if not 0 < self.f_half <= 0.7 * self.f_nyquist:
            raise ValueError(
                "Ширина полосы пропускания должна "
                "быть больше нуля и не превышать "
                "0.7 частоты Найквиста."
            )

        ratio = self.relative_transition_width

        if (ratio < 0.01 and not math.isclose(ratio, 0.01)) or (
            ratio > 0.2 and not math.isclose(ratio, 0.2)
        ):
            raise ValueError(
                "Ширина переходной зоны должна "
                "составлять от 1% до 20% "
                "ширины полосы пропускания."
            )


class ButterworthFilter:
    def __init__(self, params: FilterParameters) -> None:
        self.params = params

        # Порядок фильтра
        self.order = None

        # Аналоговая частота среза, рад/с
        self.omega_c = None

        # Цифровая частота среза, Гц
        self.fc = None

        # Частоты на уровнях 0.1 и 0.9
        self.f_01 = None
        self.f_09 = None

        # Фактическая ширина переходной зоны
        self.actual_transition_width = None

        # Полюса аналогового фильтра
        self.analog_poles = None

        # Полюса цифрового фильтра
        self.digital_poles = None

        # Нули цифрового фильтра
        self.digital_zeros = None

        # Матрица коэффициентов каскадных звеньев
        self.sos = None

    def digital_to_analog_frequency(self, f):
        """Преобразование цифровой частоты (Гц)
        в аналоговую угловую частоту (рад/с)."""
        return 2 * self.params.fs * np.tan(np.pi * f / self.params.fs)

    def analog_to_digital_frequency(self, omega):
        """Преобразование аналоговой угловой частоты (рад/с)
        в цифровую частоту (Гц)."""
        return self.params.fs / np.pi * np.arctan(omega / (2 * self.params.fs))

    def calculate_cutoff(self, order: int) -> float:
        """Расчёт аналоговой частоты среза."""
        omega_half = self.digital_to_analog_frequency(self.params.f_half)

        return omega_half / 3 ** (1 / (2 * order))

    def frequency_at_level(self, level: float, order: int, omega_c: float) -> float:
        """Расчёт частоты для заданного уровня АЧХ."""
        omega = omega_c * (1 / level**2 - 1) ** (1 / (2 * order))

        return self.analog_to_digital_frequency(omega)

    def calculate_order(self) -> int:
        """Определение минимального порядка фильтра."""
        order = 1

        while True:
            omega_c = self.calculate_cutoff(order)
            f_01 = self.frequency_at_level(0.1, order, omega_c)
            f_09 = self.frequency_at_level(0.9, order, omega_c)
            width = f_01 - f_09

            if width <= self.params.transition_width:
                self.order = order
                self.omega_c = omega_c

                self.fc = self.analog_to_digital_frequency(omega_c)
                self.f_01 = f_01
                self.f_09 = f_09

                self.actual_transition_width = width

                return order

            order += 1

    def theoretical_response(self, frequencies: ArrayLike):
        """Расчёт теоретической АЧХ цифрового фильтра."""
        if self.order is None:
            self.calculate_order()

        frequencies = np.asarray(frequencies, dtype=float)

        omega = self.digital_to_analog_frequency(frequencies)

        with np.errstate(over="ignore"):
            amplitude = 1 / np.sqrt(1 + (omega / self.omega_c) ** (2 * self.order))

        return amplitude

    def calculate_analog_poles(self):
        """Расчёт полюсов аналогового фильтра."""
        if self.order is None:
            self.calculate_order()

        k = np.arange(self.order)

        angles = np.pi * (2 * k + self.order + 1) / (2 * self.order)

        self.analog_poles = self.omega_c * np.exp(1j * angles)

        return self.analog_poles

    def calculate_digital_poles(self):
        """Расчёт полюсов и нулей цифрового фильтра."""
        if self.analog_poles is None:
            self.calculate_analog_poles()

        fs2 = 2 * self.params.fs

        self.digital_poles = (fs2 + self.analog_poles) / (fs2 - self.analog_poles)

        self.digital_zeros = np.full(self.order, -1.0)

        return self.digital_poles

    def is_stable(self) -> bool:
        """Проверка устойчивости цифрового фильтра."""
        if self.digital_poles is None:
            self.calculate_digital_poles()

        return bool(np.all(np.abs(self.digital_poles) < 1))

    def max_pole_radius(self) -> float:
        """Максимальный модуль цифровых полюсов."""
        if self.digital_poles is None:
            self.calculate_digital_poles()

        return np.max(np.abs(self.digital_poles))

    def calculate_sos(self):
        """Расчёт коэффициентов каскадных звеньев."""
        if self.digital_poles is None:
            self.calculate_digital_poles()

        if not self.is_stable():
            raise ValueError("Цифровой фильтр неустойчив.")

        sections = []

        # Звено первого порядка для фильтра нечётного порядка
        if self.order % 2 == 1:
            pole = self.digital_poles[self.order // 2].real
            gain = (1 - pole) / 2

            #                 b0    b1   b2   a0     a1    a2
            sections.append([gain, gain, 0.0, 1.0, -pole, 0.0])

        # Полюса верхней полуплоскости:
        # по одному из каждой сопряжённой пары
        complex_poles = self.digital_poles[: self.order // 2]

        # Сортировка по возрастанию модуля
        complex_poles = sorted(complex_poles, key=abs)

        # Звенья второго порядка
        for pole in complex_poles:
            a0 = 1.0
            a1 = -2 * pole.real
            a2 = abs(pole) ** 2

            gain = abs(1 - pole) ** 2 / 4

            b0 = gain
            b1 = 2 * gain
            b2 = gain

            sections.append([b0, b1, b2, a0, a1, a2])

        self.sos = np.array(sections, dtype=np.float64)

        return self.sos

    def design(self):
        """Полный расчёт цифрового фильтра."""
        self.calculate_order()
        self.calculate_analog_poles()
        self.calculate_digital_poles()
        self.calculate_sos()

        return self.sos

    def frequency_response(self, frequencies: ArrayLike):
        """Расчёт комплексной частотной характеристики
        по коэффициентам каскадных звеньев."""

        if self.sos is None:
            self.design()

        frequencies = np.asarray(frequencies, dtype=float)

        omega = 2 * np.pi * frequencies / self.params.fs

        z_inv = np.exp(-1j * omega)
        z_inv2 = z_inv**2

        response = np.ones_like(frequencies, dtype=np.complex128)

        for section in self.sos:
            b0, b1, b2, a0, a1, a2 = section
            numerator = b0 + b1 * z_inv + b2 * z_inv2
            denominator = a0 + a1 * z_inv + a2 * z_inv2
            response *= numerator / denominator

        return response
