import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from models import GeneratorSettings, SignalData, SignalMetadata
from signal_generator import create_time_array, generate_expression, generate_noise
from ui_utils import create_scrollable_frame, parse_number, set_button_enabled


class SignalGeneratorDialog:
    def __init__(self, parent, dt=0.001):
        self.figure = None
        self.axes = None
        self.canvas = None
        self.preview_button = None

        self.preview_data: SignalData | None = None
        self.preview_settings: GeneratorSettings | None = None
        self.result: SignalData | None = None

        self.parent = parent

        # Создание дочернего окна
        self.window = tk.Toplevel(parent)

        self.window.title("Генератор сигналов")
        self.window.geometry("1050x720")
        self.window.minsize(850, 600)
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)

        self.window.bind("<Return>", self.apply)
        self.window.bind("<Escape>", self.cancel)

        # Параметры дискретизации
        self.dt_var = tk.StringVar(value=str(dt))
        self.n_var = tk.StringVar(value="2000")

        # Полезный сигнал
        self.expression_var = tk.StringVar(value="sin(2*pi*10*t)+0.5*sin(2*pi*30*t)")

        # Гармоническая помеха
        self.interference_enabled = tk.BooleanVar(value=True)
        self.interference_var = tk.StringVar(value="0.7*sin(2*pi*200*t)")

        # Случайный шум
        self.noise_enabled = tk.BooleanVar(value=True)

        self.noise_types = {
            "Гауссовский": "gaussian",
            "Равномерный": "uniform",
        }

        self.noise_type_var = tk.StringVar(value="Гауссовский")
        self.noise_std_var = tk.StringVar(value="0.2")
        self.seed_var = tk.StringVar(value="0")

        # Расчётные параметры дискретизации
        self.sampling_vars = {
            "duration": tk.StringVar(value="—"),
            "fs": tk.StringVar(value="—"),
            "nyquist": tk.StringVar(value="—"),
        }

        self.create_interface()
        self.update_sampling_info()
        self.preview()

        # Блокировка родительского окна
        self.window.grab_set()

        # Отслеживание изменений параметров
        for variable in (self.dt_var, self.n_var):
            variable.trace_add("write", self.update_sampling_info)

        # Отслеживание параметров генерации
        for variable in (
            self.dt_var,
            self.n_var,
            self.expression_var,
            self.interference_enabled,
            self.interference_var,
            self.noise_enabled,
            self.noise_type_var,
            self.noise_std_var,
            self.seed_var,
        ):
            variable.trace_add(
                "write",
                self.update_button_states,
            )

        self.update_button_states()

    def create_interface(self):
        # Настройка компоновки окна
        self.window.columnconfigure(0, weight=1)
        self.window.rowconfigure(0, weight=1)
        self.window.rowconfigure(1, weight=0)

        # Основная область окна
        main_frame = ttk.Frame(self.window, padding=10)
        main_frame.grid(row=0, column=0, sticky="nsew")
        main_frame.columnconfigure(0, weight=0)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

        # Левая прокручиваемая панель параметров
        controls_container, controls = create_scrollable_frame(main_frame, width=350)
        controls_container.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        # Правая панель графиков
        plots = ttk.Frame(main_frame)
        plots.grid(row=0, column=1, sticky="nsew")

        # Создание элементов управления
        self.create_sampling_panel(controls)
        self.create_expression_panel(controls)
        self.create_interference_panel(controls)
        self.create_noise_panel(controls)

        # Графики предварительного просмотра
        self.create_plots(plots)

        # Нижняя панель кнопок
        buttons = ttk.Frame(self.window, padding=(10, 0, 10, 10))
        buttons.grid(row=1, column=0, sticky="ew")

        ttk.Separator(buttons, orient="horizontal").pack(fill="x", pady=(0, 5))

        self.preview_button = ttk.Button(
            buttons, text="Предварительный просмотр", command=self.preview
        )

        self.preview_button.pack(side="left", padx=5)

        ttk.Button(buttons, text="Отмена", command=self.cancel).pack(
            side="right", padx=5
        )

        ttk.Button(
            buttons, text="Применить сигнал", command=self.apply, style="Accent.TButton"
        ).pack(side="right", padx=5)

    def is_preview_current(self, settings: GeneratorSettings) -> bool:
        """Проверка актуальности предварительного просмотра."""

        return self.preview_data is not None and self.preview_settings == settings

    def update_button_states(self, *args) -> None:
        """Обновление состояния интерфейса генератора."""

        try:
            settings = self.get_settings()

        except ValueError:
            set_button_enabled(self.preview_button, True)
            return

        preview_current = self.is_preview_current(settings)

        # Состояние кнопки
        if preview_current and settings.has_random_noise:
            set_button_enabled(self.preview_button, True)

        else:
            set_button_enabled(self.preview_button, not preview_current)

    def create_sampling_panel(self, parent):
        frame = ttk.LabelFrame(parent, text="Параметры дискретизации")
        frame.pack(fill="x", pady=(0, 7))

        ttk.Label(frame, text="Интервал дискретизации, с:").pack(anchor="w")

        ttk.Entry(frame, textvariable=self.dt_var, width=35).pack(fill="x", pady=(3, 5))

        ttk.Label(
            frame, text="Допустимый диапазон от 1 мкс до 1 с", style="Subtitle.TLabel"
        ).pack(anchor="w", pady=(0, 7))

        ttk.Label(frame, text="Количество отсчётов:").pack(anchor="w")

        ttk.Entry(frame, textvariable=self.n_var).pack(fill="x", pady=(3, 3))

        ttk.Label(
            frame,
            text="Допустимый диапазон от 2 до 1 000 000 отсчётов",
            style="Subtitle.TLabel",
            wraplength=320,
            justify="left",
        ).pack(anchor="w", pady=(0, 7))

        results_frame = ttk.Frame(frame)
        results_frame.pack(fill="x")
        results_frame.columnconfigure(1, weight=1)

        rows = [
            ("Длительность сигнала:", "duration"),
            ("Частота дискретизации:", "fs"),
            ("Частота Найквиста:", "nyquist"),
        ]

        for i, (label, key) in enumerate(rows):
            ttk.Label(results_frame, text=label).grid(
                row=i, column=0, sticky="w", pady=1
            )

            ttk.Label(
                results_frame,
                textvariable=self.sampling_vars[key],
                style="Result.TLabel",
            ).grid(row=i, column=1, sticky="e", padx=(8, 0), pady=1)

    def update_sampling_info(self, *args):
        try:
            dt = parse_number(float, self.dt_var)
            n = parse_number(int, self.n_var)

            if not (1e-6 <= dt <= 1 and 2 <= n <= 1_000_000):
                raise ValueError

            duration = n * dt
            fs = 1 / dt
            nyquist = fs / 2

            # Отображение расчётных параметров
            self.sampling_vars["duration"].set(f"{duration:.9g} с")
            self.sampling_vars["fs"].set(f"{fs:.9g} Гц")
            self.sampling_vars["nyquist"].set(f"{nyquist:.9g} Гц")

        except ValueError:
            self.sampling_vars["duration"].set("—")
            self.sampling_vars["fs"].set("—")
            self.sampling_vars["nyquist"].set("—")

    def create_expression_panel(self, parent):
        frame = ttk.LabelFrame(parent, text="Полезный сигнал")
        frame.pack(fill="x", pady=(0, 7))

        ttk.Label(frame, text="Математическое выражение s(t):").pack(anchor="w")

        ttk.Entry(frame, textvariable=self.expression_var, width=45).pack(
            fill="x", pady=5
        )

        ttk.Label(
            frame,
            text="t — время, с\npi — число π\nПример: sin(2*pi*10*t)",
            style="Subtitle.TLabel",
            justify="left",
        ).pack(anchor="w")

        # Готовые примеры сигналов
        presets = {
            "Синусоидальный": "sin(2*pi*10*t)",
            "Косинусоидальный": "cos(2*pi*10*t)",
            "Сумма гармоник": "sin(2*pi*10*t)+0.5*sin(2*pi*30*t)",
            "Выпрямленный": "abs(sin(2*pi*10*t))",
            "Затухающие колебания": "exp(-2*t)*sin(2*pi*10*t)",
            "Постоянный": "1",
            "Прямоугольный": "sign(sin(2*pi*10*t))",
            "Треугольный": "2/pi*arcsin(sin(2*pi*10*t))",
            "Пилообразный": "2*(100*t/(2*pi)%1)-1",
        }

        ttk.Label(frame, text="Готовые примеры сигналов:").pack(anchor="w", pady=(5, 0))

        preset_box = ttk.Combobox(frame, values=list(presets.keys()), state="readonly")
        preset_box.set("Сумма гармоник")
        preset_box.pack(fill="x", pady=3)

        def select_preset(_event):
            name = preset_box.get()
            self.expression_var.set(presets[name])

        preset_box.bind("<<ComboboxSelected>>", select_preset)

    def create_interference_panel(self, parent):
        frame = ttk.LabelFrame(parent, text="Гармоническая помеха")
        frame.pack(fill="x", pady=(0, 7))

        def update_interference_state():
            if self.interference_enabled.get():
                interference_entry.state(["!disabled"])
            else:
                interference_entry.state(["disabled"])

        ttk.Checkbutton(
            frame,
            text="Добавить помеху",
            variable=self.interference_enabled,
            command=update_interference_state,
        ).pack(anchor="w")

        ttk.Label(frame, text="Математическое выражение p(t):").pack(
            anchor="w", pady=(5, 0)
        )

        interference_entry = ttk.Entry(frame, textvariable=self.interference_var)
        interference_entry.pack(fill="x", pady=5)

    def create_noise_panel(self, parent):
        frame = ttk.LabelFrame(parent, text="Случайный шум")
        frame.pack(fill="x")

        def update_noise_state():
            if self.noise_enabled.get():
                noise_type_box.configure(state="readonly")
                noise_std_entry.state(["!disabled"])
                seed_entry.state(["!disabled"])
            else:
                noise_type_box.configure(state="disabled")
                noise_std_entry.state(["disabled"])
                seed_entry.state(["disabled"])

        ttk.Checkbutton(
            frame,
            text="Добавить шум",
            variable=self.noise_enabled,
            command=update_noise_state,
        ).pack(anchor="w")

        ttk.Label(frame, text="Тип шума:").pack(anchor="w", pady=(5, 0))

        noise_type_box = ttk.Combobox(
            frame,
            textvariable=self.noise_type_var,
            values=list(self.noise_types.keys()),
            state="readonly",
        )
        noise_type_box.pack(fill="x", pady=3)

        ttk.Label(frame, text="Среднеквадратическое отклонение:").pack(
            anchor="w", pady=(5, 0)
        )

        noise_std_entry = ttk.Entry(frame, textvariable=self.noise_std_var)
        noise_std_entry.pack(fill="x", pady=3)

        ttk.Label(frame, text="Начальное состояние генератора (seed):").pack(
            anchor="w", pady=(5, 0)
        )

        seed_entry = ttk.Entry(frame, textvariable=self.seed_var)
        seed_entry.pack(fill="x", pady=3)

        ttk.Label(
            frame,
            text="Пустое поле seed — случайная реализация",
            style="Subtitle.TLabel",
            wraplength=300,
        ).pack(anchor="w")

        # Установка начального состояния элементов
        update_noise_state()

    @staticmethod
    def build_signal(settings: GeneratorSettings) -> SignalData:
        """Формирование сигнала по заданным параметрам."""

        # Формирование временной сетки
        t = create_time_array(settings.dt, settings.n)

        # Полезный сигнал
        clean_signal = generate_expression(t, settings.expression)

        # Гармоническая помеха
        interference = np.zeros_like(t)

        if settings.interference_enabled:
            interference = generate_expression(t, settings.interference_expression)

        # Случайный шум
        noise = np.zeros_like(t)

        if settings.noise_enabled:
            noise = generate_noise(
                n=settings.n,
                std=settings.noise_std,
                noise_type=settings.noise_type,
                seed=settings.seed,
            )

        # Формирование зашумлённого сигнала
        input_signal = clean_signal + interference + noise

        if not np.all(np.isfinite(input_signal)):
            raise ValueError("Сформированный сигнал содержит недопустимые значения.")

        return SignalData(
            time=t,
            dt=settings.dt,
            clean_signal=clean_signal,
            interference=interference,
            noise=noise,
            input_signal=input_signal,
            metadata=SignalMetadata(
                source="generator",
                expression=settings.expression,
                interference_enabled=settings.interference_enabled,
                interference_expression=settings.interference_expression,
                noise_enabled=settings.noise_enabled,
                noise_type=settings.noise_type,
                noise_std=settings.noise_std,
                seed=settings.seed,
            ),
            source_name="Генератор сигналов",
        )

    def create_plots(self, parent):
        self.figure = Figure(figsize=(7, 6), dpi=100, layout="constrained")
        self.axes = self.figure.subplots(3, 1)
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)

        toolbar = NavigationToolbar2Tk(self.canvas, parent, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")

        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def plot_preview(self, data: SignalData) -> None:
        t = data.time
        clean_signal = data.clean_signal
        disturbance = data.interference + data.noise
        input_signal = data.input_signal

        signals = [clean_signal, disturbance, input_signal]
        titles = ["Полезный сигнал", "Помеха и случайный шум", "Зашумлённый сигнал"]
        colors = ["#2563eb", "#dc2626", "#64748b"]

        for ax, signal, title, color in zip(self.axes, signals, titles, colors):
            ax.clear()
            ax.plot(t, signal, color=color, linewidth=1)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Время, с")
            ax.set_ylabel("Амплитуда")
            ax.grid(True, alpha=0.3)
            ax.set_xlim(t[0], min(t[-1], t[0] + 0.5))

        self.canvas.draw_idle()

    def preview(self) -> None:
        """Формирование предварительного просмотра."""

        try:
            settings = self.get_settings()
            data = self.build_signal(settings)

            self.plot_preview(data)

            # Сохранение результата предпросмотра
            self.preview_data = data
            self.preview_settings = settings

        except (ValueError, TypeError, SyntaxError, ArithmeticError) as error:
            messagebox.showerror(
                "Ошибка генерации сигнала", str(error), parent=self.window
            )

        finally:
            self.update_button_states()

    def get_settings(self) -> GeneratorSettings:
        """Получение текущих параметров генератора."""

        # Параметры дискретизации
        dt = parse_number(
            float,
            self.dt_var,
            "Интервал дискретизации должен быть числом.",
        )

        n = parse_number(
            int,
            self.n_var,
            "Количество отсчётов должно быть целым числом.",
        )

        if not np.isfinite(dt) or not 1e-6 <= dt <= 1:
            raise ValueError("Интервал дискретизации должен быть от 1 мкс до 1 с.")

        if not 2 <= n <= 1_000_000:
            raise ValueError("Количество отсчётов должно быть от 2 до 1 000 000.")

        # Полезный сигнал
        expression = self.expression_var.get().strip()

        if not expression:
            raise ValueError("Введите выражение полезного сигнала.")

        # Гармоническая помеха
        interference_enabled = self.interference_enabled.get()
        interference_expression = ""

        if interference_enabled:
            interference_expression = self.interference_var.get().strip()

            if not interference_expression:
                raise ValueError("Введите выражение помехи.")

        # Случайный шум
        noise_enabled = self.noise_enabled.get()
        noise_type = "gaussian"
        noise_std = 0.0
        seed = None

        if noise_enabled:
            noise_type = self.noise_types[self.noise_type_var.get()]

            noise_std = parse_number(
                float,
                self.noise_std_var,
                "СКО шума должно быть числом.",
            )

            if not np.isfinite(noise_std) or noise_std < 0:
                raise ValueError(
                    "СКО шума должно быть конечным неотрицательным числом."
                )

            if self.seed_var.get().strip():
                seed = parse_number(
                    int,
                    self.seed_var,
                    "Seed должен быть целым числом.",
                )

                if seed < 0:
                    raise ValueError("Seed должен быть неотрицательным.")

        return GeneratorSettings(
            dt=dt,
            n=n,
            expression=expression,
            interference_enabled=interference_enabled,
            interference_expression=interference_expression,
            noise_enabled=noise_enabled,
            noise_type=noise_type,
            noise_std=noise_std,
            seed=seed,
        )

    def apply(self, _event=None) -> None:
        """Подтверждение сформированного сигнала."""

        try:
            settings = self.get_settings()

            if self.is_preview_current(settings):
                self.result = self.preview_data

            else:
                self.result = self.build_signal(settings)

            self.window.destroy()

        except (ValueError, TypeError, SyntaxError, ArithmeticError) as error:
            messagebox.showerror(
                "Ошибка генерации сигнала", str(error), parent=self.window
            )

    def cancel(self, _event=None):
        self.result = None
        self.window.destroy()

    def show(self) -> SignalData | None:
        self.parent.wait_window(self.window)
        return self.result
