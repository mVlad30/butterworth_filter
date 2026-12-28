import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from time import perf_counter
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from file_manager import load_signal, validate_dt
from filter_design import ButterworthFilter, FilterParameters
from models import FilterResult, SignalData, SignalMetadata
from result_manager import save_experiment
from signal_dialog import SignalGeneratorDialog
from signal_processing import (
    amplitude_spectrum,
    analyze_frequency_component,
    calculate_filter_metrics,
    filter_sos,
)
from ui_utils import create_scrollable_frame, parse_number, set_button_enabled


class ButterworthApp:
    def __init__(self, root):
        self.plot_frame = None
        self.clear_button = None
        self.filter_button = None
        self.save_button = None
        self.stability_label = None
        self.notebook = None
        self.signal_tab = None
        self.signal_axes = None
        self.signal_canvas = None
        self.spectrum_axes = None
        self.spectrum_canvas = None
        self.response_tab = None
        self.response_axes = None
        self.response_canvas = None
        self.poles_axes = None
        self.poles_canvas = None
        self.sos_table = None
        self.analysis_tab = None
        self.analyze_button = None
        self.frequency_table = None
        self.dt_entry = None
        self.calculate_button = None
        self.reset_button = None
        self.clear_frequency_button = None
        self.filter_status_label = None
        self.generator_button = None
        self.load_button = None

        # Идентификатор отложенного обновления параметров
        self.parameters_update_id: str | None = None

        self.root = root
        self.root.title("Низкочастотный фильтр Баттеруорта")
        self.root.geometry("1400x850")
        self.root.minsize(1000, 650)

        # Объект рассчитанного фильтра
        self.butterworth: ButterworthFilter | None = None

        # Данные исходного сигнала
        self.signal_data: SignalData | None = None

        # Спектры сигналов
        self.f_before: np.ndarray | None = None
        self.a_before: np.ndarray | None = None

        # Результаты фильтрации
        self.filter_result: FilterResult | None = None

        # Результаты анализа частот
        self.frequency_analysis = []

        # Параметры дискретизации и фильтра
        self.dt_var = tk.StringVar(value="0.001")
        self.f_half_var = tk.StringVar(value="100")
        self.transition_var = tk.StringVar(value="20")

        # Информация о дискретизации
        self.fs_var = tk.StringVar(value="1000 Гц")
        self.nyquist_var = tk.StringVar(value="500 Гц")

        # Строка состояния
        self.status_var = tk.StringVar(value="Программа готова к работе")

        self.filter_status_var = tk.StringVar(value="Фильтр не рассчитан")

        # Источник сигнала
        self.source_var = tk.StringVar(value="Сигнал не задан")

        # Результаты расчёта
        self.result_vars = {
            "order": tk.StringVar(value="—"),
            "sections": tk.StringVar(value="—"),
            "fc": tk.StringVar(value="—"),
            "f_09": tk.StringVar(value="—"),
            "f_01": tk.StringVar(value="—"),
            "width": tk.StringVar(value="—"),
            "radius": tk.StringVar(value="—"),
            "stable": tk.StringVar(value="—"),
        }

        # Частота для анализа
        self.analysis_frequency_var = tk.StringVar(value="200")

        # Переменные показателей эффективности
        self.metric_vars = {
            "sample_count": tk.StringVar(value="—"),
            "power_before": tk.StringVar(value="—"),
            "power_after": tk.StringVar(value="—"),
            "rms_before": tk.StringVar(value="—"),
            "rms_after": tk.StringVar(value="—"),
            "power_reduction": tk.StringVar(value="—"),
            "snr_before": tk.StringVar(value="—"),
            "snr_after": tk.StringVar(value="—"),
            "snr_improvement": tk.StringVar(value="—"),
            "noise_power_before": tk.StringVar(value="—"),
            "noise_power_after": tk.StringVar(value="—"),
            "noise_reduction": tk.StringVar(value="—"),
            "processing_time": tk.StringVar(value="—"),
            "fft_resolution": tk.StringVar(value="—"),
        }

        self.analysis_info_var = tk.StringVar(value="Фильтрация ещё не выполнена")

        # Настройка интерфейса
        self.configure_styles()

        # Создание основного интерфейса
        self.create_interface()

        # Отслеживание изменений параметров
        for variable in (self.dt_var, self.f_half_var, self.transition_var):
            variable.trace_add("write", self.schedule_parameters_update)

        # Начальное состояние интерфейса
        self.update_sampling_info()
        self.update_button_states()

        self.bind_shortcuts()

    @property
    def time(self) -> np.ndarray | None:
        return self.signal_data.time if self.signal_data is not None else None

    @property
    def input_signal(self) -> np.ndarray | None:
        return self.signal_data.input_signal if self.signal_data is not None else None

    @property
    def clean_signal(self) -> np.ndarray | None:
        return self.signal_data.clean_signal if self.signal_data is not None else None

    @property
    def interference(self) -> np.ndarray | None:
        return self.signal_data.interference if self.signal_data is not None else None

    @property
    def noise(self) -> np.ndarray | None:
        return self.signal_data.noise if self.signal_data is not None else None

    @property
    def signal_dt(self) -> float | None:
        return self.signal_data.dt if self.signal_data is not None else None

    @property
    def filtered_signal(self) -> np.ndarray | None:
        return (
            self.filter_result.filtered_signal
            if self.filter_result is not None
            else None
        )

    @property
    def f_after(self) -> np.ndarray | None:
        return (
            self.filter_result.frequencies if self.filter_result is not None else None
        )

    @property
    def a_after(self) -> np.ndarray | None:
        return self.filter_result.amplitudes if self.filter_result is not None else None

    @property
    def metrics(self) -> dict[str, float | int | None] | None:
        return self.filter_result.metrics if self.filter_result is not None else None

    @property
    def processing_time(self) -> float | None:
        return (
            self.filter_result.processing_time
            if self.filter_result is not None
            else None
        )

    def configure_styles(self) -> None:
        """Настройка стилей пользовательского интерфейса."""

        style = ttk.Style(self.root)
        style.theme_use("clam")

        # Основная цветовая палитра
        background = "#f5f5f5"
        foreground = "#262626"
        secondary = "#737373"
        border = "#d4d4d4"

        accent = "#2563eb"
        accent_hover = "#1d4ed8"
        accent_pressed = "#1e40af"
        accent_disabled = "#a5bce9"

        self.root.configure(background=background)

        # Общие настройки
        style.configure(
            ".", font=("Segoe UI", 10), background=background, foreground=foreground
        )

        # Контейнеры
        style.configure("TFrame", background=background)

        style.configure(
            "TLabelframe",
            background=background,
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            borderwidth=1,
            padding=8,
        )

        style.configure(
            "TLabelframe.Label",
            background=background,
            foreground=foreground,
            font=("Segoe UI", 10, "bold"),
        )

        # Надписи
        style.configure("TLabel", background=background, foreground=foreground)
        style.configure("Header.TLabel", font=("Segoe UI", 17, "bold"))
        style.configure("Subtitle.TLabel", foreground=secondary)
        style.configure("Result.TLabel", font=("Segoe UI", 10, "bold"))

        style.configure(
            "Success.TLabel", foreground="#15803d", font=("Segoe UI", 10, "bold")
        )

        style.configure(
            "Error.TLabel", foreground="#dc2626", font=("Segoe UI", 10, "bold")
        )

        # Строка состояния
        style.configure("StatusNeutral.TLabel", foreground=secondary)
        style.configure("StatusSuccess.TLabel", foreground="#15803d")
        style.configure("StatusWarning.TLabel", foreground="#b45309")

        # Поля ввода
        style.configure(
            "TEntry",
            fieldbackground="#ffffff",
            foreground=foreground,
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            padding=4,
        )

        style.map(
            "TEntry",
            fieldbackground=[("disabled", "#eeeeee"), ("readonly", "#eeeeee")],
            foreground=[("disabled", "#a3a3a3")],
            bordercolor=[("focus", accent)],
        )

        # Выпадающие списки
        style.configure(
            "TCombobox",
            fieldbackground="#ffffff",
            background="#e9e9e9",
            foreground=foreground,
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            arrowcolor="#525252",
            selectbackground="#dbeafe",
            selectforeground="#1e3a8a",
            padding=4,
            arrowsize=13,
        )

        style.map(
            "TCombobox",
            fieldbackground=[("disabled", "#eeeeee"), ("readonly", "#ffffff")],
            background=[
                ("disabled", "#eeeeee"),
                ("pressed", "#d1d1d1"),
                ("active", "#dedede"),
            ],
            foreground=[("disabled", "#a3a3a3"), ("readonly", foreground)],
            arrowcolor=[
                ("disabled", "#a3a3a3"),
                ("focus", accent),
                ("active", foreground),
            ],
            bordercolor=[("disabled", border), ("focus", accent)],
            lightcolor=[
                ("disabled", border),
                ("focus", accent),
            ],
            darkcolor=[("disabled", border), ("focus", accent)],
        )

        # Раскрывающийся список Combobox
        self.root.option_add("*TCombobox*Listbox.background", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.foreground", foreground)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#dbeafe")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#1e3a8a")
        self.root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 10))
        self.root.option_add("*TCombobox*Listbox.relief", "flat")
        self.root.option_add("*TCombobox*Listbox.borderWidth", 0)
        self.root.option_add("*TCombobox*Listbox.highlightThickness", 0)

        # Обычные кнопки
        style.configure(
            "TButton",
            padding=7,
            background="#e9e9e9",
            foreground=foreground,
            bordercolor=border,
            lightcolor="#e9e9e9",
            darkcolor="#e9e9e9",
            relief="flat",
            borderwidth=1,
        )

        button_colors = [
            ("disabled", "#eeeeee"),
            ("pressed", "#d1d1d1"),
            ("active", "#dedede"),
        ]

        style.map(
            "TButton",
            background=button_colors,
            lightcolor=button_colors,
            darkcolor=button_colors,
            foreground=[
                ("disabled", "#a3a3a3"),
            ],
            bordercolor=[
                ("disabled", "#e0e0e0"),
                ("pressed", "#bdbdbd"),
                ("active", "#bdbdbd"),
            ],
        )

        # Акцентные кнопки
        style.configure(
            "Accent.TButton",
            background=accent,
            foreground="#ffffff",
            bordercolor=accent,
            lightcolor=accent,
            darkcolor=accent,
            font=("Segoe UI", 10, "bold"),
            padding=8,
            relief="flat",
            borderwidth=1,
        )

        accent_colors = [
            ("disabled", accent_disabled),
            ("pressed", accent_pressed),
            ("active", accent_hover),
        ]

        style.map(
            "Accent.TButton",
            background=accent_colors,
            lightcolor=accent_colors,
            darkcolor=accent_colors,
            bordercolor=accent_colors,
            foreground=[
                ("disabled", "#f5f7fc"),
                ("!disabled", "#ffffff"),
            ],
        )

        # Вкладки
        style.configure(
            "TNotebook",
            background=background,
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            borderwidth=1,
            tabmargins=(0, 0, 0, 0),
        )

        style.configure(
            "TNotebook.Tab",
            background="#e7e7e7",
            foreground="#525252",
            bordercolor=border,
            lightcolor="#e7e7e7",
            darkcolor="#e7e7e7",
            padding=(12, 8),
        )

        tab_colors = [
            ("disabled", "#eeeeee"),
            ("selected", "#ffffff"),
            ("active", "#dcdcdc"),
        ]

        style.map(
            "TNotebook.Tab",
            background=tab_colors,
            lightcolor=tab_colors,
            darkcolor=tab_colors,
            foreground=[
                ("disabled", "#a3a3a3"),
                ("selected", accent),
                ("active", foreground),
            ],
        )

        # Таблицы
        style.configure(
            "Treeview",
            background="#ffffff",
            fieldbackground="#ffffff",
            foreground=foreground,
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            borderwidth=1,
            rowheight=28,
        )

        style.map(
            "Treeview",
            background=[("selected", "#dbeafe")],
            foreground=[("selected", "#1e3a8a")],
        )

        # Заголовки таблиц
        style.configure(
            "Treeview.Heading",
            background="#e7e7e7",
            foreground=foreground,
            bordercolor=border,
            lightcolor="#e7e7e7",
            darkcolor="#e7e7e7",
            relief="flat",
            padding=(6, 8),
            font=("Segoe UI", 10, "bold"),
        )

        heading_colors = [("pressed", "#d1d1d1"), ("active", "#dedede")]

        style.map(
            "Treeview.Heading",
            background=heading_colors,
            lightcolor=heading_colors,
            darkcolor=heading_colors,
        )

        # Полосы прокрутки
        scrollbar_colors = [
            ("disabled", "#dddddd"),
            ("pressed", "#929292"),
            ("active", "#ababab"),
        ]

        for scrollbar_style in ("Vertical.TScrollbar", "Horizontal.TScrollbar"):
            style.configure(
                scrollbar_style,
                background="#c4c4c4",
                troughcolor="#eeeeee",
                bordercolor="#eeeeee",
                lightcolor="#c4c4c4",
                darkcolor="#c4c4c4",
                arrowcolor=secondary,
                arrowsize=13,
                width=13,
                borderwidth=0,
                relief="flat",
            )

            style.map(
                scrollbar_style,
                background=scrollbar_colors,
                lightcolor=scrollbar_colors,
                darkcolor=scrollbar_colors,
                arrowcolor=[("disabled", "#bdbdbd"), ("active", "#404040")],
            )

        # Разделители
        style.configure("TSeparator", background=border)

    def update_filter_info(self) -> None:
        """Обновление информации о состоянии фильтра."""

        if self.butterworth is None:
            text = "Фильтр не рассчитан"
            style = "StatusNeutral.TLabel"

        elif self.is_filter_current():
            text = "Фильтр актуален"
            style = "StatusSuccess.TLabel"

        else:
            text = "Фильтр неактуален"
            style = "StatusWarning.TLabel"

        self.filter_status_var.set(text)

        self.filter_status_label.configure(style=style)

    def create_interface(self) -> None:
        """Создание интерфейса главного окна."""

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=0)

        # Основная область
        main_frame = ttk.Frame(self.root, padding=(10, 10, 10, 5))
        main_frame.grid(row=0, column=0, sticky="nsew")
        main_frame.columnconfigure(0, weight=0)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

        # Левая панель управления
        controls_container, control_frame = create_scrollable_frame(
            main_frame, width=350
        )

        controls_container.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        # Правая область с графиками
        self.plot_frame = ttk.Frame(main_frame)
        self.plot_frame.grid(row=0, column=1, sticky="nsew")

        # Панели управления
        self.create_sampling_panel(control_frame)
        self.create_filter_panel(control_frame)
        self.create_signal_panel(control_frame)
        self.create_results_panel(control_frame)

        # Вкладки с результатами
        self.create_plot_tabs()

        # Строка состояния
        self.create_status_bar()

    def create_status_bar(self) -> None:
        """Создание строки состояния."""

        frame = ttk.Frame(self.root)
        frame.grid(row=1, column=0, sticky="ew")
        frame.columnconfigure(0, weight=1)

        # Горизонтальный разделитель
        ttk.Separator(frame, orient="horizontal").grid(
            row=0, column=0, columnspan=3, sticky="ew"
        )

        # Сообщение о последней операции
        ttk.Label(frame, textvariable=self.status_var, padding=(10, 5)).grid(
            row=1, column=0, sticky="ew"
        )

        # Вертикальный разделитель
        ttk.Separator(frame, orient="vertical").grid(
            row=1, column=1, sticky="ns", pady=4
        )

        # Постоянное состояние фильтра
        self.filter_status_label = ttk.Label(
            frame,
            textvariable=self.filter_status_var,
            style="StatusNeutral.TLabel",
            padding=(10, 5),
            width=24,
            anchor="center",
        )

        self.filter_status_label.grid(row=1, column=2, sticky="ns")

    def create_sampling_panel(self, parent):
        frame = ttk.LabelFrame(parent, text="Параметры дискретизации")
        frame.pack(fill="x", pady=(0, 7))

        ttk.Label(frame, text="Интервал дискретизации, с:").pack(anchor="w")

        self.dt_entry = ttk.Entry(frame, textvariable=self.dt_var)
        self.dt_entry.pack(fill="x", pady=(3, 5))

        ttk.Label(
            frame, text="Допустимый диапазон от 1 мкс до 1 с", style="Subtitle.TLabel"
        ).pack(anchor="w", pady=(0, 7))

        results_frame = ttk.Frame(frame)
        results_frame.pack(fill="x")
        results_frame.columnconfigure(1, weight=1)

        rows = [
            ("Частота дискретизации:", self.fs_var),
            ("Частота Найквиста:", self.nyquist_var),
        ]

        for i, (label, var) in enumerate(rows):
            ttk.Label(results_frame, text=label).grid(
                row=i, column=0, sticky="w", pady=1
            )

            ttk.Label(results_frame, textvariable=var, style="Result.TLabel").grid(
                row=i, column=1, sticky="e", padx=(8, 0), pady=1
            )

    def create_filter_panel(self, parent):
        frame = ttk.LabelFrame(parent, text="Параметры фильтра")
        frame.pack(fill="x", pady=(0, 7))

        ttk.Label(frame, text="Ширина полосы пропускания (0.5), Гц:").pack(anchor="w")

        ttk.Entry(frame, textvariable=self.f_half_var).pack(fill="x", pady=(3, 5))

        ttk.Label(
            frame, text="Не более 0.7 частоты Найквиста", style="Subtitle.TLabel"
        ).pack(anchor="w")

        ttk.Label(frame, text="Ширина переходной зоны (0.1–0.9), Гц:").pack(
            anchor="w", pady=(7, 0)
        )

        ttk.Entry(frame, textvariable=self.transition_var).pack(fill="x", pady=(3, 5))

        ttk.Label(
            frame,
            text="От 1% до 20% ширины полосы пропускания",
            style="Subtitle.TLabel",
        ).pack(anchor="w")

        self.calculate_button = ttk.Button(
            frame,
            text="Рассчитать фильтр",
            command=self.calculate_filter,
            style="Accent.TButton",
        )
        self.calculate_button.pack(fill="x", pady=(8, 3))

        self.reset_button = ttk.Button(
            frame, text="Сбросить параметры", command=self.reset_parameters
        )
        self.reset_button.pack(fill="x")

    def create_signal_panel(self, parent):
        frame = ttk.LabelFrame(parent, text="Управление сигналом")
        frame.pack(fill="x", pady=(0, 7))

        ttk.Label(frame, textvariable=self.source_var, wraplength=280).pack(
            anchor="w", pady=(0, 5)
        )

        self.generator_button = ttk.Button(
            frame, text="Генератор сигналов", command=self.open_signal_generator
        )

        self.generator_button.pack(fill="x", pady=2)

        self.load_button = ttk.Button(
            frame, text="Загрузить из файла", command=self.load_signal_from_file
        )

        self.load_button.pack(fill="x", pady=2)

        self.clear_button = ttk.Button(
            frame, text="Удалить текущий сигнал", command=self.clear_signal
        )
        self.clear_button.pack(fill="x", pady=2)

        self.filter_button = ttk.Button(
            frame,
            text="Фильтровать сигнал",
            command=self.process_signal,
            style="Accent.TButton",
            state="disabled",
        )
        self.filter_button.pack(fill="x", pady=(5, 2))

        self.save_button = ttk.Button(
            frame,
            text="Сохранить результаты",
            command=self.save_results,
            state="disabled",
        )
        self.save_button.pack(fill="x", pady=2)

    @staticmethod
    def invoke_button(button: ttk.Button) -> str:
        """Выполнение команды доступной кнопки."""

        if not button.instate(["disabled"]):
            button.invoke()

        return "break"

    def bind_shortcuts(self) -> None:
        """Регистрация горячих клавиш главного окна."""

        shortcuts = {
            "<Control-n>": self.generator_button,
            "<Control-o>": self.load_button,
            "<Control-s>": self.save_button,
            "<F5>": self.calculate_button,
            "<F6>": self.filter_button,
            "<Control-r>": self.reset_button,
        }

        for sequence, button in shortcuts.items():
            self.root.bind(
                sequence,
                lambda event, b=button: self.invoke_button(b),
            )

        # Переключение вкладок
        for index in range(len(self.notebook.tabs())):
            self.root.bind(
                f"<Control-Key-{index + 1}>",
                lambda event, i=index: self.select_tab(i),
            )

    def select_tab(self, index: int) -> str:
        """Переключение вкладки с клавиатуры."""
        self.notebook.select(index)

        return "break"

    def clear_frequency_table(self, *, update_buttons: bool = True) -> None:
        """Очистка результатов анализа частот."""

        self.frequency_analysis.clear()

        for item in self.frequency_table.get_children():
            self.frequency_table.delete(item)

        if update_buttons:
            self.update_button_states()

    def create_results_panel(self, parent):
        frame = ttk.LabelFrame(parent, text="Результаты расчёта фильтра")
        frame.pack(fill="x")
        frame.columnconfigure(1, weight=1)

        rows = [
            ("Порядок фильтра:", "order"),
            ("Количество звеньев:", "sections"),
            ("Частота среза:", "fc"),
            ("Частота уровня 0,9:", "f_09"),
            ("Частота уровня 0,1:", "f_01"),
            ("Переходная зона:", "width"),
            ("Макс. радиус полюса:", "radius"),
            ("Устойчивость:", "stable"),
        ]

        for i, (label, key) in enumerate(rows):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", pady=2)

            value_label = ttk.Label(
                frame, textvariable=self.result_vars[key], style="Result.TLabel"
            )

            value_label.grid(row=i, column=1, sticky="e", padx=(8, 0), pady=2)

            if key == "stable":
                self.stability_label = value_label

    def create_figure_tab(self, title, rows, columns):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=title)

        figure = Figure(figsize=(9, 6), dpi=100, layout="constrained")
        axes = figure.subplots(rows, columns, squeeze=False).ravel()
        canvas = FigureCanvasTkAgg(figure, master=frame)

        toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")

        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        return frame, figure, axes, canvas

    def create_plot_tabs(self):
        self.notebook = ttk.Notebook(self.plot_frame)
        self.notebook.pack(fill="both", expand=True)

        # Вкладка сигналов
        self.signal_tab, signal_figure, self.signal_axes, self.signal_canvas = (
            self.create_figure_tab("Сигналы", 3, 1)
        )

        # Вкладка спектров
        (
            spectrum_tab,
            spectrum_figure,
            self.spectrum_axes,
            self.spectrum_canvas,
        ) = self.create_figure_tab("Спектры", 3, 1)

        # Вкладка характеристик фильтра
        (
            self.response_tab,
            response_figure,
            self.response_axes,
            self.response_canvas,
        ) = self.create_figure_tab("Характеристики", 3, 1)

        # Вкладка полюсов и нулей
        poles_tab, poles_figure, self.poles_axes, self.poles_canvas = (
            self.create_figure_tab("Полюса и нули", 1, 2)
        )

        # Вкладка коэффициентов
        self.create_coefficients_tab()

        # Вкладка анализа фильтрации
        self.create_analysis_tab()

        # Начальное состояние графиков
        self.initialize_plots()

        # Открываем вкладку характеристик
        self.notebook.select(self.response_tab)

    def create_coefficients_tab(self):
        coefficients_tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(coefficients_tab, text="Коэффициенты")

        ttk.Label(
            coefficients_tab,
            text="Коэффициенты каскадных звеньев SOS",
            style="Result.TLabel",
        ).pack(anchor="w", pady=(0, 10))

        table_frame = ttk.Frame(coefficients_tab)
        table_frame.pack(fill="both", expand=True)

        columns = ("section", "b0", "b1", "b2", "a0", "a1", "a2")

        self.sos_table = ttk.Treeview(table_frame, columns=columns, show="headings")

        headings = ["Звено", "b0", "b1", "b2", "a0", "a1", "a2"]

        for column, heading in zip(columns, headings):
            self.sos_table.heading(column, text=heading)
            self.sos_table.column(column, width=100, minwidth=70, anchor="center")

        scrollbar = ttk.Scrollbar(
            table_frame, orient="vertical", command=self.sos_table.yview
        )

        self.sos_table.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")

        self.sos_table.pack(side="left", fill="both", expand=True)

        ttk.Label(
            coefficients_tab,
            text="Передаточная функция каждого звена:",
        ).pack(anchor="w", pady=(10, 0))

        # Создание области для математической формулы
        background = ttk.Style().lookup("TFrame", "background")
        formula_figure = Figure(figsize=(5, 0.5), dpi=100, facecolor=background)

        # Отображение математической формулы
        formula_figure.text(
            0.02,
            0.5,
            r"$H(z) = \frac{b_0 + b_1 \cdot z^{-1} + b_2 \cdot z^{-2}}"
            r"{a_0 + a_1 \cdot z^{-1} + a_2 \cdot z^{-2}}$",
            fontsize=14,
            horizontalalignment="left",
            verticalalignment="center",
        )

        # Встраивание формулы в интерфейс Tkinter
        formula_canvas = FigureCanvasTkAgg(formula_figure, master=coefficients_tab)
        formula_canvas.draw()
        formula_canvas.get_tk_widget().pack(anchor="w")

    def schedule_parameters_update(self, *args) -> None:
        """Планирование обновления параметров интерфейса."""

        if self.parameters_update_id is None:
            self.parameters_update_id = self.root.after_idle(
                self.flush_parameters_update
            )

    def flush_parameters_update(self) -> None:
        """Выполнение запланированного обновления."""

        self.parameters_update_id = None
        self.update_sampling_info()
        self.on_filter_parameters_changed()

    def cancel_parameters_update(self) -> None:
        """Отмена запланированного обновления параметров."""

        if self.parameters_update_id is not None:
            self.root.after_cancel(self.parameters_update_id)
            self.parameters_update_id = None

    def can_filter_signal(self) -> bool:
        """Проверка возможности фильтрации текущего сигнала."""

        if (
            self.signal_data is None
            or self.butterworth is None
            or self.filter_result is not None
            or not self.is_filter_current()
        ):
            return False

        return bool(
            np.isclose(
                self.signal_data.dt, self.butterworth.params.dt, rtol=1e-10, atol=0
            )
        )

    def update_button_states(self) -> None:
        """Обновление доступности кнопок главного окна."""

        has_signal = self.signal_data is not None
        filter_current = self.is_filter_current()
        has_result = self.has_filter_result()
        default_parameters = self.are_default_parameters()
        has_frequency_analysis = bool(self.frequency_analysis)

        # Расчёт фильтра
        set_button_enabled(self.calculate_button, not filter_current)

        # Сброс параметров
        set_button_enabled(self.reset_button, not default_parameters)

        # Удаление исходного сигнала
        set_button_enabled(self.clear_button, has_signal)

        # Фильтрация сигнала
        set_button_enabled(self.filter_button, self.can_filter_signal())

        # Сохранение результатов
        set_button_enabled(self.save_button, has_result)

        # Анализ частотных составляющих
        set_button_enabled(self.analyze_button, has_result)

        # Очистка таблицы анализа
        set_button_enabled(self.clear_frequency_button, has_frequency_analysis)

        # Информация об актуальности фильтра
        self.update_filter_info()

    def initialize_plots(self):
        groups = [
            (
                self.signal_axes,
                self.signal_canvas,
                ["Исходный сигнал", "Отфильтрованный сигнал", "Сравнение сигналов"],
                "Сигнал не задан",
            ),
            (
                self.spectrum_axes,
                self.spectrum_canvas,
                [
                    "Спектр исходного сигнала",
                    "Спектр отфильтрованного сигнала",
                    "Сравнение спектров",
                ],
                "Сигнал не задан",
            ),
            (
                self.response_axes,
                self.response_canvas,
                ["АЧХ", "ЛАЧХ", "ФЧХ"],
                "Фильтр не рассчитан",
            ),
            (
                self.poles_axes,
                self.poles_canvas,
                ["Аналоговые полюса", "Цифровые полюса и нули"],
                "Фильтр не рассчитан",
            ),
        ]

        for axes, canvas, titles, message in groups:
            for ax, title in zip(axes, titles):
                ax.clear()
                ax.set_title(title, fontsize=11)

                ax.text(
                    0.5,
                    0.5,
                    message,
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="gray",
                )

                ax.grid(True, alpha=0.3)

            canvas.draw_idle()

    @staticmethod
    def parse_float(value):
        value = value.strip().replace(",", ".")
        return float(value)

    def update_sampling_info(self, *args):
        try:
            dt = parse_number(float, self.dt_var)

            if not (np.isfinite(dt) and 1e-6 <= dt <= 1):
                raise ValueError

            fs = 1 / dt
            f_nyquist = fs / 2

            self.fs_var.set(f"{fs:.9g} Гц")
            self.nyquist_var.set(f"{f_nyquist:.9g} Гц")

        except ValueError:
            self.fs_var.set("—")
            self.nyquist_var.set("—")

    def on_filter_parameters_changed(self, *args) -> None:
        """Обработка изменения параметров фильтра."""

        if self.butterworth is not None:
            if not self.is_filter_current():
                self.status_var.set(
                    "Параметры изменены. Рассчитанный фильтр неактуален."
                )

            elif self.has_filter_result():
                self.status_var.set("Фильтр актуален. Фильтрация уже выполнена.")

            elif self.signal_data is not None:
                self.status_var.set("Фильтр актуален. Можно выполнить фильтрацию.")

            else:
                self.status_var.set("Фильтр актуален. Задайте исходный сигнал.")

        self.update_button_states()

    def calculate_filter(self) -> None:
        """Расчёт параметров и коэффициентов фильтра."""

        try:
            # Получение параметров
            params = self.get_filter_parameters()

            # Повторный расчёт не требуется
            if self.is_filter_current():
                self.status_var.set("Фильтр с заданными параметрами уже рассчитан")
                return

            # Создание и расчёт нового фильтра
            butterworth = ButterworthFilter(params)
            butterworth.design()

        except (ValueError, ArithmeticError) as error:
            self.status_var.set("Ошибка расчёта фильтра")
            messagebox.showerror("Ошибка расчёта", str(error), parent=self.root)

            self.update_button_states()
            return

        # Сохранение успешно рассчитанного фильтра
        self.butterworth = butterworth

        # Сброс результатов предыдущей фильтрации
        self.reset_filter_result()

        # Обновление результатов расчёта
        self.update_filter_results()

        # Построение графиков фильтра
        self.plot_filter_response()
        self.plot_filter_poles()

        # Обновление таблицы коэффициентов
        self.update_sos_table()

        # Обновление графиков сигнала и спектра
        self.plot_signals()
        self.plot_spectra()

        # Обновление состояния кнопки
        self.update_button_states()

        # Открытие вкладки характеристик
        self.notebook.select(self.response_tab)

        self.status_var.set(
            f"Расчёт фильтра успешно завершён. Порядок: {butterworth.order}."
        )

    def update_filter_results(self):
        bw = self.butterworth

        self.result_vars["order"].set(str(bw.order))
        self.result_vars["sections"].set(str(len(bw.sos)))
        self.result_vars["fc"].set(f"{bw.fc:.9g} Гц")
        self.result_vars["f_09"].set(f"{bw.f_09:.9g} Гц")
        self.result_vars["f_01"].set(f"{bw.f_01:.9g} Гц")
        self.result_vars["width"].set(f"{bw.actual_transition_width:.9g} Гц")
        self.result_vars["radius"].set(f"{bw.max_pole_radius():.10f}")

        if bw.is_stable():
            self.result_vars["stable"].set("Устойчив")
            self.stability_label.configure(style="Success.TLabel")
        else:
            self.result_vars["stable"].set("Неустойчив")
            self.stability_label.configure(style="Error.TLabel")

    def plot_filter_response(self):
        bw = self.butterworth

        frequencies = np.linspace(0, bw.params.f_nyquist, 10001)

        # Комплексная частотная характеристика
        response = bw.frequency_response(frequencies)

        # АЧХ
        amplitude = np.abs(response)

        # ЛАЧХ
        amplitude_db = 20 * np.log10(np.maximum(amplitude, 1e-15))

        # ФЧХ
        phase = np.rad2deg(np.unwrap(np.angle(response[:-1])))

        ax1, ax2, ax3 = self.response_axes

        for ax in self.response_axes:
            ax.clear()

        # АЧХ
        ax1.plot(frequencies, amplitude, color="#2563eb", linewidth=1.5)
        ax1.set_title("АЧХ")
        ax1.set_ylabel("|H(f)|")

        for level in [0.1, 0.5, 0.9]:
            ax1.axhline(level, color="gray", linestyle=":", linewidth=0.8)

        ax1.scatter(
            [bw.f_09, bw.params.f_half, bw.f_01],
            [0.9, 0.5, 0.1],
            color="#dc2626",
            s=20,
            zorder=5,
        )

        ax1.set_ylim(0, 1.08)

        # ЛАЧХ
        ax2.plot(frequencies, amplitude_db, color="#2563eb", linewidth=1.5)
        ax2.set_title("ЛАЧХ")
        ax2.set_ylabel("Амплитуда, дБ")
        ax2.axhline(-3.0103, color="gray", linestyle=":", label="Уровень −3 дБ")

        ax2.axhline(
            20 * np.log10(0.5), color="#dc2626", linestyle=":", label="Уровень 0,5"
        )

        ax2.set_ylim(-150, 5)
        ax2.legend(fontsize=8)

        # ФЧХ
        ax3.plot(frequencies[:-1], phase, color="#7c3aed", linewidth=1.5)
        ax3.set_title("ФЧХ")
        ax3.set_ylabel("Фаза, градусы")

        # Общие настройки графиков
        for ax in self.response_axes:
            ax.axvspan(bw.f_09, bw.f_01, color="orange", alpha=0.15)
            ax.axvline(bw.params.f_half, color="#dc2626", linestyle="--", linewidth=0.8)
            ax.set_xlabel("Частота, Гц")
            ax.set_xlim(0, bw.params.f_nyquist)
            ax.grid(True, alpha=0.3)

        self.response_canvas.draw_idle()

    def plot_filter_poles(self):
        bw = self.butterworth

        ax1, ax2 = self.poles_axes

        ax1.clear()
        ax2.clear()

        # Аналоговые полюса
        analog_poles = bw.analog_poles

        ax1.scatter(
            analog_poles.real,
            analog_poles.imag,
            marker="x",
            color="#dc2626",
            s=45,
            label="Полюса",
        )

        ax1.set_title("Аналоговая s-плоскость")
        ax1.set_xlabel("Re(s), 1/с")
        ax1.set_ylabel("Im(s), 1/с")

        limit = 1.15 * bw.omega_c

        ax1.set_xlim(-limit, limit)
        ax1.set_ylim(-limit, limit)

        # Цифровые полюса и нули
        digital_poles = bw.digital_poles
        digital_zeros = bw.digital_zeros

        angle = np.linspace(0, 2 * np.pi, 500)

        # Единичная окружность
        ax2.plot(
            np.cos(angle),
            np.sin(angle),
            linestyle="--",
            color="gray",
            label="Единичная окружность",
        )

        # Полюса
        ax2.scatter(
            digital_poles.real,
            digital_poles.imag,
            marker="x",
            color="#dc2626",
            s=45,
            label="Полюса",
        )

        # Нули
        ax2.scatter(
            digital_zeros.real,
            digital_zeros.imag,
            marker="o",
            facecolors="none",
            edgecolors="#2563eb",
            s=65,
            label="Нули",
        )

        ax2.annotate(
            f"Кратность: {bw.order}", xy=(-1, 0), xytext=(-1.1, 0.2), fontsize=9
        )

        ax2.set_title("Цифровая z-плоскость")
        ax2.set_xlabel("Re(z)")
        ax2.set_ylabel("Im(z)")
        ax2.set_xlim(-1.25, 1.25)
        ax2.set_ylim(-1.25, 1.25)

        # Общие настройки
        for ax in self.poles_axes:
            ax.axhline(0, color="black", linewidth=0.7)
            ax.axvline(0, color="black", linewidth=0.7)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        self.poles_canvas.draw_idle()

    def update_sos_table(self):
        # Удаление предыдущих строк
        for item in self.sos_table.get_children():
            self.sos_table.delete(item)

        # Добавление новых коэффициентов
        for i, section in enumerate(self.butterworth.sos, start=1):
            values = [i]
            values.extend(f"{coefficient:.10g}" for coefficient in section)
            self.sos_table.insert("", "end", values=values)

    def reset_parameters(self) -> None:
        """Восстановление параметров по умолчанию."""

        params = self.get_default_parameters()

        self.dt_var.set(f"{params.dt:.16g}")
        self.f_half_var.set(f"{params.f_half:.16g}")
        self.transition_var.set(f"{params.transition_width:.16g}")

        # Отменяем отложенное обновление
        self.cancel_parameters_update()

        # Обновляем интерфейс один раз
        self.update_sampling_info()
        self.update_button_states()

        self.status_var.set("Установлены параметры по умолчанию")

    def get_filter_parameters(self) -> FilterParameters:
        """Получение текущих параметров фильтра."""

        dt = parse_number(
            float,
            self.dt_var,
            "Интервал дискретизации должен быть числом.",
        )

        f_half = parse_number(
            float,
            self.f_half_var,
            "Ширина полосы пропускания должна быть числом.",
        )

        transition_width = parse_number(
            float,
            self.transition_var,
            "Ширина переходной зоны должна быть числом.",
        )

        return FilterParameters(dt=dt, f_half=f_half, transition_width=transition_width)

    def get_default_parameters(self) -> FilterParameters:
        """Получение параметров фильтра по умолчанию."""

        dt = 0.001 if self.signal_dt is None else self.signal_dt

        # 20 % частоты Найквиста
        f_half = 0.1 / dt

        # 20 % ширины полосы пропускания
        transition_width = 0.2 * f_half

        return FilterParameters(dt=dt, f_half=f_half, transition_width=transition_width)

    @staticmethod
    def parameters_equal(first: FilterParameters, second: FilterParameters) -> bool:
        """Сравнение параметров фильтра."""

        return bool(
            np.allclose(
                [first.dt, first.f_half, first.transition_width],
                [second.dt, second.f_half, second.transition_width],
                rtol=1e-10,
                atol=0,
            )
        )

    def is_filter_current(self) -> bool:
        """Проверка актуальности рассчитанного фильтра."""

        if self.butterworth is None:
            return False

        try:
            params = self.get_filter_parameters()

        except ValueError:
            return False

        return self.parameters_equal(
            params,
            self.butterworth.params,
        )

    def are_default_parameters(self) -> bool:
        """Проверка соответствия параметрам по умолчанию."""

        try:
            params = self.get_filter_parameters()

        except ValueError:
            return False

        return self.parameters_equal(params, self.get_default_parameters())

    def open_signal_generator(self) -> None:
        try:
            dt = parse_number(float, self.dt_var)

            if not 1e-6 <= dt <= 1:
                dt = 0.001

        except ValueError:
            dt = 0.001

        dialog = SignalGeneratorDialog(self.root, dt=dt)
        data = dialog.show()

        if data is not None:
            self.set_signal(data)

    def set_signal(self, data: SignalData) -> None:
        """Установка нового исходного сигнала."""

        # Расчёт спектра исходного сигнала
        f_before, a_before = amplitude_spectrum(data.input_signal, data.dt)

        # Сохранение данных
        self.signal_data = data
        self.f_before = f_before
        self.a_before = a_before

        # Сброс результатов предыдущей фильтрации
        self.reset_filter_result()

        # Согласование дискретизации
        self.dt_var.set(repr(data.dt))
        self.cancel_parameters_update()
        self.update_sampling_info()
        self.dt_entry.configure(state="readonly")

        # Информация об источнике
        self.source_var.set(f"{data.source_name}\n" f"Отсчётов: {data.n}")

        # Обновление интерфейса
        self.plot_signals()
        self.plot_spectra()

        self.update_button_states()

        self.notebook.select(self.signal_tab)

        # Информация о дальнейших действиях
        if self.is_filter_current():
            self.status_var.set(
                "Сигнал успешно задан. Фильтр актуален. Можно выполнить фильтрацию."
            )

        else:
            self.status_var.set("Сигнал успешно задан. Рассчитайте параметры фильтра.")

    def choose_load_parameters(self) -> tuple[bool, str | None, float | None]:
        """Диалог настройки параметров загрузки сигнала."""

        dialog = tk.Toplevel(self.root)
        dialog.title("Параметры загрузки сигнала")
        dialog.resizable(False, False)
        dialog.transient(self.root)

        frame = ttk.Frame(dialog, padding=15)
        frame.pack(fill="both", expand=True)

        # Формат входного файла
        format_frame = ttk.LabelFrame(frame, text="Формат входного файла", padding=10)
        format_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(format_frame, text="Разделитель столбцов:").pack(
            anchor="w", pady=(0, 5)
        )

        delimiters = {
            "Автоматически": None,
            "Запятая": ",",
            "Точка с запятой": ";",
            "Пробел": " ",
            "Табуляция": "\t",
        }

        delimiter_var = tk.StringVar(value="Автоматически")

        ttk.Combobox(
            format_frame,
            textvariable=delimiter_var,
            values=list(delimiters.keys()),
            state="readonly",
            width=40,
        ).pack(fill="x")

        ttk.Label(
            format_frame,
            text=(
                "В автоматическом режиме используются запятые,\n"
                "точки с запятой и пробельные символы."
            ),
            foreground="gray",
        ).pack(anchor="w", pady=(5, 0))

        # Параметры дискретизации
        sampling_frame = ttk.LabelFrame(
            frame, text="Параметры дискретизации", padding=10
        )
        sampling_frame.pack(fill="x")

        auto_dt_var = tk.BooleanVar(value=True)
        dt_var = tk.StringVar(value=self.dt_var.get())

        def update_dt_state():
            """Изменение доступности поля интервала дискретизации."""

            if auto_dt_var.get():
                dt_entry.configure(state="disabled")
            else:
                dt_entry.configure(state="normal")

        ttk.Checkbutton(
            sampling_frame,
            text="Определить интервал дискретизации автоматически",
            variable=auto_dt_var,
            command=update_dt_state,
        ).pack(anchor="w", pady=(0, 10))

        ttk.Label(sampling_frame, text="Интервал дискретизации, с:").pack(
            anchor="w", pady=(0, 5)
        )

        dt_entry = ttk.Entry(sampling_frame, textvariable=dt_var)
        dt_entry.pack(fill="x")

        ttk.Label(
            sampling_frame,
            text="Допустимый диапазон: от 1 мкс до 1 с.",
            foreground="gray",
        ).pack(anchor="w", pady=(5, 0))

        ttk.Label(
            sampling_frame,
            text=(
                "Автоматический расчёт возможен, если файл\n"
                "содержит временные метки."
            ),
            foreground="gray",
        ).pack(anchor="w", pady=(5, 0))

        # Начальное состояние поля
        update_dt_state()

        # Результат диалогового окна
        result = {"accepted": False, "delimiter": None, "dt": None}

        def accept():
            """Подтверждение параметров загрузки."""

            try:
                if auto_dt_var.get():
                    dt = None
                else:
                    dt = parse_number(
                        float,
                        dt_var,
                        "Интервал дискретизации должен быть числом.",
                    )
                    dt = validate_dt(dt)

            except ValueError as error:
                messagebox.showerror("Ошибка параметров", str(error), parent=dialog)
                return

            result["accepted"] = True
            result["delimiter"] = delimiters[delimiter_var.get()]
            result["dt"] = dt

            dialog.destroy()

        # Кнопки управления
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=(12, 0))

        ttk.Button(
            buttons, text="Загрузить", command=accept, style="Accent.TButton"
        ).pack(side="right", padx=3)

        ttk.Button(buttons, text="Отмена", command=dialog.destroy).pack(
            side="right", padx=3
        )

        # Горячие клавиши
        dialog.bind("<Return>", lambda event: accept())
        dialog.bind("<Escape>", lambda event: dialog.destroy())

        # Модальное окно
        dialog.grab_set()

        self.root.wait_window(dialog)

        return result["accepted"], result["delimiter"], result["dt"]

    def load_signal_from_file(self):
        """Загрузка сигнала из файла."""

        file_path = filedialog.askopenfilename(
            parent=self.root,
            title="Выберите файл с сигналом",
            filetypes=[
                ("Файлы сигналов", "*.csv *.txt"),
                ("CSV-файлы", "*.csv"),
                ("Текстовые файлы", "*.txt"),
            ],
        )

        # Пользователь отменил выбор файла
        if not file_path:
            return

        # Запрос параметров загрузки
        accepted, delimiter, dt = self.choose_load_parameters()

        if not accepted:
            return

        try:
            # Загрузка сигнала
            data = load_signal(file_path, dt=dt, delimiter=delimiter)

            # Установка сигнала
            self.set_signal(
                SignalData(
                    time=data.time,
                    input_signal=data.signal,
                    dt=data.dt,
                    metadata=SignalMetadata(
                        source="file", file_path=str(file_path), delimiter=delimiter
                    ),
                    source_name=f"Файл: {Path(file_path).name}",
                )
            )

        except (ValueError, OSError, ArithmeticError) as error:
            messagebox.showerror("Ошибка загрузки файла", str(error), parent=self.root)
            self.status_var.set("Не удалось загрузить сигнал")

    def plot_signals(self):
        ax1, ax2, ax3 = self.signal_axes

        for ax in self.signal_axes:
            ax.clear()

        ax1.set_title("Исходный сигнал")
        ax2.set_title("Отфильтрованный сигнал")
        ax3.set_title("Сравнение сигналов")

        if self.input_signal is not None:
            # Исходный сигнал
            ax1.plot(self.time, self.input_signal, color="#64748b", linewidth=1)

            # Исходный сигнал на графике сравнения
            ax3.plot(
                self.time,
                self.input_signal,
                color="#64748b",
                alpha=0.6,
                label="Исходный сигнал",
            )

        else:
            ax1.text(
                0.5,
                0.5,
                "Сигнал не задан",
                transform=ax1.transAxes,
                ha="center",
                va="center",
            )

        if self.filtered_signal is not None:
            # Отфильтрованный сигнал
            ax2.plot(self.time, self.filtered_signal, color="#16a34a", linewidth=1.3)

            # Отфильтрованный сигнал на сравнении
            ax3.plot(
                self.time,
                self.filtered_signal,
                color="#16a34a",
                linewidth=1.3,
                label="Отфильтрованный сигнал",
            )

        else:
            ax2.text(
                0.5,
                0.5,
                "Фильтрация не выполнена",
                transform=ax2.transAxes,
                ha="center",
                va="center",
                color="gray",
            )

        # Настройка графиков
        for ax in self.signal_axes:
            ax.set_xlabel("Время, с")
            ax.set_ylabel("Амплитуда")
            ax.grid(True, alpha=0.3)

            if self.time is not None:
                ax.set_xlim(self.time[0], min(self.time[-1], self.time[0] + 0.5))

        if self.input_signal is not None:
            ax3.legend(fontsize=9)

        self.signal_canvas.draw_idle()

    @staticmethod
    def plot_stem_spectrum(ax, f, a, color, alpha=1.0, label=None):
        markerline, stemlines, baseline = ax.stem(
            f,
            a,
            markerfmt=" ",
            basefmt=" ",
            label=label,
        )

        # Настройка вертикальных линий
        stemlines.set_color(color)
        stemlines.set_linewidth(1.5)
        stemlines.set_alpha(alpha)

        # Скрытие базовой линии
        baseline.set_visible(False)

    def plot_spectra(self):
        ax1, ax2, ax3 = self.spectrum_axes

        for ax in self.spectrum_axes:
            ax.clear()

        ax1.set_title("Спектр исходного сигнала")
        ax2.set_title("Спектр отфильтрованного сигнала")
        ax3.set_title("Сравнение спектров")

        # Спектр исходного сигнала
        if self.f_before is not None:
            self.plot_stem_spectrum(
                ax1,
                self.f_before,
                self.a_before,
                color="#64748b",
            )

            self.plot_stem_spectrum(
                ax3,
                self.f_before,
                self.a_before,
                color="#64748b",
                alpha=0.6,
                label="До фильтрации",
            )

        else:
            ax1.text(
                0.5,
                0.5,
                "Сигнал не задан",
                transform=ax1.transAxes,
                ha="center",
                va="center",
            )

        # Спектр отфильтрованного сигнала
        if self.f_after is not None:
            self.plot_stem_spectrum(
                ax2,
                self.f_after,
                self.a_after,
                color="#16a34a",
            )

            self.plot_stem_spectrum(
                ax3,
                self.f_after,
                self.a_after,
                color="#16a34a",
                label="После фильтрации",
            )

        else:
            ax2.text(
                0.5,
                0.5,
                "Фильтрация не выполнена",
                transform=ax2.transAxes,
                ha="center",
                va="center",
                color="gray",
            )

        # Общий масштаб амплитуд
        amplitudes = []

        if self.a_before is not None:
            amplitudes.append(np.max(self.a_before))

        if self.a_after is not None:
            amplitudes.append(np.max(self.a_after))

        max_amplitude = max(amplitudes) if amplitudes else 1.0

        if max_amplitude <= 0:
            max_amplitude = 1.0

        show_filter_band = (
            self.butterworth is not None
            and self.signal_data is not None
            and np.isclose(
                self.butterworth.params.dt,
                self.signal_data.dt,
                rtol=1e-10,
                atol=0,
            )
        )

        # Настройка графиков
        for ax in self.spectrum_axes:
            ax.set_xlabel("Частота, Гц")
            ax.set_ylabel("Амплитуда")
            ax.set_ylim(0, 1.05 * max_amplitude)
            ax.grid(True, alpha=0.3)
            ax.set_axisbelow(True)

            if self.signal_dt is not None:
                ax.set_xlim(0, 1 / (2 * self.signal_dt))

            # Граница полосы пропускания
            if show_filter_band:
                ax.axvline(
                    self.butterworth.params.f_half,
                    color="#dc2626",
                    linestyle="--",
                    linewidth=0.8,
                )

                ax.axvspan(
                    self.butterworth.f_09,
                    self.butterworth.f_01,
                    color="orange",
                    alpha=0.12,
                    zorder=0,
                )

        if self.f_before is not None or self.f_after is not None:
            ax3.legend(fontsize=9)

        self.spectrum_canvas.draw_idle()

    def clear_signal(self) -> None:
        """Удаление текущего исходного сигнала."""

        # Удаление исходного сигнала
        self.signal_data = None

        # Удаление спектра исходного сигнала
        self.f_before = None
        self.a_before = None

        # Удаление результатов фильтрации
        self.reset_filter_result()

        # Разблокировка интервала дискретизации
        self.dt_entry.configure(state="normal")

        self.source_var.set("Сигнал не задан")

        # Обновление графиков
        self.plot_signals()
        self.plot_spectra()

        # Обновление состояния кнопки
        self.update_button_states()

        self.status_var.set("Текущий сигнал удалён")

    def reset_filter_result(self) -> None:
        """Удаление результатов фильтрации и анализа."""

        self.filter_result = None
        self.reset_analysis()

    def create_analysis_tab(self):
        self.analysis_tab = ttk.Frame(self.notebook, padding=10)

        self.notebook.add(self.analysis_tab, text="Анализ фильтрации")

        # Основные показатели
        metrics_frame = ttk.LabelFrame(
            self.analysis_tab, text="Показатели эффективности"
        )

        metrics_frame.pack(fill="x", pady=(0, 10))
        metrics_frame.columnconfigure(1, weight=1)
        metrics_frame.columnconfigure(3, weight=1)

        rows = [
            ("Мощность до:", "power_before"),
            ("Мощность после:", "power_after"),
            ("RMS до:", "rms_before"),
            ("RMS после:", "rms_after"),
            ("SNR до:", "snr_before"),
            ("SNR после:", "snr_after"),
            ("Снижение общей мощности:", "power_reduction"),
            ("Улучшение SNR:", "snr_improvement"),
            ("Мощность помех до:", "noise_power_before"),
            ("Мощность помех после:", "noise_power_after"),
            ("Подавление помех:", "noise_reduction"),
            ("Разрешение БПФ:", "fft_resolution"),
            ("Время фильтрации:", "processing_time"),
            ("Количество отсчётов:", "sample_count"),
        ]

        for i, (label, key) in enumerate(rows):
            row = i // 2
            column = (i % 2) * 2

            ttk.Label(metrics_frame, text=label).grid(
                row=row, column=column, sticky="w", padx=(5, 10), pady=4
            )

            ttk.Label(
                metrics_frame, textvariable=self.metric_vars[key], style="Result.TLabel"
            ).grid(row=row, column=column + 1, sticky="w", padx=(0, 15), pady=4)

        ttk.Label(
            self.analysis_tab,
            textvariable=self.analysis_info_var,
            style="Subtitle.TLabel",
            wraplength=800,
        ).pack(anchor="w", pady=(0, 10))

        # Анализ частотных составляющих
        frequency_frame = ttk.LabelFrame(
            self.analysis_tab, text="Анализ частотных составляющих"
        )

        frequency_frame.pack(fill="both", expand=True)

        controls = ttk.Frame(frequency_frame)
        controls.pack(fill="x", pady=(0, 10))

        ttk.Label(controls, text="Частота, Гц:").pack(side="left", padx=(0, 5))

        ttk.Entry(controls, textvariable=self.analysis_frequency_var, width=15).pack(
            side="left", padx=5
        )

        self.analyze_button = ttk.Button(
            controls,
            text="Добавить частоту",
            command=self.analyze_frequency,
            state="disabled",
        )

        self.analyze_button.pack(side="left", padx=5)

        self.clear_frequency_button = ttk.Button(
            controls, text="Очистить таблицу", command=self.clear_frequency_table
        )
        self.clear_frequency_button.pack(side="left", padx=5)

        # Таблица анализа
        table_frame = ttk.Frame(frequency_frame)
        table_frame.pack(fill="both", expand=True)

        columns = ("requested", "actual", "before", "after", "measured", "theoretical")

        self.frequency_table = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=8
        )

        headings = [
            "Задано, Гц",
            "БПФ, Гц",
            "Амплитуда до",
            "Амплитуда после",
            "Ослабление, дБ",
            "По АЧХ, дБ",
        ]

        for column, heading in zip(columns, headings):
            self.frequency_table.heading(column, text=heading)
            self.frequency_table.column(column, width=120, minwidth=80, anchor="center")

        scrollbar = ttk.Scrollbar(
            table_frame, orient="vertical", command=self.frequency_table.yview
        )

        self.frequency_table.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")

        self.frequency_table.pack(side="left", fill="both", expand=True)

        ttk.Label(
            frequency_frame,
            text=(
                "Измеренное ослабление определяется "
                "по спектрам сигналов. Теоретическое — "
                "по АЧХ рассчитанного фильтра."
            ),
            style="Subtitle.TLabel",
            wraplength=750,
        ).pack(anchor="w", pady=8)

    def update_filter_button_state(self) -> None:
        """Обновление доступности кнопки фильтрации."""

        ready = (
            self.signal_data is not None
            and self.is_filter_current()
            and self.filter_result is None
        )

        if ready:
            ready = np.isclose(
                self.signal_data.dt,
                self.butterworth.params.dt,
                rtol=1e-10,
                atol=0,
            )

        set_button_enabled(self.filter_button, bool(ready))

    @staticmethod
    def build_filter_result(
        signal: SignalData, butterworth: ButterworthFilter
    ) -> FilterResult:
        """Фильтрация сигнала и расчёт показателей."""

        # Рекурсивная фильтрация
        start_time = perf_counter()
        filtered_signal = filter_sos(signal.input_signal, butterworth.sos)
        processing_time = perf_counter() - start_time

        # Расчёт спектра
        frequencies, amplitudes = amplitude_spectrum(filtered_signal, signal.dt)

        # Оценка эффективности фильтрации
        metrics = calculate_filter_metrics(
            input_signal=signal.input_signal,
            filtered_signal=filtered_signal,
            sos=butterworth.sos,
            clean_signal=signal.clean_signal,
        )

        return FilterResult(
            filtered_signal=filtered_signal,
            frequencies=frequencies,
            amplitudes=amplitudes,
            metrics=metrics,
            processing_time=processing_time,
        )

    def process_signal(self) -> None:
        """Выполнение фильтрации текущего сигнала."""

        signal = self.signal_data
        butterworth = self.butterworth

        # Проверка наличия исходного сигнала
        if signal is None:
            messagebox.showwarning(
                "Внимание",
                "Сначала задайте исходный сигнал.",
                parent=self.root,
            )
            return

        # Проверка актуальности фильтра
        if butterworth is None or not self.is_filter_current():
            messagebox.showwarning(
                "Внимание",
                "Рассчитайте фильтр с текущими параметрами.",
                parent=self.root,
            )
            return

        # Проверка интервалов дискретизации
        if not np.isclose(
            signal.dt,
            butterworth.params.dt,
            rtol=1e-10,
            atol=0,
        ):
            messagebox.showerror(
                "Ошибка",
                "Интервалы дискретизации сигнала и фильтра не совпадают.",
                parent=self.root,
            )
            return

        # Повторная фильтрация не требуется
        if self.filter_result is not None:
            return

        try:
            self.status_var.set("Выполняется фильтрация сигнала...")

            self.root.configure(cursor="watch")
            self.root.update_idletasks()

            # Формирование результата
            result = self.build_filter_result(
                signal,
                butterworth,
            )

            # Сохранение результата
            self.filter_result = result

            # Обновление интерфейса
            self.plot_signals()
            self.plot_spectra()
            self.update_analysis_results()

            self.notebook.select(self.signal_tab)

            self.status_var.set(
                "Фильтрация успешно завершена. "
                f"Время: {result.processing_time:.6f} с."
            )

        except (ValueError, ArithmeticError) as error:
            self.reset_filter_result()

            self.plot_signals()
            self.plot_spectra()

            self.status_var.set("Ошибка фильтрации")

            messagebox.showerror("Ошибка фильтрации", str(error), parent=self.root)

        finally:
            self.root.configure(cursor="")
            self.update_button_states()

    def has_filter_result(self) -> bool:
        """Проверка наличия результатов фильтрации."""

        return (
            self.signal_data is not None
            and self.butterworth is not None
            and self.filter_result is not None
        )

    @staticmethod
    def format_metric(value, unit=""):
        if value is None:
            return "—"

        if np.isnan(value):
            return "Не определено"

        if np.isposinf(value):
            return f"+∞ {unit}".strip()

        if np.isneginf(value):
            return f"−∞ {unit}".strip()

        return f"{value:.8g} {unit}".strip()

    def update_analysis_results(self):
        if self.metrics is None:
            return

        units = {
            "power_reduction": "%",
            "noise_reduction": "%",
            "snr_before": "дБ",
            "snr_after": "дБ",
            "snr_improvement": "дБ",
        }

        for key, value in self.metrics.items():
            if key in self.metric_vars:
                unit = units.get(key, "")

                self.metric_vars[key].set(self.format_metric(value, unit))

        self.metric_vars["processing_time"].set(
            self.format_metric(self.processing_time, "с")
        )

        fft_resolution = 1 / (len(self.input_signal) * self.signal_dt)

        self.metric_vars["fft_resolution"].set(self.format_metric(fft_resolution, "Гц"))

        if self.clean_signal is None:
            self.analysis_info_var.set(
                "Исходный полезный сигнал неизвестен. "
                "Расчёт SNR и степени подавления "
                "помех недоступен."
            )

        else:
            self.analysis_info_var.set(
                "Показатели SNR рассчитаны с учётом фильтрации полезного сигнала."
            )

    def analyze_frequency(self):
        if (
            not self.has_filter_result()
            or self.f_before is None
            or self.a_before is None
        ):
            return

        try:
            # Частота, заданная пользователем
            frequency = parse_number(
                float, self.analysis_frequency_var, "Частота должна быть числом."
            )

            # Экспериментальное ослабление
            result = analyze_frequency_component(
                self.f_before, self.a_before, self.a_after, frequency
            )

            # Фактическая частота отсчёта БПФ
            actual_frequency = result["actual_frequency"]

            # Теоретическое ослабление по АЧХ
            response = self.butterworth.frequency_response([actual_frequency])[0]

            amplitude = abs(response)

            if amplitude == 0:
                theoretical_attenuation = np.inf

            else:
                theoretical_attenuation = -20 * np.log10(amplitude)

            result["theoretical_attenuation_db"] = theoretical_attenuation

            # Сохранение результата
            self.frequency_analysis.append(result)

            # Добавление строки в таблицу
            values = [
                self.format_metric(result["requested_frequency"]),
                self.format_metric(result["actual_frequency"]),
                self.format_metric(result["amplitude_before"]),
                self.format_metric(result["amplitude_after"]),
                self.format_metric(result["attenuation_db"]),
                self.format_metric(theoretical_attenuation),
            ]

            self.frequency_table.insert("", "end", values=values)

            self.update_button_states()

            self.status_var.set(
                f"Выполнен анализ частоты " f"{actual_frequency:.8g} Гц."
            )

        except (ValueError, ArithmeticError) as error:
            messagebox.showerror("Ошибка анализа частоты", str(error), parent=self.root)

    def reset_analysis(self) -> None:
        """Очистка интерфейса анализа фильтрации."""

        for variable in self.metric_vars.values():
            variable.set("—")

        self.clear_frequency_table(update_buttons=False)

        self.analysis_info_var.set("Фильтрация ещё не выполнена")

    def save_results(self):
        # Проверка готовности результатов
        if not self.has_filter_result():
            messagebox.showwarning(
                "Внимание",
                "Сначала необходимо выполнить фильтрацию сигнала.",
                parent=self.root,
            )
            return

        # Выбор папки
        base_directory = filedialog.askdirectory(
            parent=self.root, title="Выберите папку для сохранения результатов"
        )

        if not base_directory:
            return

        try:
            self.status_var.set("Выполняется сохранение результатов...")

            self.root.configure(cursor="watch")
            self.root.update_idletasks()

            # Графики для сохранения
            figures = {
                "signals.png": self.signal_canvas.figure,
                "spectra.png": self.spectrum_canvas.figure,
                "response.png": self.response_canvas.figure,
                "poles.png": self.poles_canvas.figure,
            }

            # Сохранение эксперимента
            directory = save_experiment(
                base_directory=base_directory,
                butterworth=self.butterworth,
                signal=self.signal_data,
                result=self.filter_result,
                amplitude_before=self.a_before,
                frequency_analysis=self.frequency_analysis,
                figures=figures,
            )

            self.status_var.set("Результаты успешно сохранены")

            # Сообщение об успешном сохранении
            open_folder = messagebox.askyesno(
                "Сохранение завершено",
                "Результаты эксперимента "
                "успешно сохранены.\n\n"
                f"Папка:\n{directory}\n\n"
                "Открыть папку с результатами?",
                parent=self.root,
            )

            if open_folder:
                self.open_results_directory(directory)

        except (ValueError, OSError, TypeError, ArithmeticError) as error:
            messagebox.showerror("Ошибка сохранения", str(error), parent=self.root)
            self.status_var.set("Ошибка сохранения результатов")

        finally:
            self.root.configure(cursor="")

    def open_results_directory(self, directory):
        directory = str(directory)

        try:
            if sys.platform.startswith("win"):
                os.startfile(directory)

            elif sys.platform == "darwin":
                subprocess.Popen(["open", directory])

            else:
                subprocess.Popen(["xdg-open", directory])

        except OSError as error:
            messagebox.showwarning(
                "Не удалось открыть папку",
                "Результаты сохранены, "
                "но открыть папку "
                "не удалось.\n\n"
                f"{directory}\n\n"
                f"{error}",
                parent=self.root,
            )
