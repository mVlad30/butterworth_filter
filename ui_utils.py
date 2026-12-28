import tkinter as tk
from tkinter import ttk


def parse_number[T: (int, float)](
    number_type: type[T], var: tk.StringVar, error: str | None = None
) -> T:
    try:
        return number_type(var.get().strip().replace(",", "."))
    except ValueError as e:
        raise ValueError(error or str(e)) from e


def set_button_enabled(button: ttk.Button, enabled: bool) -> None:
    """Установка доступности кнопки."""

    button.state(["!disabled"] if enabled else ["disabled"])


def create_scrollable_frame(parent, width=350):
    # Внешний контейнер
    container = ttk.Frame(parent)
    container.columnconfigure(0, weight=1)
    container.rowconfigure(0, weight=1)

    # Холст для прокрутки
    canvas = tk.Canvas(
        container,
        width=width,
        highlightthickness=0,
        borderwidth=0,
        background=ttk.Style().lookup("TFrame", "background"),
    )

    canvas.grid(row=0, column=0, sticky="nsew")

    # Вертикальная полоса прокрутки
    scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
    scrollbar.grid(row=0, column=1, sticky="ns", padx=(5, 0))

    canvas.configure(yscrollcommand=scrollbar.set)

    # Внутренний контейнер для элементов управления
    content = ttk.Frame(canvas)

    content_id = canvas.create_window((0, 0), window=content, anchor="nw")

    # Обновление области прокрутки
    def update_scrollregion(_event=None):
        canvas.configure(scrollregion=canvas.bbox("all"))

        if content.winfo_reqheight() > canvas.winfo_height():
            scrollbar.grid()
        else:
            scrollbar.grid_remove()
            canvas.yview_moveto(0)

    content.bind("<Configure>", update_scrollregion)

    # Подгонка ширины содержимого под ширину холста
    def resize_content(event):
        canvas.itemconfigure(content_id, width=event.width)
        canvas.after_idle(update_scrollregion, event)

    canvas.bind("<Configure>", resize_content)

    # Прокрутка колесиком мыши
    def on_mousewheel(event):
        # Проверяем необходимость прокрутки
        if content.winfo_reqheight() <= canvas.winfo_height():
            return None

        # Linux
        if getattr(event, "num", None) == 4:
            canvas.yview_scroll(-1, "units")

        elif getattr(event, "num", None) == 5:
            canvas.yview_scroll(1, "units")

        # Windows и macOS
        elif event.delta != 0:
            direction = -1 if event.delta > 0 else 1
            canvas.yview_scroll(direction, "units")

        return "break"

    # Привязка прокрутки ко всем элементам левой панели
    def bind_mousewheel(widget):
        widget.bind("<MouseWheel>", on_mousewheel, add="+")
        widget.bind("<Button-4>", on_mousewheel, add="+")
        widget.bind("<Button-5>", on_mousewheel, add="+")

        for child in widget.winfo_children():
            bind_mousewheel(child)

    # Выполняем привязку после создания элементов
    container.after_idle(lambda: bind_mousewheel(container))

    return container, content
