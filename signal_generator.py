import ast
import operator

import numpy as np
from numpy.typing import ArrayLike

# Разрешённые математические функции
ALLOWED_FUNCTIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "abs": np.abs,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sign": np.sign,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
}

# Разрешённые бинарные операции
ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: np.power,
    ast.Mod: operator.mod,
}

# Разрешённые унарные операции
ALLOWED_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def create_time_array(dt: float, n: int) -> np.ndarray:
    """Формирование массива времени."""

    if not np.isfinite(dt) or not 1e-6 <= dt <= 1:
        raise ValueError("Интервал дискретизации должен быть от 1 мкс до 1 с.")

    if n < 2:
        raise ValueError("Сигнал должен содержать не менее двух отсчётов.")

    if n > 1_000_000:
        raise ValueError("Количество отсчётов не должно превышать 1 000 000.")

    # Формирование временной сетки
    t = np.arange(n, dtype=np.float64) * dt

    return t


def generate_noise(
    n: int,
    std: float = 0.2,
    noise_type: str = "gaussian",
    seed: int | None = None,
) -> np.ndarray:
    """Генерация случайного шума."""
    if n <= 0:
        raise ValueError("Количество отсчётов должно быть положительным целым числом.")

    if not np.isfinite(std) or std < 0:
        raise ValueError("СКО шума должно быть неотрицательным числом.")

    if seed is not None and (not isinstance(seed, int) or seed < 0):
        raise ValueError("Seed должен быть неотрицательным целым числом.")

    rng = np.random.default_rng(seed)

    # Гауссовский шум
    if noise_type == "gaussian":
        noise = rng.normal(loc=0.0, scale=std, size=n)

    # Равномерный шум
    elif noise_type == "uniform":
        a = np.sqrt(3) * std
        noise = rng.uniform(low=-a, high=a, size=n)

    else:
        raise ValueError("Неизвестный вид шума.")

    return noise


def evaluate_node(node, variables):
    """Вычисление разрешённого элемента выражения."""
    # Числовая константа
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float):
            return float(node.value)

        raise ValueError("Допускаются только числовые константы.")

    # Переменная или математическая константа
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]

        raise ValueError(f"Неизвестная переменная: {node.id}")

    # Бинарная операция
    if isinstance(node, ast.BinOp):
        operation = ALLOWED_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Недопустимая математическая операция.")

        left = evaluate_node(node.left, variables)
        right = evaluate_node(node.right, variables)

        return operation(left, right)

    # Унарная операция
    if isinstance(node, ast.UnaryOp):
        operation = ALLOWED_UNARY_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Недопустимая унарная операция.")

        value = evaluate_node(node.operand, variables)

        return operation(value)

    # Вызов математической функции
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Недопустимый вызов функции.")

        function = ALLOWED_FUNCTIONS.get(node.func.id)

        if function is None:
            raise ValueError(f"Неизвестная функция: {node.func.id}")

        if node.keywords:
            raise ValueError("Именованные аргументы не поддерживаются.")

        arguments = [evaluate_node(arg, variables) for arg in node.args]

        return function(*arguments)

    raise ValueError("Выражение содержит недопустимые элементы.")


def generate_expression(t: ArrayLike, expression: str) -> np.ndarray:
    """Генерация сигнала по математическому выражению."""
    t = np.asarray(t, dtype=np.float64)

    if t.ndim != 1 or t.size == 0:
        raise ValueError("Некорректный массив времени.")

    if not expression.strip():
        raise ValueError("Математическое выражение не задано.")

    if len(expression) > 500:
        raise ValueError("Математическое выражение слишком длинное.")

    variables = {"t": t, "pi": np.pi, "e": np.e}

    try:
        tree = ast.parse(expression, mode="eval")

        if sum(1 for _ in ast.walk(tree)) > 200:
            raise ValueError("Выражение слишком сложное.")

        with np.errstate(all="ignore"):
            result = evaluate_node(tree.body, variables)

        result = np.asarray(result, dtype=np.float64)

        # Если выражение задаёт константу
        if result.ndim == 0:
            result = np.full_like(t, float(result))

        if result.shape != t.shape:
            raise ValueError("Размер сигнала не соответствует размеру временной сетки.")

        if not np.all(np.isfinite(result)):
            raise ValueError("Выражение приводит к появлению недопустимых значений.")

        return result

    except (
        SyntaxError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
        RecursionError,
    ) as error:
        raise ValueError(f"Ошибка математического выражения: {error}") from error
