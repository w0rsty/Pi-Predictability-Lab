# Безопасный AST-парсер математических выражений для mpmath (без eval/exec)
import ast
import operator
from typing import Any

import mpmath as mp
import numpy as np

MAX_EXPR_LEN = 160
MAX_AST_DEPTH = 12
MAX_POWER_ABS = 20.0
MIN_LENGTH = 100
MAX_LENGTH = 50_000
MAX_SLOW_CONST_LENGTH = 2_500
MAX_ABS_STR = "1e5000"
SLOW_CONSTANTS = frozenset({"khinchin", "euler", "catalan"})


class SafeMathError(ValueError):
    """Ошибка разбора или вычисления пользовательской формулы."""


def _collect_names(node: ast.AST) -> set[str]:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def _ensure_real_finite(ctx: mp.MPContext, val: Any) -> Any:
    if isinstance(val, (complex, ctx.mpc)) or (hasattr(val, "imag") and val.imag != 0):
        raise SafeMathError("Выражение дало комплексное значение")
    if not ctx.isfinite(val):
        raise SafeMathError("Выражение дало бесконечное значение или NaN")
    if abs(val) > ctx.mpf(MAX_ABS_STR):
        raise SafeMathError("Промежуточное значение превысило допустимый порядок 1e5000")
    return val


def _const_map(ctx: mp.MPContext) -> dict[str, Any]:
    # Все константы вычисляем внутри изолированного контекста заданной точности
    return {
        "pi": lambda: ctx.pi,
        "e": lambda: ctx.e,
        "phi": lambda: (ctx.mpf(1) + ctx.sqrt(5)) / 2,
        "euler": lambda: ctx.euler,
        "catalan": lambda: ctx.catalan,
        "khinchin": lambda: ctx.khinchin,
    }


def _safe_exp(ctx: mp.MPContext, x: Any) -> Any:
    if abs(x) > 500:
        raise SafeMathError("Аргумент exp(x) ограничен |x| <= 500")
    return ctx.exp(x)


def _safe_trig(fn: Any, x: Any, name: str) -> Any:
    if abs(x) > 1e6:
        raise SafeMathError(f"Аргумент {name}(x) ограничен |x| <= 1e6")
    return fn(x)


def _func_map(ctx: mp.MPContext) -> dict[str, Any]:
    return {
        "sqrt": ctx.sqrt,
        "sin": lambda x: _safe_trig(ctx.sin, x, "sin"),
        "cos": lambda x: _safe_trig(ctx.cos, x, "cos"),
        "tan": lambda x: _safe_trig(ctx.tan, x, "tan"),
        "exp": lambda x: _safe_exp(ctx, x),
        "log": ctx.log,
        "ln": ctx.log,
        "abs": ctx.fabs,
        "frac": lambda x: x - ctx.floor(x),
    }


_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(
    node: ast.AST,
    depth: int,
    ctx: mp.MPContext,
    consts: dict[str, Any],
    funcs: dict[str, Any],
) -> Any:
    if depth > MAX_AST_DEPTH:
        raise SafeMathError(f"Превышена допустимая глубина выражения ({MAX_AST_DEPTH})")

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, depth + 1, ctx, consts, funcs)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise SafeMathError("Разрешены только вещественные числовые константы")
        if abs(float(node.value)) > 1e6:
            raise SafeMathError("Числовая константа превышает допустимый предел 1e6")
        return ctx.mpf(str(node.value))

    if isinstance(node, ast.Name):
        fn_const = consts.get(node.id)
        if fn_const is None:
            raise SafeMathError(f"Неразрешённый идентификатор: '{node.id}'")
        return _ensure_real_finite(ctx, fn_const())

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise SafeMathError("Неподдерживаемая унарная операция")
        val = _eval_ast_node(node.operand, depth + 1, ctx, consts, funcs)
        return _ensure_real_finite(ctx, op_fn(val))

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, depth + 1, ctx, consts, funcs)
        right = _eval_ast_node(node.right, depth + 1, ctx, consts, funcs)
        if isinstance(node.op, ast.Pow):
            if abs(float(right)) > MAX_POWER_ABS:
                raise SafeMathError(f"Показатель степени ограничен |p| <= {int(MAX_POWER_ABS)}")
            if left == 0 and right <= 0:
                raise SafeMathError("Возведение нуля в неположительную степень")
            return _ensure_real_finite(ctx, left**right)
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise SafeMathError("Неподдерживаемая бинарная операция")
        if isinstance(node.op, ast.Div) and right == 0:
            raise SafeMathError("Деление на ноль")
        return _ensure_real_finite(ctx, op_fn(left, right))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise SafeMathError("Разрешены только простые вызовы функций белого списка")
        fn = funcs.get(node.func.id)
        if fn is None:
            raise SafeMathError(f"Функция '{node.func.id}' не входит в белый список")
        if len(node.args) != 1:
            raise SafeMathError(f"Функция '{node.func.id}' принимает ровно 1 аргумент")
        arg = _eval_ast_node(node.args[0], depth + 1, ctx, consts, funcs)
        if node.func.id == "sqrt" and arg < 0:
            raise SafeMathError("Квадратный корень из отрицательного числа не поддерживается")
        if node.func.id in ("log", "ln") and arg <= 0:
            raise SafeMathError("Логарифм определён только для положительных значений")
        return _ensure_real_finite(ctx, fn(arg))

    raise SafeMathError(f"Запрещённый узел синтаксиса: {type(node).__name__}")


def validate_formula_ast(expression: str) -> ast.Expression:
    """Проверяет выражение AST-парсером до вычисления (отсекает любые инъекции)."""
    cleaned = expression.strip()
    if not cleaned or len(cleaned) > MAX_EXPR_LEN:
        raise SafeMathError(f"Длина формулы должна быть от 1 до {MAX_EXPR_LEN} символов")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise SafeMathError(f"Синтаксическая ошибка в выражении: {exc.msg}") from exc
    return tree


def evaluate_formula_digits(expression: str, length: int, radix: int = 10) -> np.ndarray:
    """Вычисляет дробные цифры выражения в изолированном контексте mpmath."""
    if radix not in (2, 10, 16):
        raise SafeMathError(f"Для mpmath поддерживаются только radix in {{2, 10, 16}}, получено {radix}")
    if not (MIN_LENGTH <= int(length) <= MAX_LENGTH):
        raise SafeMathError(f"Длина length должна быть в [{MIN_LENGTH}, {MAX_LENGTH}]")

    n = int(length)
    tree = validate_formula_ast(expression)
    used_slow = SLOW_CONSTANTS & _collect_names(tree)
    if used_slow and n > MAX_SLOW_CONST_LENGTH:
        names = ", ".join(sorted(used_slow))
        raise SafeMathError(
            f"Для медленных констант ({names}) длина ограничена length <= {MAX_SLOW_CONST_LENGTH}"
        )

    # Локальный MPContext не трогает глобальное состояние mpmath между потоками FastAPI
    ctx = mp.MPContext()
    consts = _const_map(ctx)
    funcs = _func_map(ctx)

    if radix == 10:
        ctx.dps = n + 48
        val = _eval_ast_node(tree, 0, ctx, consts, funcs)
        frac = abs(val) - ctx.floor(abs(val))
        if frac == 0:
            return np.zeros(n, dtype=np.uint8)
        # Сдвиг +1 гарантирует отсутствие научной записи при малых дробях (0.000...)
        s = ctx.nstr(ctx.mpf(1) + frac, n + 20, strip_zeros=False)
        if "." not in s:
            raise SafeMathError("Не удалось извлечь дробную часть")
        frac_str = s.split(".", 1)[1][:n]
        if len(frac_str) < n:
            frac_str = frac_str.ljust(n, "0")
        return (np.frombuffer(frac_str.encode("ascii"), dtype=np.uint8) - ord("0")).copy()

    bits_per_digit = 1 if radix == 2 else 4
    ctx.prec = n * bits_per_digit + 128
    val = _eval_ast_node(tree, 0, ctx, consts, funcs)
    frac = abs(val) - ctx.floor(abs(val))
    if frac == 0:
        return np.zeros(n, dtype=np.uint8)
    scaled = int(ctx.ldexp(frac, n * bits_per_digit))

    if radix == 2:
        raw_str = f"{scaled:0{n}b}"[-n:]
        return (np.frombuffer(raw_str.encode("ascii"), dtype=np.uint8) - ord("0")).copy()

    raw_str = f"{scaled:0{n}x}"[-n:]
    raw_bytes = np.frombuffer(raw_str.encode("ascii"), dtype=np.uint8)
    return np.where(raw_bytes <= ord("9"), raw_bytes - ord("0"), raw_bytes - ord("a") + 10).astype(np.uint8)
