"""Bounded AST interpreter for executable attention-head programs (#3249).

Walks a whitelisted Python AST with a fixed step budget. No ``exec``, ``eval``, imports,
attribute writes, or dunder lookups are permitted.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable, Sequence
from typing import Any


class ProgramError(ValueError):
    """Raised when a head program fails parsing, validation, execution or shape checks."""


_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

_BUILTINS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "exp": math.exp,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "log": math.log,
    "max": max,
    "min": min,
    "range": range,
    "sqrt": math.sqrt,
    "str": str,
    "sum": sum,
    "zip": zip,
}

_METHODS: dict[type, frozenset[str]] = {
    str: frozenset(
        {
            "endswith",
            "isalnum",
            "isalpha",
            "isdigit",
            "islower",
            "isspace",
            "isupper",
            "lower",
            "lstrip",
            "rstrip",
            "split",
            "startswith",
            "strip",
            "upper",
        }
    ),
    list: frozenset({"append"}),
    dict: frozenset({"get"}),
}


class _Return(Exception):
    """Control-flow signal carrying a function's return value out of nested blocks."""

    def __init__(self, value: Any) -> None:
        """Store the returned value.

        Args:
            value: Object returned by the evaluated ``return`` statement.
        """
        super().__init__()
        self.value = value


class _Break(Exception):
    """Control-flow signal for ``break`` inside a ``for`` loop."""


class _Continue(Exception):
    """Control-flow signal for ``continue`` inside a ``for`` loop."""


def _apply_binop(op_node: ast.operator, left: Any, right: Any) -> Any:
    """Apply one whitelisted binary operator.

    Args:
        op_node: Binary operator AST node.
        left: Left operand.
        right: Right operand.

    Returns:
        The result of ``left op right``.

    Raises:
        ProgramError: The operator is unsupported or raises ``ZeroDivisionError``.
    """
    op = _BIN_OPS.get(type(op_node))
    if op is None:
        raise ProgramError(f"unsupported binary operator: {type(op_node).__name__}")
    try:
        return op(left, right)
    except ZeroDivisionError as exc:
        raise ProgramError("division by zero") from exc


class Evaluator:
    """Bounded AST interpreter for one ``predict_attention(tokens)`` function."""

    def __init__(self, env: dict[str, Any], max_steps: int) -> None:
        """Initialise the interpreter with local bindings and a step budget.

        Args:
            env: Initial local variable mapping for the function scope.
            max_steps: Maximum AST evaluations allowed before aborting.
        """
        self.env = env
        self.steps = 0
        self.max_steps = max_steps

    def _tick(self) -> None:
        """Charge one evaluation step and abort if the budget is exhausted.

        Raises:
            ProgramError: The program exceeded ``max_steps``.
        """
        self.steps += 1
        if self.steps > self.max_steps:
            raise ProgramError(f"program exceeded step limit ({self.max_steps})")

    def run_body(self, stmts: Sequence[ast.stmt]) -> Any:
        """Execute ``stmts`` and return the value passed to ``return`` (or ``None``).

        Args:
            stmts: Function body statements.

        Returns:
            Returned Python object, or ``None`` if no ``return`` executed.

        Examples:
            >>> import ast
            >>> Evaluator({"x": 2}, 10).run_body(ast.parse("return x + 1").body)
            3
        """
        try:
            self.exec_block(stmts)
        except _Return as ret:
            return ret.value
        return None

    def exec_block(self, stmts: Sequence[ast.stmt]) -> None:
        """Execute a sequence of statements in order.

        Args:
            stmts: AST statements to execute.

        Examples:
            >>> import ast
            >>> ev = Evaluator({}, 10)
            >>> ev.exec_block(ast.parse("x = 4").body)
            >>> ev.env["x"]
            4
        """
        for stmt in stmts:
            self.exec_stmt(stmt)

    def exec_stmt(self, stmt: ast.stmt) -> None:
        """Execute one supported AST statement.

        Args:
            stmt: Statement node to evaluate.

        Raises:
            ProgramError: The statement kind is not in the supported subset.
            _Return: A ``return`` statement evaluated.
            _Break: A ``break`` statement evaluated.
            _Continue: A ``continue`` statement evaluated.

        Examples:
            >>> import ast
            >>> ev = Evaluator({}, 10)
            >>> ev.exec_stmt(ast.parse("x = 2").body[0])
            >>> ev.env["x"]
            2
        """
        self._tick()
        # Dispatch only whitelisted statement nodes so imports and definitions cannot run.
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ProgramError("chained assignment is not supported")
            self._assign(stmt.targets[0], self.eval_expr(stmt.value))
        elif isinstance(stmt, ast.AugAssign):
            val = _apply_binop(stmt.op, self.eval_expr(stmt.target), self.eval_expr(stmt.value))
            self._assign(stmt.target, val)
        elif isinstance(stmt, ast.If):
            branch = stmt.body if self.eval_expr(stmt.test) else stmt.orelse
            self.exec_block(branch)
        elif isinstance(stmt, ast.For):
            self._exec_for(stmt)
        elif isinstance(stmt, ast.Return):
            raise _Return(None if stmt.value is None else self.eval_expr(stmt.value))
        elif isinstance(stmt, ast.Break):
            raise _Break
        elif isinstance(stmt, ast.Continue):
            raise _Continue
        elif isinstance(stmt, ast.Expr):
            self.eval_expr(stmt.value)
        elif not isinstance(stmt, ast.Pass):
            raise ProgramError(f"unsupported statement: {type(stmt).__name__}")

    def _exec_for(self, stmt: ast.For) -> None:
        """Execute a ``for`` loop without ``else`` clauses.

        Args:
            stmt: Loop statement node.

        Raises:
            ProgramError: The loop has an ``orelse`` clause.
        """
        if stmt.orelse:
            raise ProgramError("for-else is not supported")
        for item in self.eval_expr(stmt.iter):
            self._tick()
            self._assign(stmt.target, item)
            try:
                self.exec_block(stmt.body)
            except _Break:
                break
            except _Continue:
                continue

    def _assign(self, target: ast.expr, value: Any) -> None:
        """Bind a variable, tuple unpacking target, or subscript slot.

        Args:
            target: Left-hand AST target expression.
            value: Value to store at ``target``.

        Raises:
            ProgramError: The assignment target is unsupported or unpacking fails.
        """
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        elif isinstance(target, ast.Tuple):
            items = list(value)
            if len(items) != len(target.elts):
                raise ProgramError("tuple unpacking length mismatch")
            for elt, item in zip(target.elts, items, strict=True):
                self._assign(elt, item)
        elif isinstance(target, ast.Subscript):
            container = self.eval_expr(target.value)
            index = self.eval_expr(target.slice)
            container[index] = value
        else:
            raise ProgramError(f"unsupported assignment target: {type(target).__name__}")

    def eval_expr(self, node: ast.expr) -> Any:
        """Evaluate one supported AST expression.

        Args:
            node: Expression node to evaluate.

        Returns:
            The evaluated Python value.

        Raises:
            ProgramError: The expression kind or identifier is unsupported.

        Examples:
            >>> import ast
            >>> Evaluator({"a": 3}, 10).eval_expr(ast.parse("a * 2", mode="eval").body)
            6
        """
        self._tick()
        # Handle literal and primitive expression nodes first, then delegate compound forms.
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            raise ProgramError(f"unknown name: {node.id}")
        if isinstance(node, ast.List):
            return [self.eval_expr(e) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self.eval_expr(e) for e in node.elts)
        if isinstance(node, ast.Dict):
            return {
                self.eval_expr(k): self.eval_expr(v)
                for k, v in zip(node.keys, node.values, strict=True)
                if k is not None
            }
        if isinstance(node, ast.BinOp):
            return _apply_binop(node.op, self.eval_expr(node.left), self.eval_expr(node.right))
        if isinstance(node, ast.UnaryOp):
            op = _UNARY_OPS.get(type(node.op))
            if op is None:
                raise ProgramError(f"unsupported unary operator: {type(node.op).__name__}")
            return op(self.eval_expr(node.operand))
        return self._eval_compound(node)

    def _eval_compound(self, node: ast.expr) -> Any:
        """Evaluate boolean, comparison, conditional, subscript, comprehension and call nodes.

        Args:
            node: Compound expression node.

        Returns:
            The evaluated Python value.

        Raises:
            ProgramError: The expression kind is unsupported.
        """
        if isinstance(node, ast.BoolOp):
            return self._eval_boolop(node)
        if isinstance(node, ast.Compare):
            return self._eval_compare(node)
        if isinstance(node, ast.IfExp):
            branch = node.body if self.eval_expr(node.test) else node.orelse
            return self.eval_expr(branch)
        if isinstance(node, ast.Subscript):
            return self.eval_expr(node.value)[self._eval_slice(node.slice)]
        if isinstance(node, ast.ListComp):
            return self._eval_listcomp(node)
        if isinstance(node, ast.Call):
            return self._eval_call(node)
        raise ProgramError(f"unsupported expression: {type(node).__name__}")

    def _eval_boolop(self, node: ast.BoolOp) -> Any:
        """Short-circuit evaluate ``and`` or ``or``.

        Args:
            node: Boolean operation node.

        Returns:
            The short-circuiting operand value.
        """
        is_and = isinstance(node.op, ast.And)
        val: Any = None  # pragma: no mutate, equivalent: BoolOp.values has at least 2 items
        for expr in node.values:
            val = self.eval_expr(expr)
            if (not val) if is_and else bool(val):
                return val
        return val

    def _eval_compare(self, node: ast.Compare) -> bool:
        """Evaluate a chained comparison expression.

        Args:
            node: Comparison node.

        Returns:
            True when every comparison link holds.

        Raises:
            ProgramError: A comparison operator is unsupported.
        """
        left = self.eval_expr(node.left)
        for op_node, comp in zip(node.ops, node.comparators, strict=True):
            op = _CMP_OPS.get(type(op_node))
            if op is None:
                raise ProgramError(f"unsupported comparison: {type(op_node).__name__}")
            right = self.eval_expr(comp)
            if not op(left, right):
                return False
            left = right
        return True

    def _eval_slice(self, node: ast.expr) -> Any:
        """Evaluate a subscript index or slice object.

        Args:
            node: Subscript slice node.

        Returns:
            An index value or Python ``slice``.
        """
        if isinstance(node, ast.Slice):
            lower = None if node.lower is None else self.eval_expr(node.lower)
            upper = None if node.upper is None else self.eval_expr(node.upper)
            step = None if node.step is None else self.eval_expr(node.step)
            return slice(lower, upper, step)
        return self.eval_expr(node)

    def _eval_listcomp(self, node: ast.ListComp) -> list[Any]:
        """Evaluate a single-generator list comprehension in a copied scope.

        Args:
            node: List comprehension node.

        Returns:
            The constructed list.

        Raises:
            ProgramError: The comprehension uses multiple generators.
        """
        if len(node.generators) != 1:
            raise ProgramError("multi-generator list comprehensions are not supported")
        gen = node.generators[0]
        saved = dict(self.env)
        out: list[Any] = []
        try:
            for item in self.eval_expr(gen.iter):
                self._tick()
                self._assign(gen.target, item)
                if all(self.eval_expr(cond) for cond in gen.ifs):
                    out.append(self.eval_expr(node.elt))
        finally:
            self.env = saved
        return out

    def _eval_call(self, node: ast.Call) -> Any:
        """Evaluate a whitelisted builtin function or safe method call.

        Args:
            node: Call node.

        Returns:
            The call's return value.

        Raises:
            ProgramError: The callable or keyword arguments are not permitted.
        """
        if node.keywords:
            raise ProgramError("keyword arguments are not supported")
        args = [self.eval_expr(a) for a in node.args]
        if isinstance(node.func, ast.Name):
            fn = _BUILTINS.get(node.func.id)
            if fn is None:
                raise ProgramError(f"function not allowed: {node.func.id}")
            return fn(*args)
        if isinstance(node.func, ast.Attribute):
            obj = self.eval_expr(node.func.value)
            allowed = _METHODS.get(type(obj), frozenset())
            if node.func.attr not in allowed:
                raise ProgramError(f"method not allowed: {type(obj).__name__}.{node.func.attr}")
            return getattr(obj, node.func.attr)(*args)
        raise ProgramError("only named functions and safe methods can be called")
