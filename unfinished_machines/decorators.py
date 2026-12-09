"""Decorators: record a function as a tool call, a task, or a whole turn.

    @um.tool
    def lookup_order(order_id: str) -> dict: ...

    @um.interaction("support_agent", input_arg="message")
    def answer(user_id: str, message: str) -> str: ...

`tool` and `task` record a span when a turn is current and otherwise just call
the function. They work on plain and `async` functions.
"""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Any, Callable

from .interaction import Interaction, current_interaction
from .tracing import WHOLE, text

log = logging.getLogger("unfinished_machines")


def current() -> Interaction | None:
    """The interaction that is current in this thread or task, if any."""
    return current_interaction.get()


def _arguments(fn: Callable[..., Any], args: tuple, kwargs: dict) -> dict[str, Any]:
    """The call's arguments by name, without `self` or `cls`."""
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
        return {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
    except Exception:  # noqa: BLE001
        return {"args": list(args), "kwargs": kwargs}


def _step(kind: str, arg: Any, name: str | None) -> Any:
    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        label = name or getattr(fn, "__name__", kind)

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def run_async(*args: Any, **kwargs: Any) -> Any:
                turn = current_interaction.get()
                if turn is None:
                    return await fn(*args, **kwargs)
                with turn._span(kind, label, _arguments(fn, args, kwargs)) as call:
                    result = await fn(*args, **kwargs)
                    call.set_output(result)
                    return result
            return run_async

        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            turn = current_interaction.get()
            if turn is None:
                return fn(*args, **kwargs)
            with turn._span(kind, label, _arguments(fn, args, kwargs)) as call:
                result = fn(*args, **kwargs)
                call.set_output(result)
                return result
        return run

    if callable(arg):            # used bare: @tool
        return decorate(arg)
    name = name or arg           # used with a name: @tool("search")
    return decorate


def tool(arg: Any = None, *, name: str | None = None) -> Any:
    """Record each call of the function as a tool call of the current turn.
    The arguments are the input and the return value is the output. An
    exception marks the call as failed and is re-raised."""
    return _step("tool", arg, name)


def task(arg: Any = None, *, name: str | None = None) -> Any:
    """Like `tool`, for a step that is not a tool call, such as a sub-agent."""
    return _step("task", arg, name)


def interaction(event: str, *, user_id: str | None = None, user_id_arg: str = "user_id",
                input_arg: str | None = None, convo_id_arg: str | None = None,
                client: Any = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Record each call of the function as one turn.

    The user ID is `user_id`, or the argument named by `user_id_arg`. The input
    is the argument named by `input_arg`. The return value is the output. An
    exception is recorded on the event and re-raised.
    """
    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        def begin(args: tuple, kwargs: dict) -> Interaction:
            try:
                from . import _default

                given = _arguments(fn, args, kwargs)
                value = given.get(input_arg) if input_arg else None
                convo = given.get(convo_id_arg) if convo_id_arg else None
                return (client or _default()).begin(
                    str(user_id if user_id is not None else given.get(user_id_arg, "")), event,
                    input=None if value is None else text(value, WHOLE),
                    convo_id=None if convo is None else str(convo))
            except Exception:
                log.warning("could not begin a turn for %s", event, exc_info=True)
                return Interaction(None, "", {})

        def end(turn: Interaction, result: Any) -> None:
            turn.finish(output=None if result is None else text(result, WHOLE))

        def failed(turn: Interaction, exc: BaseException) -> None:
            turn.set_property("error", f"{type(exc).__name__}: {exc}"[:2000])
            turn.finish()

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def run_async(*args: Any, **kwargs: Any) -> Any:
                turn = begin(args, kwargs)
                try:
                    result = await fn(*args, **kwargs)
                except BaseException as exc:
                    failed(turn, exc)
                    raise
                end(turn, result)
                return result
            return run_async

        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            turn = begin(args, kwargs)
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                failed(turn, exc)
                raise
            end(turn, result)
            return result
        return run
    return decorate
