import ast

try:
    from triton.language.extra import libdevice
except Exception:  # no triton (e.g. Ascend device)
    class _LibDeviceStub:
        def __getattr__(self, name):
            def _missing(*args, **kwargs):
                raise RuntimeError("libdevice.%s requires triton" % name)
            return _missing
    libdevice = _LibDeviceStub()

from ninetoothed.symbol import Symbol

__all__ = ["libdevice"]

LANGUAGE = "ninetoothed.language"


def call(func, *args, **kwargs):
    return Symbol(
        ast.Call(
            func=attribute(func).node,
            args=[Symbol(arg).node for arg in args],
            keywords=[
                ast.keyword(arg=kwarg, value=Symbol(kwargs[kwarg]).node)
                for kwarg in kwargs
            ],
        )
    )


def attribute(attr):
    return Symbol(ast.parse(f"{LANGUAGE}.{attr}", mode="eval").body)
