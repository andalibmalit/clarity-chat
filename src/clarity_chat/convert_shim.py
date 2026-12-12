"""Runs inside llama.cpp's converter environment (not Clarity's).

Usage: python -I convert_shim.py VERSIONS_JSON CONVERTER [converter args...]

Writes the environment's Python version and every installed package to VERSIONS_JSON,
then runs CONVERTER as `__main__`. The recorded versions are the ones that converted: a
package installed twice (uv's overlay, and the environment under it) is recorded as the
one Python imports, the first on sys.path.

The converter runs no model repo's code. Every code load in transformers goes through two
functions in its dynamic_module_utils, called by their module names: the shim replaces
both before the converter starts. A replacement records the refusal, then raises an
exception `except Exception` doesn't catch. Whenever one was refused the shim exits with
REFUSED, whatever the converter did next, and fetch turns that into its own sentence.

A pickle can run code too. Some tokenizers at the transformers llama.cpp pins unpickle bytes
made from a model's tokenizer.json, so pickle.load and pickle.loads build only the classes
those pickles name: a class of tokenizers' pre-tokenizers or decoders, by its plain name. Any
other global is refused the same way, a dotted name included, which would reach whatever the
module imports. torch.load with weights_only uses torch's own unpickler and isn't changed.
"""

import importlib
import io
import json
import pickle
import platform
import runpy
import sys
from importlib.metadata import distributions
from pathlib import Path
from typing import Any, NoReturn

REFUSED = 3  # fetch's code for "asked to run a model repo's code"
GUARDED = ("get_cached_module_file", "get_class_in_module")
# The modules whose classes a pickle may build: those Bloom's and Cohere's tokenizers pickle.
UNPICKLED = ("tokenizers.pre_tokenizers", "tokenizers.decoders")


class RefusedCode(BaseException):
    """A code load, refused. Not an Exception, so the converter's handlers let it through
    rather than run a fallback, which the guard may not cover."""


def guard() -> list[str]:
    """Replace transformers' two code-loading functions with refusals, and pickle's loads
    with ones that refuse any global but a tokenizers class; the list each refusal is added to.
    Stops if either function is missing: the guard would be partial."""
    dynamic = importlib.import_module("transformers.dynamic_module_utils")
    missing = [name for name in GUARDED if not callable(getattr(dynamic, name, None))]
    if missing:
        raise SystemExit(
            f"convert_shim: this transformers has no {' or '.join(missing)}, so the guard "
            "against a model repo's code can't be set. Not converted."
        )
    refused: list[str] = []

    def stop(what: str) -> NoReturn:
        refused.append(what)
        message = f"convert_shim: refused to {what}. Clarity doesn't run a model repo's code."
        print(message, file=sys.stderr, flush=True)
        raise RefusedCode(message)

    def refuse(*args: Any, **kwargs: Any) -> NoReturn:
        stop(f"load code ({' '.join(str(a) for a in args[:2])})")

    class Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module in UNPICKLED and name.isidentifier() and not name.startswith("_"):
                found = super().find_class(module, name)
                if isinstance(found, type) and found.__module__.startswith("tokenizers"):
                    return found
            stop(f"unpickle {module}.{name}")

    def load(file: Any, **kwargs: Any) -> Any:
        return Unpickler(file, **kwargs).load()

    def loads(data: Any, /, **kwargs: Any) -> Any:
        return Unpickler(io.BytesIO(data), **kwargs).load()

    for name in GUARDED:
        setattr(dynamic, name, refuse)
    for name, replacement in (("load", load), ("loads", loads)):
        setattr(pickle, name, replacement)
    return refused


def main() -> None:
    versions_path, converter, *args = sys.argv[1:]
    packages: dict[str, str] = {}
    for d in distributions():  # in sys.path order: the first of a name is the one imported
        packages.setdefault(d.metadata["Name"], d.version)
    with open(versions_path, "w", encoding="utf-8", newline="") as f:
        json.dump(
            {"python": platform.python_version(), "packages": dict(sorted(packages.items()))},
            f,
            indent=1,
        )
    refused = guard()
    sys.path.insert(0, str(Path(converter).resolve().parent))  # for its `conversion` package
    sys.argv = [converter, *args]
    try:
        runpy.run_path(converter, run_name="__main__")
    except BaseException:  # a refusal it let through, or any end: refused wins either way
        if refused:
            sys.exit(REFUSED)
        raise
    if refused:  # the converter caught a refusal and carried on
        sys.exit(REFUSED)


if __name__ == "__main__":
    main()
