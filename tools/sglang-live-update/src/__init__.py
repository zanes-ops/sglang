"""Live Update development tools. Keep package import free of engine startup effects."""


def package_root():
    from importlib.util import find_spec
    from pathlib import Path

    return Path(find_spec("sglang").origin).resolve().parent
