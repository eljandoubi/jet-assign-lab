import importlib.util
from pathlib import Path


def load_script(name: str):
    """Import scripts/<name>.py as a module, from the folder next to the tests."""
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
