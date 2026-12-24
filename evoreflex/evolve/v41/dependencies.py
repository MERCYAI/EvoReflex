"""Resolve only TensorBoard's pure Python package when the OpenPI environment lacks it."""

import importlib.util
import subprocess
import sys
from pathlib import Path


def prepare_monitor(config):
    if importlib.util.find_spec("tensorboard") is None:
        command = "from importlib.util import find_spec;print(find_spec('tensorboard').origin)"
        result = subprocess.run(
            [config["python"], "-B", "-c", command], text=True, capture_output=True, timeout=30
        )
        if result.returncode:
            raise RuntimeError("Install tensorboard>=2.16,<3 in the training environment")
        path = Path(result.stdout.strip()).resolve(strict=True)
        if path.name != "__init__.py" or path.parent.name != "tensorboard":
            raise ValueError("Unexpected TensorBoard package")
        # Never add the client's site-packages to the trainer's module search path.
        spec = importlib.util.spec_from_file_location("tensorboard", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["tensorboard"] = module
        spec.loader.exec_module(module)
    from ..v4.monitoring import S1Monitor

    return S1Monitor
