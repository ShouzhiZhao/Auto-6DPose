"""Require the same nominal models for all stages of a single observation."""
from pathlib import Path


def check(path):
    path = Path(path)
    for item in (path.absolute(), path.resolve()):
        root = item if item.is_dir() else item.parent
        if root.name == "models_eval":
            raise ValueError("Evaluation meshes are not inference inputs")
        if root.name in ("models", "models_reconst") and (root.parent / "models_cad/models_info.json").is_file():
            raise ValueError("A nominal CAD set is available. Supply models_cad for the whole frame.")
    return path
