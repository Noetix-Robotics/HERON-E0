from pathlib import Path
def resolve_vlm_model_path(path):
    return str(Path(path).resolve(strict=True))
def remap_workspace_path(path):
    return path
