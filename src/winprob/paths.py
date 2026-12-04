import os
from pathlib import Path


def _resolve_project_root() -> Path:
    env_root = os.environ.get("WINPROB_ROOT")
    if env_root:
        return Path(env_root).resolve()

    current_path = Path(__file__).resolve()
    for parent in current_path.parents:
        has_config = (parent / "pyproject.toml").is_file()
        has_package = (parent / "src" / "winprob").is_dir()

        if has_config and has_package:
            return parent

    raise RuntimeError(
        "Cannot resolve project root.\n"
        f"Started search from: {current_path}\n"
        "Looked for: 'pyproject.toml' file & 'src/winprob' dir in all parent dirs"
    )


def _resolve_dir(env_var_name: str, default_subdir: str, root_path: Path) -> Path:
    env_path = os.environ.get(env_var_name)
    if env_path:
        return Path(env_path).resolve()
    return root_path / default_subdir


PROJECT_ROOT = _resolve_project_root()

DATA_DIR = _resolve_dir("WINPROB_DATA_DIR", "data", PROJECT_ROOT)
DEMO_DIR = _resolve_dir("WINPROB_DEMO_DIR", "demo", PROJECT_ROOT)
MODELS_DIR = _resolve_dir("WINPROB_MODELS_DIR", "models", PROJECT_ROOT)
VALORANT_MODELS_DIR = _resolve_dir(
    "WINPROB_VALORANT_MODELS_DIR", "models_valorant", PROJECT_ROOT
)
REPORTS_DIR = _resolve_dir("WINPROB_REPORTS_DIR", "reports", PROJECT_ROOT)
LOGS_DIR = _resolve_dir("WINPROB_LOGS_DIR", "logs", PROJECT_ROOT)
UPLOADS_DIR = _resolve_dir("WINPROB_UPLOADS_DIR", "data/uploads", PROJECT_ROOT)
WEB_DIST_DIR = _resolve_dir("WINPROB_WEB_DIST_DIR", "web/dist", PROJECT_ROOT)
RAW_MATCHES_DIR = _resolve_dir(
    "WINPROB_RAW_MATCHES_DIR",
    "data/raw/matches",
    PROJECT_ROOT,
)
