"""Portable project configuration for CPU development and future NVIDIA GPU deployment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def default_project_root() -> Path:
    env_root = os.environ.get("PROJECT_ROOT") or os.environ.get("APP_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def resolve_device(preferred: str | None = None) -> str:
    """Resolve compute device without requiring PyTorch or CUDA during CPU stages."""
    choice = (preferred or os.environ.get("APP_DEVICE") or "cpu").strip().lower()
    if choice == "auto":
        try:
            import torch  # type: ignore[import-not-found]

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return choice


CLASS_NAMES: tuple[str, ...] = (
    "cigarette_box",
    "drink_bottle",
    "drink_can",
    "food_bottle",
    "food_box",
    "food_package",
)
CATEGORY_TO_CLASS_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
CLASS_ID_TO_CATEGORY: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True)
class ProjectConfig:
    """Centralized, environment-overridable paths and Phase 2-4 pipeline settings."""

    project_root: Path
    dataset_root: Path
    artifacts_root: Path
    inspection_artifacts_dir: Path
    preparation_artifacts_dir: Path
    foreground_artifacts_dir: Path
    synthetic_artifacts_dir: Path
    yolo_validation_artifacts_dir: Path
    yolo_training_artifacts_dir: Path
    docs_dir: Path
    device: str = "cpu"
    random_seed: int = 42
    validation_ratio: float = 0.15
    min_validation_groups: int = 1
    min_train_images_per_category: int = 50
    min_validation_images_per_category: int = 10
    source_dataset_name: str = "local_retail_defect_dataset"
    fg_work_size: int = 512
    fg_grabcut_iters: int = 5
    fg_png_compression: int = 1
    fg_target_min_per_category: int = 80
    synth_scene_size: int = 1024
    synth_train_scenes: int = 240
    synth_val_scenes: int = 60
    synth_min_products: int = 3
    synth_max_products: int = 7
    synth_val_sku_ratio: float = 0.20

    @classmethod
    def from_env(
        cls,
        project_root: Path | None = None,
        random_seed: int | None = None,
        validation_ratio: float | None = None,
    ) -> "ProjectConfig":
        root = (project_root or default_project_root()).resolve()
        dataset_env = os.environ.get("APP_DATASET_ROOT")
        artifacts_env = os.environ.get("APP_ARTIFACTS_ROOT")
        dataset_dir = Path(dataset_env).expanduser().resolve() if dataset_env else root / "dataset"
        artifacts_dir = Path(artifacts_env).expanduser().resolve() if artifacts_env else root / "artifacts"
        seed = int(os.environ.get("APP_RANDOM_SEED", "42")) if random_seed is None else random_seed
        val_ratio = float(os.environ.get("APP_VAL_RATIO", "0.15")) if validation_ratio is None else validation_ratio
        return cls(
            project_root=root,
            dataset_root=dataset_dir,
            artifacts_root=artifacts_dir,
            inspection_artifacts_dir=artifacts_dir / "dataset_inspection",
            preparation_artifacts_dir=artifacts_dir / "dataset_preparation",
            foreground_artifacts_dir=artifacts_dir / "foreground_extraction",
            synthetic_artifacts_dir=artifacts_dir / "synthetic_dataset",
            yolo_validation_artifacts_dir=artifacts_dir / "yolo_dataset_validation",
            yolo_training_artifacts_dir=artifacts_dir / "yolo_training",
            docs_dir=root / "docs",
            device=resolve_device(),
            random_seed=seed,
            validation_ratio=val_ratio,
        )

    def to_relative_posix(self, path: Path) -> str:
        """Return a forward-slash path relative to project_root when possible."""
        resolved = path.resolve()
        try:
            return resolved.relative_to(self.project_root).as_posix()
        except ValueError:
            return resolved.as_posix()

    def resolve_relative_path(self, relative_or_abs: str) -> Path:
        """Resolve a manifest relative path against project_root."""
        candidate = Path(relative_or_abs)
        if candidate.is_absolute():
            return candidate
        return (self.project_root / candidate).resolve()
