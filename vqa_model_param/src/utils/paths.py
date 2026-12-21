"""Canonical filesystem layout for the NO-CAP AI project.

All paths are derived from a single project root so that the repository can be
relocated (and executed on the PARAM GPU cluster) without editing code. The root
is resolved from, in priority order:

1. The ``NOCAP_PROJECT_ROOT`` environment variable.
2. The nearest ancestor directory containing this package (``src``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def get_project_root() -> Path:
    """Return the absolute project root directory."""

    env_root = os.environ.get("NOCAP_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    # src/utils/paths.py -> parents[2] == project root
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved, immutable set of project directories."""

    root: Path

    # ---- Source & configuration -------------------------------------------
    @property
    def src(self) -> Path:
        return self.root / "src"

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def notebooks(self) -> Path:
        return self.root / "notebooks"

    @property
    def slurm(self) -> Path:
        return self.root / "slurm"

    @property
    def scripts(self) -> Path:
        return self.root / "scripts"

    @property
    def docs(self) -> Path:
        return self.root / "docs"

    @property
    def tests(self) -> Path:
        return self.root / "tests"

    @property
    def backend(self) -> Path:
        return self.root / "backend"

    @property
    def frontend(self) -> Path:
        return self.root / "frontend"

    # ---- Data --------------------------------------------------------------
    @property
    def data(self) -> Path:
        return self.root / "Data"

    @property
    def processed_data(self) -> Path:
        return self.root / "processed_data"

    @property
    def normalized(self) -> Path:
        return self.processed_data / "normalized"

    @property
    def nocap_bench(self) -> Path:
        return self.processed_data / "nocap_bench"

    @property
    def features(self) -> Path:
        return self.processed_data / "features"

    # ---- Artifacts ---------------------------------------------------------
    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def saved_models(self) -> Path:
        return self.root / "saved_models"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def dataset_audit(self) -> Path:
        return self.artifacts / "dataset_audit"

    @property
    def research(self) -> Path:
        return self.artifacts / "research"

    @property
    def benchmarks(self) -> Path:
        return self.artifacts / "benchmarks"

    @property
    def reports(self) -> Path:
        return self.artifacts / "reports"

    # ---- Runtime scratch ---------------------------------------------------
    @property
    def cache(self) -> Path:
        env_cache = os.environ.get("NOCAP_CACHE_ROOT")
        return Path(env_cache).expanduser().resolve() if env_cache else self.root / ".cache"

    @property
    def uploads(self) -> Path:
        return self.cache / "uploads"

    def config_file(self, name: str) -> Path:
        return self.configs / f"{name}.yaml"

    def training_config(self, model_id: str) -> Path:
        return self.configs / "training" / f"{model_id}.yaml"

    def checkpoint_dir(self, model_id: str) -> Path:
        return self.checkpoints / model_id

    def model_dir(self, model_id: str) -> Path:
        return self.saved_models / model_id

    def ensure_runtime_dirs(self) -> None:
        """Create the writable runtime directories if they do not exist."""

        for path in (
            self.processed_data,
            self.normalized,
            self.nocap_bench,
            self.features,
            self.checkpoints,
            self.saved_models,
            self.dataset_audit,
            self.research,
            self.benchmarks,
            self.reports,
            self.cache,
            self.uploads,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_paths(root: str | os.PathLike[str] | None = None) -> ProjectPaths:
    """Return the :class:`ProjectPaths` rooted at ``root`` (or the project root)."""

    base = Path(root).expanduser().resolve() if root is not None else get_project_root()
    return ProjectPaths(root=base)
