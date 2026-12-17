"""Repository-relative path helpers."""

from __future__ import annotations

from pathlib import Path


class RepositoryNotFoundError(RuntimeError):
    """The installed package is not inside a Committor Emergence checkout."""


def repository_root(start: Path | None = None) -> Path:
    """Locate the checkout without relying on a working directory or machine path."""
    option = (start or Path(__file__)).resolve()
    if option.is_file():
        option = option.parent
    for directory in (option, *option.parents):
        project = directory / "pyproject.toml"
        if project.is_file() and 'name = "committor-emergence"' in project.read_text():
            return directory
    raise RepositoryNotFoundError("committor-emergence checkout root was not found")


def contained_path(root: Path, relative: str | Path) -> Path:
    """Resolve a relative path and reject absolute paths, traversal, and symlinks."""
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe relative path: {relative}")
    root = root.resolve()
    path = root / relative
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"symlink is not allowed: {relative}")
    resolved = path.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"path escapes root: {relative}")
    return resolved
