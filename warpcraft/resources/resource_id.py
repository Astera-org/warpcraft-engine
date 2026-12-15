from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
import importlib.resources
from pathlib import Path
from typing import BinaryIO, TextIO


@dataclass(frozen=True)
class ResourceId:
    """Stable package anchor and relative resource path.

    Direct read/open/path methods address actual importlib package resources.
    Visual catalogs also use these coordinates as logical slots: their visual
    loader resolves generated defaults or asset-directory overrides separately.
    A visual slot therefore does not imply a file is shipped at that path."""

    anchor: str
    relative_path: str

    def __post_init__(self) -> None:
        if not self.anchor:
            raise ValueError("ResourceId anchor must be non-empty")
        if not self.relative_path or self.relative_path.startswith("/") or "\\" in self.relative_path:
            raise ValueError(
                "ResourceId relative_path must be a forward-slash relative path: "
                f"{self.relative_path!r}"
            )

    def read_text(self, *, encoding: str = "utf-8", errors: str = "strict") -> str:
        return importlib.resources.read_text(
            self.anchor,
            self.relative_path,
            encoding=encoding,
            errors=errors,
        )

    def read_binary(self) -> bytes:
        return importlib.resources.read_binary(self.anchor, self.relative_path)

    def open_text(
        self,
        *,
        encoding: str = "utf-8",
        errors: str = "strict",
    ) -> AbstractContextManager[TextIO]:
        return importlib.resources.open_text(
            self.anchor,
            self.relative_path,
            encoding=encoding,
            errors=errors,
        )

    def open_binary(self) -> AbstractContextManager[BinaryIO]:
        return importlib.resources.open_binary(self.anchor, self.relative_path)

    def path(self) -> AbstractContextManager[Path]:
        return importlib.resources.path(self.anchor, self.relative_path)


__all__ = ["ResourceId"]
