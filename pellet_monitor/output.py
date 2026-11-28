"""Publish completed runs without leaving partial results at the requested path."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def new_output_dir(destination: Path) -> Iterator[Path]:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Use a new output directory: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        yield staged
        staged.rename(destination)
