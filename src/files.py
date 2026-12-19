import hashlib
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def new_output(path):
    """Publish a complete file without overwriting an existing result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        local = Path(tmp) / "result"
        with local.open("xb") as stream:
            yield stream
        os.link(local, path)
