"""Streaming checksums for source and analytical artifacts."""

import hashlib
from typing import BinaryIO


def sha256(stream: BinaryIO) -> str:
    return hashlib.file_digest(stream, "sha256").hexdigest()
