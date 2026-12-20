"""
Reader for the IDX binary format that MNIST is stored in.

Header layout (big-endian):
    bytes 0-1 : always 0
    byte  2   : data type (0x08 = unsigned byte)
    byte  3   : number of dimensions (3 for images, 1 for labels)
    then 4 bytes per dimension size
Then the raw data follows.

Magic number = int.from_bytes(bytes 0-3): 2051 for image files, 2049 for label files.
"""

import gzip
from pathlib import Path

import numpy as np

IMAGES_MAGIC = 2051
LABELS_MAGIC = 2049


def read_idx(path: Path) -> tuple[int, np.ndarray]:
    """Return (magic_number, data) where data has the shape given in the header."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()

    magic = int.from_bytes(raw[0:4], "big")
    num_dims = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(num_dims)]
    header_size = 4 + 4 * num_dims

    data = np.frombuffer(raw, dtype=np.uint8, offset=header_size)
    expected = int(np.prod(dims))
    if data.size != expected:
        raise ValueError(f"{path}: header says {expected} values but file has {data.size}")
    return magic, data.reshape(dims)
