"""The production byte-read/OpenCV RGB decoder, shared by audit and training."""
import os
from pathlib import Path
from typing import IO, Union

import cv2
import numpy as np


def read_image(path: Union[str, os.PathLike, IO]) -> np.ndarray:
    """
    Read an image and return a uint8 RGB array of shape (H, W, 3).
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    image = cv2.cvtColor(
        cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR),
        cv2.COLOR_BGR2RGB,
    )
    return image
