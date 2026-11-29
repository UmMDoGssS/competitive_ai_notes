---
tags: [Method]
---

# 01. Overview

Load images with Pillow or OpenCV, then use torchvision v2 to set their layout, spatial size, and dtype.

# 02. Theory

## Foundation

A raster image is a grid of pixels, with one or more channel values at each pixel.

| **Image mode** | **Values at each pixel** |
| --- | --- |
| Grayscale | One intensity value. |
| RGB | Red, green, and blue values. |
| RGBA | Red, green, blue, and alpha values. Alpha specifies opacity. |

**Channel order** specifies which value comes first within the channel axis. RGB starts with red, while BGR starts with blue. **Axis order** specifies where the channel axis appears. `HWC` means `(height, width, channels)`, while `CHW` means `(channels, height, width)`. Changing the axis order does not change the channel order.

An 8-bit unsigned channel stores integers from `0` to `255` in `uint8`. The dtype does not specify the channel order or what each channel means.

# 03. Practical

## Contracts

Use this workflow for standard 8-bit images that you want to represent as RGB. Both loader paths discard alpha. If you need opacity or greater bit depth, choose a different load mode. Resize to a target height and width in pixels. The output is a `CHW` image tensor with three channels, dtype `torch.float32`, and values in `[0, 1]`.

## Workflow

### Load an RGB Image

Pillow exposes its image API through `PIL`. `Image.open` opens the file without reading all pixel values. Convert the image inside the context manager, before Pillow closes the file.

```python
from PIL import Image

def load_pillow(path):
    with Image.open(path) as image:
        return image.convert("RGB")
```

OpenCV reads a color image as a `HWC` NumPy array in BGR order. Check that decoding succeeded before you convert to RGB.

```python
import cv2

def load_opencv(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"OpenCV could not decode {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```

### Convert, Resize, and Set the Dtype

1. Use `ToImage()` to convert a Pillow image or `HWC` NumPy array to a `CHW` image tensor. It does not swap colors or scale values. If you pass a tensor instead, its axes stay in their original order.
2. Use `Resize((height, width), antialias=True)` to set both spatial dimensions. This order differs from Pillow's `Image.size`, which reports `(width, height)`. If the target has a different width-to-height ratio, the resize changes the proportions.
3. Use `ToDtype(torch.float32, scale=True)` to convert the dtype and map `uint8` values from `[0, 255]` to `[0, 1]`. With `scale=False`, `255` would become `255.0`.

```python
import torch
from torchvision.transforms import v2

transform = v2.Compose([
    v2.ToImage(),
    v2.Resize((12, 20), antialias=True),
    v2.ToDtype(torch.float32, scale=True),
])
```

## Example

Run the workflow code first. Then create a temporary PNG with a red left half and a blue right half. Use the same file to compare both loaders.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

with TemporaryDirectory() as directory:
    path = Path(directory) / "colors.png"
    source = Image.new("RGB", (10, 6), "red")
    source.paste("blue", (5, 0, 10, 6))
    source.save(path)

    pillow_image = load_pillow(path)
    opencv_image = load_opencv(path)
    assert pillow_image.size == (10, 6)
    assert opencv_image.shape == (6, 10, 3)
    np.testing.assert_array_equal(np.asarray(pillow_image), opencv_image)

    for image in (pillow_image, opencv_image):
        tensor = transform(image)
        assert tensor.shape == (3, 12, 20)
        assert tensor.dtype == torch.float32
        assert ((0 <= tensor) & (tensor <= 1)).all().item()
        assert tensor[:, 0, 0].tolist() == [1.0, 0.0, 0.0]
        assert tensor[:, 0, -1].tolist() == [0.0, 0.0, 1.0]
```

Both loaders agree pixel for pixel after the BGR-to-RGB conversion. The output has three channels, 12 rows, and 20 columns. Its left and right corners retain the expected colors.

# 04. References

- [Pillow: `Image` module](https://pillow.readthedocs.io/en/stable/reference/Image.html)
- [OpenCV: Load and display an image](https://github.com/opencv/opencv/blob/4.x/doc/tutorials/introduction/display_image/display_image.markdown)
- [torchvision 0.24: Transforming images and videos](https://docs.pytorch.org/vision/0.24/transforms.html)
