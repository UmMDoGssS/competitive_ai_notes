---
tags: [Technique]
---

# 01. Overview

A convolutional neural network (CNN) learns local patterns with filters that share weights across positions. This classifier stacks convolution blocks to extract features. A fully connected (FC) layer maps the pooled features to one logit per class.

# 02. Applicability

## Use Cases

- **Image classification:** Predict one label per image. Convolutions detect patterns such as edges and textures across the image.
- **Audio classification:** Predict one label per clip. Convert each clip to a log-mel spectrogram so convolutions can detect patterns across nearby frequency bins and time frames.

## Prerequisites

- Use a floating-point tensor with channels first. For images, use `(batch, channels, height, width)`. For audio, use `(batch, 1, mel_bins, frames)`.
- Use the same log-mel settings for training and inference. All tensors in a batch must have the same shape.
- Use one integer target per sample. Class indices run from `0` through `num_classes - 1`.

# 03. Integration

## Insertion Point

Place the CNN after image or audio preprocessing and before the loss or prediction step. Use the same architecture for both modalities, but train a separate set of weights for each task.

## Procedure

### ConvBlock

Use two [[Convolution Layer|convolutions]] per block. Follow each convolution with [[05 - Deep Neural Nets/Normalization/BatchNorm|BatchNorm]] and then [[ReLU Family|ReLU]].

```py
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)
```

Set `kernel_size=3`, `stride=1`, `padding=1`, and `dilation=1` for both convolutions. These settings preserve the size of both convolved axes. The first convolution sets the output channel count. The second keeps it.

Disable the bias in both convolutions. BatchNorm centers each channel during training, which cancels a constant convolution bias. BatchNorm also has its own learned offset.

### Full architecture

For a simple classification task, start with 3–4 stages. In each stage, the convolution block sets the channel count and preserves both spatial axes. To preserve an axis, use an odd kernel size $k$, stride $1$, dilation $1$, and padding $floor(frac(k, 2))$. Common `(kernel_size, stride, padding)` settings are `(3, 1, 1)` and `(5, 1, 2)`.

After each block, apply [[MaxPool & AvgPool Layers|max pooling]] with `MaxPool2d(2)` (`kernel_size=2` and `stride=2`). With no padding and the default floor mode, it halves each axis and rounds down. It does not change the channel count.

Let $H_0$ and $W_0$ be the input height and width. For a log-mel spectrogram, these are the mel bins and time frames, respectively. After $n$ stages, the shape per sample is $(c_n, H_n, W_n)$, where $c_n$ is the final block’s output channel count:

$$
H_n &:= floor(frac(H_0, 2^n)) \
W_n &:= floor(frac(W_0, 2^n))
$$

Both input axes must be at least $2^n$ for all $n$ pooling stages to fit.

Choose whether to use global average pooling (GAP) before flattening:

| **Head**                                       | **Shape per sample before flattening** | **FC input width**        |
| ---------------------------------------------- | ---------------------------------- | ------------------------- |
| With GAP: `AdaptiveAvgPool2d((1, 1))`          | $(c_n, 1, 1)$                      | $c_n$                     |
| Without GAP: flatten the feature maps directly | $(c_n, H_n, W_n)$                  | $c_n times H_n times W_n$ |

GAP gives one average per channel, so the FC input width does not depend on the spatial dimensions. Direct flattening retains position-specific features, but the resulting width must match the FC layer’s configured input width.

## Modes

### Training

Call `model.train()` so BatchNorm uses batch statistics and updates its running statistics. Pass the logits directly to `nn.CrossEntropyLoss` with `torch.long` class indices of shape `(batch,)`. Do not apply softmax before the loss.

### Inference

Call `model.eval()` so BatchNorm uses its running statistics. Run the forward pass inside `torch.inference_mode()`. Use `logits.argmax(dim=1)` to select one class per sample.

## Settings

- **Input channels:** Use three channels for RGB images and one channel for log-mel spectrograms.
- **Stage widths:** Use powers of $2$, starting with $32$, $64$, $128$. If you change the final width, change the FC input width to match.
- **Input size:** Each max-pooling stage halves both axes and rounds down. Three stages require at least eight positions on each pooled axis. Global average pooling keeps the FC input width fixed even if the input size changes.
- **Audio pooling:** Start by pooling along both frequency and time. If validation results suggest that fine frequency detail matters, try `kernel_size=(1, 2)` and `stride=(1, 2)` in one or more stages. This preserves the frequency axis in those stages.

## Example

```py
import torch
from torch import nn

H, W = 32, 32
NUM_CLASSES = 10


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Cnn(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.ConvBlock(3, 32),
            nn.MaxPool(2),
            nn.ConvBlock(32, 64),
            nn.MaxPool(2),
            nn.ConvBlock(64, 128),
            nn.MaxPool(2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, NUM_CLASSES),
        )
    
    def forward(self, x):
        return self.net(x)
```

# 05. References

- [[Convolution Layer]], [[ReLU Family]], and [[MaxPool & AvgPool Layers]] — feature extraction.
- [[Linear Layer]] and [[CE & BCE Loss]] — classifier output and loss.
- PyTorch: [`Conv2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html), [`BatchNorm2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html), and [`AdaptiveAvgPool2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html).
