---
tags: [Method]
---

# 01. Overview

Load an audio waveform with librosa or TorchAudio and compute a mel spectrogram when a task needs time–frequency information.

# 02. Theory

## Foundation

| **Representation** | **What it encodes**                                                                                                                      | **When to use it**                                                                                                                      |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Waveform        | One sequence of signed amplitude samples per audio channel. The sample rate, in samples per second, determines the time between samples. | Playback, sample-level editing, and models that take a waveform as input.                                                               |
| Mel spectrogram | Spectral power in mel frequency bands over successive time frames.                                                                       | Inspecting how frequency content changes over time, or supplying features to a speech or audio model that expects mel or log-mel input. |

A mel spectrogram divides the waveform into short, usually overlapping frames. For each frame, it estimates power by frequency and combines that power into overlapping mel bands. The mel scale spaces the bands more closely in hertz at low frequencies than at high frequencies. A mel power spectrogram omits phase and combines frequency detail within bands, so it does not encode enough information to recover the exact waveform.

As in [[Image Representation#Foundation|image layouts]], the axes tell you what each index selects. A mel spectrogram is a two-dimensional grid for each audio channel, but its axes are mel band and time frame, not spatial height and width. An audio channel, such as left or right, holds a separate signal, not a color component.

**Mel** describes the frequency axis. **Log-mel** also applies a logarithmic conversion to the spectral values. The model's input specification determines whether you need that conversion.

# 03. Practical

## Contracts

Use an audio file in a format that the loader can decode. Keep the returned sample rate with the waveform. Check the sample rate, channel count, and sample count against the source. For a model, check whether it expects a waveform or a mel spectrogram, and which sample rate and channel layout it requires.

## Workflow

### Load a Waveform

Use `sr=None` and `mono=False` to keep the source sample rate and channels in librosa. By default, librosa instead resamples to 22,050 Hz and mixes the channels down to mono.

```python
import librosa

def load_librosa(path):
    return librosa.load(path, sr=None, mono=False)
```

Use `torchaudio.load` to read at the source sample rate. In TorchAudio 2.9, this call uses TorchCodec and requires a compatible TorchCodec installation and FFmpeg libraries.

```python
import torchaudio

def load_torchaudio(path):
    return torchaudio.load(path)
```

| **Loader**                      | **Waveform type**        | **Mono shape** | **Multichannel shape** |
| ------------------------------- | ------------------------ | -------------- | ---------------------- |
| librosa with the settings above | NumPy `float32` array    | `(samples,)`   | `(channels, samples)`  |
| TorchAudio 2.9                  | PyTorch `float32` tensor | `(1, samples)` | `(channels, samples)`  |

Both loaders return the waveform first and the sample rate second. If your code expects a channel-first array from librosa, add the missing channel axis for mono with `waveform[None, :]`. As with [[Image Representation#Convert, Resize, and Set the Dtype|image tensor conversion]], check axis order separately from dtype.

### Compute a Mel Spectrogram

Pass the sample rate returned by the loader to `MelSpectrogram`. This tells the transform how to map the waveform's frequencies to mel bands. The example below uses the TorchAudio waveform directly.

```python
def make_mel(waveform, sample_rate):
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=400,
        hop_length=160,
        n_mels=64,
        power=2.0,
        center=False,
    )
    return transform(waveform)
```

The output shape is `(channels, mel_bands, frames)`. Each value gives the power collected by one mel band in one frame of one channel. See [[#Parameters]] for the transform settings and their defaults.

## Example

Run the workflow code first. Then create a temporary one-second stereo WAV at 16 kHz. Put a 440 Hz tone in the left channel and a 2,000 Hz tone in the right channel.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

import numpy as np

rate = 16_000
time = np.arange(rate) / rate
stereo = np.stack([
    np.sin(2 * np.pi * 440 * time),
    np.sin(2 * np.pi * 2_000 * time),
], axis=-1)
pcm = np.round(16_000 * stereo).astype("<i2")

with TemporaryDirectory() as directory:
    path = Path(directory) / "tones.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())

    array, librosa_rate = load_librosa(path)
    waveform, torch_rate = load_torchaudio(path)
    assert librosa_rate == torch_rate == rate
    assert array.shape == waveform.shape == (2, 16_000)

    mel = make_mel(waveform, torch_rate)
    assert mel.shape == (2, 64, 98)
    left_peak, right_peak = mel.mean(dim=-1).argmax(dim=-1).tolist()
    assert left_peak < right_peak
```

Both loaders produce 16,000 samples per channel. The first mel frame starts at sample zero. The last full 400-sample frame starts at sample 15,520. A hop of 160 samples gives 98 frames in total. The higher tone peaks in a higher mel band.

## Parameters

| **Parameter** | **Effect**                                                                                      | **Library default**             | **User defaults**                                                           |
| ------------- | ----------------------------------------------------------------------------------------------- | ------------------------------- | --------------------------------------------------------------------------- |
| `sample_rate` | Sets the frequency scale in Hz. Pass the waveform's actual sample rate. This does not resample. | `16000`                         | --                                                                          |
| `n_fft`       | Sets the fast Fourier transform (FFT) size in samples and the default window length.            | `400`                           | `400` (speech baseline), `256` (short transients), `1024` (sustained tones) |
| `hop_length`  | Sets the number of samples between frames. A smaller hop gives finer time sampling.             | `None` (uses `win_length // 2`) | `160` (speech baseline), `80` (short transients), `320` (sustained tones)   |
| `n_mels`      | Sets the number of mel bands.                                                                   | `128`                           | `64` (speech baseline), `40` (short transients), `96` (sustained tones)     |
| `center`      | With `True`, pads the waveform to center the first frame on the first sample.                   | `True`                          | `False` (complete frames only, for all three combinations)                  |

**Common parameters.** The worked example uses the speech baseline: a 25 ms window and a 10 ms hop. The short-transient setting uses a shorter window and hop to track fast changes. The sustained-tone setting uses a longer window and more mel bands to retain more frequency detail.

# 04. References

- [librosa 0.11: `librosa.load`](https://librosa.org/doc/0.11.0/generated/librosa.load.html)
- [TorchAudio 2.9: `torchaudio.load`](https://docs.pytorch.org/audio/2.9/generated/torchaudio.load.html)
- [TorchAudio 2.9: `MelSpectrogram`](https://docs.pytorch.org/audio/2.9/generated/torchaudio.transforms.MelSpectrogram.html)
- [TorchCodec 0.8: Installation and version compatibility](https://github.com/pytorch/torchcodec/tree/v0.8.1#installing-torchcodec)
