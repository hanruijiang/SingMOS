# SingMOS-Pro

Inference-only implementation of [SingMOS-Pro: A Comprehensive Benchmark for Singing Quality Assessment](https://arxiv.org/abs/2510.01812), a singing naturalness mean-opinion-score (MOS) predictor based on wav2vec2-large-ll60k.

## Installation

Install the inference dependencies in a Python environment supported by PyTorch and S3PRL:

```bash
git clone https://github.com/hanruijiang/SingMOS.git
cd SingMOS
pip install -r requirements.txt
```

The requirements pin PyTorch and TorchAudio to matching 2.8.0 versions and S3PRL to 0.4.18 to avoid the removal of `torchaudio.set_audio_backend` in TorchAudio 2.9. This version combination has not yet been verified end-to-end with the published checkpoint.

For the audio-loading example below, also install `librosa`:

```bash
pip install librosa
```

## Inference

Inputs must be mono, 16 kHz waveforms. The first model load downloads the S3PRL backbone and the published SingMOS-Pro checkpoint.

```python
import librosa
import torch

model = torch.hub.load("hanruijiang/SingMOS", "singmos_pro", trust_repo=True)

wave, _ = librosa.load("your_audio.wav", sr=16000, mono=True)
wave = torch.from_numpy(wave).unsqueeze(0)  # [1, T]
length = torch.tensor([wave.shape[-1]], dtype=torch.long)

with torch.inference_mode():
    score = model(wave, length)

print(f"Predicted MOS: {score.item():.4f}")
```

- `audio`: a floating-point tensor of shape `[B, T]` or `[B, 1, T]`. The batch and waveform dimensions must be non-empty.
- `audio_length`: an integer tensor of shape `[B]`, containing valid waveform lengths in samples. Each length must be positive and must not exceed `T`.
- `domain_id`: an optional integer tensor of shape `[B]`, with values in the range 0–5. If omitted, domain ID 1 is used for every waveform.

The output has shape `[B]`, with predicted MOS values in the range 1–5. The published model uses an unmasked frame mean; for clips of different durations, score them individually to avoid padding-dependent pooling.

For a local checkout and a local SingMOS-Pro checkpoint:

```python
model = torch.hub.load(
    ".", "singmos_pro", source="local",
    pretrained=False, model_path="/path/to/checkpoint.pth",
)
```

When loading a local SingMOS-Pro checkpoint, set `pretrained=False` and provide `model_path`. Providing `model_path` with `pretrained=True` raises a `ValueError`.

The S3PRL backbone still needs to be available (downloaded or cached). To use CUDA, move the model and input tensors to the same device.

## Reference

- Paper: [SingMOS-Pro](https://arxiv.org/abs/2510.01812)
- Dataset: [TangRain/SingMOS-Pro](https://huggingface.co/datasets/TangRain/SingMOS-Pro)
- Original implementation: [SingMOS](https://github.com/South-Twilight/SingMOS) and [SingMOS-Predictor](https://github.com/South-Twilight/SingMOS-Predictor)
- Model architecture reference: [sheet](https://github.com/unilight/sheet)

```bibtex
@misc{tang2025singmosprocomprehensivebenchmarksinging,
      title={SingMOS-Pro: An Comprehensive Benchmark for Singing Quality Assessment},
      author={Yuxun Tang and Lan Liu and Wenhao Feng and Yiwen Zhao and Jionghao Han and Yifeng Yu and Jiatong Shi and Qin Jin},
      year={2025},
      eprint={2510.01812},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2510.01812},
}
```
