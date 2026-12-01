# SingMOS-Pro

Inference implementation of [SingMOS-Pro: A Comprehensive Benchmark for Singing Quality Assessment](https://arxiv.org/abs/2510.01812), a singing naturalness mean-opinion-score (MOS) predictor based on wav2vec2-large-ll60k.

## Installation

```bash
git clone https://github.com/hanruijiang/SingMOS.git
cd SingMOS
pip install -r requirements.txt
```

Install `librosa` for the audio-loading example:

```bash
pip install librosa
```

## Inference

Inputs are 16 kHz mono waveforms. The first model load downloads the S3PRL backbone and SingMOS-Pro checkpoint.

```python
import librosa
import torch

model = torch.hub.load("hanruijiang/SingMOS", "singmos_pro", trust_repo=True)

wave, _ = librosa.load("your_audio.wav", sr=16000, mono=True)
wave = torch.from_numpy(wave).unsqueeze(0)
length = torch.tensor([wave.shape[-1]], dtype=torch.long)

with torch.inference_mode():
    score = model(wave, length)

print(f"Predicted MOS: {score.item():.4f}")
```

- `audio`: floating-point tensor of shape `[B, T]` or `[B, 1, T]`, automatically converted to the backbone's dtype.
- `audio_length`: integer tensor of shape `[B]`, with valid lengths in samples from 1 to `T`.
- `domain_id`: optional integer tensor of shape `[B]`, with values 0–5 (default: 1).

The output is a tensor of shape `[B]` containing MOS values between 1 and 5. For clips of different durations, score them individually to avoid padding-dependent pooling.

For CUDA inference, move the model and audio tensor to the same CUDA device.

### Local checkpoint

```python
model = torch.hub.load(
    ".", "singmos_pro", source="local",
    pretrained=False, model_path="/path/to/checkpoint.pth",
)
```

The S3PRL backbone must be available locally or downloadable. SingMOS-Pro checkpoints are loaded as state dictionaries using `weights_only=True`.

## References

- Paper: [SingMOS-Pro](https://arxiv.org/abs/2510.01812)
- Dataset: [TangRain/SingMOS-Pro](https://huggingface.co/datasets/TangRain/SingMOS-Pro)
- Implementation: [SingMOS](https://github.com/South-Twilight/SingMOS) and [SingMOS-Predictor](https://github.com/South-Twilight/SingMOS-Predictor)
- Model architecture: [sheet](https://github.com/unilight/sheet)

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
