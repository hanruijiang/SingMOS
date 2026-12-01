# SingMOS-Pro

Inference-only implementation of [SingMOS-Pro: A Comprehensive Benchmark for Singing Quality Assessment](https://arxiv.org/abs/2510.01812), a singing naturalness mean-opinion-score (MOS) predictor based on wav2vec2-large-ll60k.

## Installation

Install the inference dependencies in a Python environment supported by PyTorch and S3PRL:

```bash
git clone https://github.com/hanruijiang/SingMOS.git
cd SingMOS
pip install -r requirements.txt
```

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

The input tensor may have shape `[B, T]` or `[B, 1, T]`, and lengths must have shape `[B]` (in samples). The output has shape `[B]`, with scores in the range 1–5. The default domain ID is 1. The published model uses an unmasked frame mean; for clips of different durations, score them individually to avoid padding-dependent pooling.

For a local checkout and a local SingMOS-Pro checkpoint:

```python
model = torch.hub.load(
    ".", "singmos_pro", source="local",
    pretrained=False, model_path="/path/to/checkpoint.pth",
)
```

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
