"""Inference architecture for the released SingMOS-Pro checkpoint.

Reference: https://github.com/unilight/sheet
"""

import torch
import torch.nn as nn
from s3prl.nn import S3PRLUpstream


_INTEGER_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


class SSL_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.ssl_model = S3PRLUpstream("wav2vec2_large_ll60k")

    def forward(self, wav, wav_length):
        if not isinstance(wav, torch.Tensor):
            raise TypeError("Audio must be a torch.Tensor.")
        if not wav.is_floating_point():
            raise TypeError("Audio must have a floating-point dtype.")

        if wav.ndim == 3:
            if wav.size(1) != 1:
                raise ValueError(
                    "Expected mono audio [B, 1, T], "
                    f"got shape {tuple(wav.shape)}."
                )
            wav = wav.squeeze(1)
        elif wav.ndim != 2:
            raise ValueError(
                "Expected audio [B, T] or [B, 1, T], "
                f"got shape {tuple(wav.shape)}."
            )

        if wav.size(0) == 0 or wav.size(1) == 0:
            raise ValueError("Audio batch and waveforms must not be empty.")

        if not isinstance(wav_length, torch.Tensor):
            raise TypeError("wav_length must be a torch.Tensor.")
        if wav_length.dtype not in _INTEGER_DTYPES:
            raise TypeError("wav_length must have an integer dtype.")
        if wav_length.shape != (wav.size(0),):
            raise ValueError(
                "wav_length must have shape [B] matching the audio batch."
            )

        wav_length = wav_length.to(dtype=torch.long)
        if ((wav_length <= 0) | (wav_length > wav.size(1))).any():
            raise ValueError(
                "wav_length must contain positive lengths "
                "not exceeding the waveform size."
            )

        ssl_features, _ = self.ssl_model(wav, wav_length)
        return ssl_features[-1]


class Projection_Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Tanh()
        self.net = nn.Sequential(
            nn.Linear(1024 + 128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.proj(self.net(x)) * 2.0 + 3


class MOS_Predictor(nn.Module):
    """Predict singing naturalness MOS with the released SingMOS-Pro model."""

    def __init__(self):
        super().__init__()
        # Keep module names and dimensions compatible with the published weights.
        self.ssl_model = SSL_Model()
        self.domain_emb = nn.Embedding(6, 128)
        self.decoder = Projection_Layer()

    def forward(self, audio, audio_length, *, domain_id=None):
        """Return one MOS per 16 kHz mono waveform.

        audio: floating-point tensor of shape [B, T] or [B, 1, T].
        audio_length: integer tensor of shape [B], in samples.
        domain_id: optional integer tensor of shape [B],
            with values from 0 to 5. Defaults to 1.
        """
        x = self.ssl_model(audio, audio_length)

        if domain_id is None:
            domain_id = torch.ones(
                x.size(0), dtype=torch.long, device=x.device
            )
        else:
            if not isinstance(domain_id, torch.Tensor):
                raise TypeError("domain_id must be a torch.Tensor.")
            if domain_id.dtype not in _INTEGER_DTYPES:
                raise TypeError("domain_id must have an integer dtype.")
            if domain_id.shape != (x.size(0),):
                raise ValueError(
                    "domain_id must have shape [B] matching the audio batch."
                )

            domain_id = domain_id.to(dtype=torch.long)
            if (
                (domain_id < 0)
                | (domain_id >= self.domain_emb.num_embeddings)
            ).any():
                raise ValueError(
                    f"domain_id must be between 0 and "
                    f"{self.domain_emb.num_embeddings - 1}."
                )
            domain_id = domain_id.to(device=x.device)

        domain_feat = self.domain_emb(domain_id)
        domain_feat = domain_feat.unsqueeze(1).expand(-1, x.size(1), -1)
        x = torch.cat((x, domain_feat), dim=-1)

        # Preserve the released model's unmasked frame mean.
        return self.decoder(x).squeeze(-1).mean(dim=1)
