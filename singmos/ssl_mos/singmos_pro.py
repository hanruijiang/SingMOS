"""SingMOS-Pro singing naturalness predictor."""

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
        wav = wav.to(dtype=next(self.ssl_model.parameters()).dtype)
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
    """Predict singing naturalness MOS."""

    def __init__(self):
        super().__init__()
        self.ssl_model = SSL_Model()
        self.domain_emb = nn.Embedding(6, 128)
        self.decoder = Projection_Layer()

    def forward(self, audio, audio_length, *, domain_id=None):
        """Score 16 kHz mono waveforms of shape [B, T] or [B, 1, T]."""
        if not isinstance(audio, torch.Tensor) or not audio.is_floating_point():
            raise TypeError("audio must be a floating-point tensor.")
        if audio.ndim == 3 and audio.size(1) == 1:
            audio = audio.squeeze(1)
        if audio.ndim != 2 or audio.numel() == 0:
            raise ValueError("Expected non-empty mono audio [B, T] or [B, 1, T].")

        batch_size, num_samples = audio.shape
        if (
            not isinstance(audio_length, torch.Tensor)
            or audio_length.dtype not in _INTEGER_DTYPES
        ):
            raise TypeError("audio_length must be an integer tensor.")
        if audio_length.shape != (batch_size,):
            raise ValueError("audio_length must have shape [B].")
        audio_length = audio_length.to(dtype=torch.long)
        if ((audio_length <= 0) | (audio_length > num_samples)).any():
            raise ValueError("audio_length must be positive and not exceed T.")

        if domain_id is not None:
            if (
                not isinstance(domain_id, torch.Tensor)
                or domain_id.dtype not in _INTEGER_DTYPES
            ):
                raise TypeError("domain_id must be an integer tensor.")
            if domain_id.shape != (batch_size,):
                raise ValueError("domain_id must have shape [B].")
            domain_id = domain_id.to(dtype=torch.long)
            if ((domain_id < 0) | (domain_id >= self.domain_emb.num_embeddings)).any():
                raise ValueError("domain_id must be between 0 and 5.")

        x = self.ssl_model(audio, audio_length)

        if domain_id is None:
            domain_id = torch.ones(batch_size, dtype=torch.long, device=x.device)
        else:
            domain_id = domain_id.to(device=x.device)

        domain_feat = self.domain_emb(domain_id)
        domain_feat = domain_feat.unsqueeze(1).expand(-1, x.size(1), -1)
        x = torch.cat((x, domain_feat), dim=-1)
        return self.decoder(x).squeeze(-1).mean(dim=1)
