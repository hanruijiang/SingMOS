"""Inference architecture for the released SingMOS-Pro checkpoint.

Reference: https://github.com/unilight/sheet
"""

import torch
import torch.nn as nn
from s3prl.nn import S3PRLUpstream


class SSL_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.ssl_model = S3PRLUpstream("wav2vec2_large_ll60k")

    def forward(self, wav, wav_length):
        if wav.ndim == 3:
            wav = wav.squeeze(1)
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
        """Return one MOS per 16 kHz waveform.

        audio: [B, T] or [B, 1, T]; audio_length: [B] in samples.
        domain_id: optional [B] integer tensor; defaults to 1.
        """
        x = self.ssl_model(audio, audio_length)
        if domain_id is None:
            domain_id = torch.ones(x.size(0), dtype=torch.long, device=x.device)
        domain_feat = self.domain_emb(domain_id.to(device=x.device, dtype=torch.long))
        domain_feat = domain_feat.unsqueeze(1).expand(-1, x.size(1), -1)
        x = torch.cat((x, domain_feat), dim=-1)

        # Preserve the released model's unmasked frame mean.
        return self.decoder(x).squeeze(-1).mean(dim=1)
