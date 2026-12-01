"""Torch Hub entry point for SingMOS-Pro."""

dependencies = ["torch", "torchaudio", "s3prl"]

import os
import typing

import torch

from singmos.ssl_mos.singmos_pro import MOS_Predictor as _MOS_Predictor


_CHECKPOINT_URL = (
    "https://github.com/South-Twilight/SingMOS/releases/download/ckpt_v3/"
    "ft_wav2vec2_large_ll60k_mdf_p1_200epochs_all_192epochs.pth"
)


def singmos_pro(
    pretrained: bool = True,
    *,
    model_path: typing.Optional[typing.Union[str, os.PathLike]] = None,
    progress: bool = True,
) -> _MOS_Predictor:
    """Load SingMOS-Pro on CPU in evaluation mode.

    Set pretrained=False to load a local checkpoint from model_path.
    """
    if pretrained and model_path is not None:
        raise ValueError("Set pretrained=False when providing model_path.")
    if not pretrained and model_path is None:
        raise ValueError("Provide model_path when pretrained=False.")

    model = _MOS_Predictor()
    if pretrained:
        state_dict = torch.hub.load_state_dict_from_url(
            _CHECKPOINT_URL,
            map_location="cpu",
            progress=progress,
            weights_only=True,
        )
    else:
        state_dict = torch.load(
            model_path, map_location="cpu", weights_only=True
        )

    model.load_state_dict(state_dict)
    return model.eval()
