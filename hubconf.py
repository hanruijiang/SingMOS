"""Torch Hub entry point for SingMOS-Pro inference."""

dependencies = ["torch", "s3prl"]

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
    """Load SingMOS-Pro weights from the release or a local checkpoint.

    Set pretrained=False when providing a local model_path.
    The returned model is in evaluation mode on CPU. Use model.to(device)
    to move it to another device.
    """
    if pretrained and model_path is not None:
        raise ValueError("When model_path is provided, set pretrained=False.")

    if not pretrained and model_path is None:
        raise ValueError("When pretrained=False, please provide a valid model_path.")

    model = _MOS_Predictor()
    if pretrained:
        state_dict = torch.hub.load_state_dict_from_url(
            _CHECKPOINT_URL, map_location="cpu", progress=progress
        )
    else:
        state_dict = torch.load(model_path, map_location="cpu")

    model.load_state_dict(state_dict)
    return model.eval()
