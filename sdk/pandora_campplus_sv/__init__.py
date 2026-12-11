"""Pandora CAM++ Speaker Verification Python SDK."""
from pandora_runtime import CpuOptions, QnnOptions, Runtime

from .gallery import IdentifyCandidate, IdentifyResult, SpeakerEntry, SpeakerGallery
from .model import (
    CampplusSVError,
    ModelInfo,
    SpeakerVerificationModel,
    VerificationResult,
)

__all__ = [
    "CampplusSVError",
    "CpuOptions",
    "IdentifyCandidate",
    "IdentifyResult",
    "ModelInfo",
    "QnnOptions",
    "Runtime",
    "SpeakerEntry",
    "SpeakerGallery",
    "SpeakerVerificationModel",
    "VerificationResult",
]
__version__ = "1.0.0"
