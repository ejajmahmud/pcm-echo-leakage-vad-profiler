"""Pure-Python 16kHz/24kHz/48kHz PCM RMS, ZCR, echo leakage, and VAD hangover profiler."""
from .core import (
    SUPPORTED_SAMPLE_RATES,
    PcmFinding,
    PcmFrameMetrics,
    PcmProfileReport,
    PcmProfilerError,
    SpeechSegment,
    VadTransition,
    decode_pcm16_le,
    profile_pcm_stream,
)

__version__ = "0.1.0"
__all__ = [
    "SUPPORTED_SAMPLE_RATES",
    "PcmFinding",
    "PcmFrameMetrics",
    "PcmProfileReport",
    "PcmProfilerError",
    "SpeechSegment",
    "VadTransition",
    "decode_pcm16_le",
    "profile_pcm_stream",
]
