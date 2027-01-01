"""Core pure-Python PCM frame DSP, residual echo leakage, and VAD hangover state machine."""
import base64
import math
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


SUPPORTED_SAMPLE_RATES = {16000, 24000, 48000}
INT16_MAX = 32768.0


class PcmProfilerError(ValueError):
    """Raised when PCM audio inputs or profiler settings are invalid."""


@dataclass(frozen=True)
class PcmFrameMetrics:
    """Computed acoustic and VAD telemetry for a single PCM frame."""

    frame_index: int
    start_ms: float
    end_ms: float
    rms: float
    dbfs: float
    zcr: float
    echo_leakage_ratio: float
    erle_db: Optional[float]
    vad_state: str
    echo_suppressed: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "start_ms": round(self.start_ms, 3),
            "end_ms": round(self.end_ms, 3),
            "rms": round(self.rms, 3),
            "dbfs": round(self.dbfs, 3),
            "zcr": round(self.zcr, 6),
            "echo_leakage_ratio": round(self.echo_leakage_ratio, 6),
            "erle_db": None if self.erle_db is None else round(self.erle_db, 3),
            "vad_state": self.vad_state,
            "echo_suppressed": self.echo_suppressed,
        }


@dataclass(frozen=True)
class VadTransition:
    """Recorded VAD state machine transition."""

    frame_index: int
    time_ms: float
    from_state: str
    to_state: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "time_ms": round(self.time_ms, 3),
            "from_state": self.from_state,
            "to_state": self.to_state,
        }


@dataclass(frozen=True)
class SpeechSegment:
    """Contiguous active speech + hangover span."""

    start_frame: int
    end_frame: int
    start_ms: float
    end_ms: float
    peak_dbfs: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_ms": round(self.start_ms, 3),
            "end_ms": round(self.end_ms, 3),
            "peak_dbfs": round(self.peak_dbfs, 3),
        }


@dataclass(frozen=True)
class PcmFinding:
    """Diagnostic warning or error detected in PCM stream."""

    code: str
    severity: str
    frame_index: int
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "frame_index": self.frame_index,
            "message": self.message,
        }


@dataclass(frozen=True)
class PcmProfileReport:
    """Aggregate PCM acoustic, echo leakage, and VAD state transition report."""

    valid: bool
    sample_rate_hz: int
    frame_ms: int
    total_frames: int
    speech_frame_count: int
    hangover_frame_count: int
    echo_suppressed_frames: int
    mean_dbfs: float
    mean_erle_db: Optional[float]
    frames: List[PcmFrameMetrics]
    transitions: List[VadTransition]
    segments: List[SpeechSegment]
    findings: List[PcmFinding] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "sample_rate_hz": self.sample_rate_hz,
            "frame_ms": self.frame_ms,
            "total_frames": self.total_frames,
            "speech_frame_count": self.speech_frame_count,
            "hangover_frame_count": self.hangover_frame_count,
            "echo_suppressed_frames": self.echo_suppressed_frames,
            "mean_dbfs": round(self.mean_dbfs, 3),
            "mean_erle_db": None if self.mean_erle_db is None else round(self.mean_erle_db, 3),
            "frames": [f.to_dict() for f in self.frames],
            "transitions": [t.to_dict() for t in self.transitions],
            "segments": [s.to_dict() for s in self.segments],
            "findings": [f.to_dict() for f in self.findings],
        }


def decode_pcm16_le(raw_bytes: bytes) -> List[float]:
    """Decode signed 16-bit little-endian PCM bytes into float sample magnitudes [-32768, 32767]."""
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) % 2 != 0:
        raise PcmProfilerError("PCM16 bytes length must be an even number of bytes")
    count = len(raw_bytes) // 2
    if count == 0:
        return []
    return [float(x) for x in struct.unpack(f"<{count}h", raw_bytes)]


def _normalize_samples(raw: Any, b64: Optional[str]) -> List[float]:
    if b64 is not None:
        if not isinstance(b64, str):
            raise PcmProfilerError("base64 PCM field must be a string")
        try:
            decoded = base64.b64decode(b64, validate=True)
        except Exception as exc:
            raise PcmProfilerError(f"invalid base64 PCM data: {exc}") from exc
        return decode_pcm16_le(decoded)
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise PcmProfilerError("samples must be a list of numbers")
    samples: List[float] = []
    for idx, val in enumerate(raw):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise PcmProfilerError(f"sample[{idx}] must be numeric")
        fval = float(val)
        if abs(fval) <= 1.0 and any(isinstance(v, float) and 0.0 < abs(v) <= 1.0 for v in raw[:32]):
            # Preserve float normalized streams scaled cleanly to int16 equivalent
            samples.append(fval * INT16_MAX)
        else:
            samples.append(fval)
    return samples


def _frame_rms(frame: Sequence[float]) -> float:
    if not frame:
        return 0.0
    return math.sqrt(sum(s * s for s in frame) / len(frame))


def _frame_zcr(frame: Sequence[float]) -> float:
    if len(frame) < 2:
        return 0.0
    crossings = 0
    prev = frame[0]
    for cur in frame[1:]:
        if (prev >= 0.0 > cur) or (prev < 0.0 <= cur):
            crossings += 1
        prev = cur
    return crossings / (len(frame) - 1)


def _max_abs_correlation(near: Sequence[float], far_window: Sequence[float], frame_len: int, max_lag: int) -> float:
    """Estimate maximum normalized echo correlation across causal lag offsets."""
    near_energy = sum(x * x for x in near)
    if near_energy <= 1e-9 or len(far_window) < frame_len:
        return 0.0
    best = 0.0
    limit = min(max_lag, len(far_window) - frame_len)
    for lag in range(0, limit + 1, max(1, frame_len // 16)):
        far_slice = far_window[len(far_window) - frame_len - lag : len(far_window) - lag]
        far_energy = sum(y * y for y in far_slice)
        if far_energy <= 1e-9:
            continue
        dot = sum(a * b for a, b in zip(near, far_slice))
        corr = abs(dot) / math.sqrt(near_energy * far_energy)
        if corr > best:
            best = corr
    return best


def profile_pcm_stream(payload: Dict[str, Any]) -> PcmProfileReport:
    """Profile 16/24/48kHz PCM near/far streams for RMS, ZCR, echo leakage, and VAD states."""
    if not isinstance(payload, dict):
        raise PcmProfilerError("payload must be a JSON object")

    sample_rate = payload.get("sample_rate_hz", 16000)
    if isinstance(sample_rate, bool) or sample_rate not in SUPPORTED_SAMPLE_RATES:
        raise PcmProfilerError(f"sample_rate_hz must be one of {sorted(SUPPORTED_SAMPLE_RATES)}")

    frame_ms = payload.get("frame_ms", 20)
    if isinstance(frame_ms, bool) or not isinstance(frame_ms, int) or frame_ms not in (10, 20, 30):
        raise PcmProfilerError("frame_ms must be 10, 20, or 30")

    vad_threshold_db = float(payload.get("vad_threshold_db", -35.0))
    hangover_frames = int(payload.get("hangover_frames", 5))
    echo_corr_gate = float(payload.get("echo_corr_gate", 0.55))
    max_leakage_warn = float(payload.get("max_leakage_ratio", 0.45))
    max_echo_tail_ms = int(payload.get("max_echo_tail_ms", 60))

    if hangover_frames < 0:
        raise PcmProfilerError("hangover_frames must be non-negative")
    if not (0.0 <= echo_corr_gate <= 1.0):
        raise PcmProfilerError("echo_corr_gate must be in [0.0, 1.0]")

    near = _normalize_samples(payload.get("near_samples"), payload.get("near_pcm16_b64"))
    far = _normalize_samples(payload.get("far_samples"), payload.get("far_pcm16_b64"))
    if not near:
        raise PcmProfilerError("near_samples or near_pcm16_b64 must contain at least one frame")

    frame_len = (sample_rate * frame_ms) // 1000
    total_frames = len(near) // frame_len
    if total_frames == 0:
        raise PcmProfilerError(f"near stream has fewer samples ({len(near)}) than one {frame_ms}ms frame ({frame_len})")

    max_lag_samples = (sample_rate * max_echo_tail_ms) // 1000
    state = "SILENCE"
    hang_rem = 0
    frames: List[PcmFrameMetrics] = []
    transitions: List[VadTransition] = []
    segments: List[SpeechSegment] = []
    findings: List[PcmFinding] = []
    erle_values: List[float] = []

    seg_start_idx: Optional[int] = None
    seg_peak_db = -120.0
    speech_frames = 0
    hangover_count = 0
    suppressed_count = 0

    for idx in range(total_frames):
        s_off = idx * frame_len
        e_off = s_off + frame_len
        near_frame = near[s_off:e_off]
        rms = _frame_rms(near_frame)
        dbfs = 20.0 * math.log10(max(rms, 1e-6) / INT16_MAX)
        zcr = _frame_zcr(near_frame)

        far_slice = far[s_off:e_off] if len(far) >= e_off else []
        far_rms = _frame_rms(far_slice) if far_slice else 0.0
        erle_db: Optional[float] = None
        leakage_ratio = 0.0
        echo_corr = 0.0

        if far_rms > 1.0:
            win_start = max(0, e_off - frame_len - max_lag_samples)
            far_win = far[win_start:e_off]
            echo_corr = _max_abs_correlation(near_frame, far_win, frame_len, max_lag_samples)
            leakage_ratio = min(1.0, (rms / far_rms) * max(echo_corr, 0.25))
            erle_db = 20.0 * math.log10(max(far_rms, 1e-6) / max(rms, 1e-6))
            erle_values.append(erle_db)

        raw_active = dbfs >= vad_threshold_db and zcr <= 0.45
        echo_suppressed = False
        if raw_active and echo_corr >= echo_corr_gate and leakage_ratio > max_leakage_warn:
            raw_active = False
            echo_suppressed = True
            suppressed_count += 1
            findings.append(
                PcmFinding(
                    "ECHO_LEAKAGE_SUPPRESSED",
                    "warning",
                    idx,
                    f"Residual echo leakage ratio {leakage_ratio:.2f} (corr={echo_corr:.2f}) suppressed false VAD trigger",
                )
            )

        prev_state = state
        if raw_active:
            state = "SPEECH"
            hang_rem = hangover_frames
            speech_frames += 1
        elif state in ("SPEECH", "HANGOVER") and hang_rem > 0:
            state = "HANGOVER"
            hang_rem -= 1
            hangover_count += 1
        else:
            state = "SILENCE"

        if state != prev_state:
            transitions.append(
                VadTransition(
                    frame_index=idx,
                    time_ms=float(idx * frame_ms),
                    from_state=prev_state,
                    to_state=state,
                )
            )
            if prev_state == "SILENCE" and state in ("SPEECH", "HANGOVER"):
                seg_start_idx = idx
                seg_peak_db = dbfs
            elif state == "SILENCE" and seg_start_idx is not None:
                segments.append(
                    SpeechSegment(
                        start_frame=seg_start_idx,
                        end_frame=idx - 1,
                        start_ms=float(seg_start_idx * frame_ms),
                        end_ms=float(idx * frame_ms),
                        peak_dbfs=seg_peak_db,
                    )
                )
                seg_start_idx = None
        elif seg_start_idx is not None and dbfs > seg_peak_db:
            seg_peak_db = dbfs

        frames.append(
            PcmFrameMetrics(
                frame_index=idx,
                start_ms=float(idx * frame_ms),
                end_ms=float((idx + 1) * frame_ms),
                rms=rms,
                dbfs=dbfs,
                zcr=zcr,
                echo_leakage_ratio=leakage_ratio,
                erle_db=erle_db,
                vad_state=state,
                echo_suppressed=echo_suppressed,
            )
        )

    if seg_start_idx is not None:
        segments.append(
            SpeechSegment(
                start_frame=seg_start_idx,
                end_frame=total_frames - 1,
                start_ms=float(seg_start_idx * frame_ms),
                end_ms=float(total_frames * frame_ms),
                peak_dbfs=seg_peak_db,
            )
        )

    mean_dbfs = sum(f.dbfs for f in frames) / len(frames)
    mean_erle = (sum(erle_values) / len(erle_values)) if erle_values else None
    if mean_erle is not None and mean_erle < 6.0:
        findings.append(
            PcmFinding(
                "LOW_ERLE_ECHO_TAIL",
                "error",
                0,
                f"Mean ERLE {mean_erle:.2f} dB is below 6.0 dB acoustic isolation floor",
            )
        )

    has_error = any(f.severity == "error" for f in findings)
    return PcmProfileReport(
        valid=not has_error,
        sample_rate_hz=sample_rate,
        frame_ms=frame_ms,
        total_frames=total_frames,
        speech_frame_count=speech_frames,
        hangover_frame_count=hangover_count,
        echo_suppressed_frames=suppressed_count,
        mean_dbfs=mean_dbfs,
        mean_erle_db=mean_erle,
        frames=frames,
        transitions=transitions,
        segments=segments,
        findings=findings,
    )
