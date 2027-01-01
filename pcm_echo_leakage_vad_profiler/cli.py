"""CLI entrypoint for pcm-echo-leakage-vad-profiler."""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import PcmProfilerError, profile_pcm_stream


def _sine_wave(freq_hz: float, sample_rate: int, count: int, amp: float) -> List[int]:
    return [int(amp * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)) for i in range(count)]


def _demo_payloads() -> List[Dict[str, Any]]:
    sr = 16000
    f_len = 320  # 20ms
    clean_near = [0] * (f_len * 2) + _sine_wave(440.0, sr, f_len * 3, 9000.0) + [0] * (f_len * 4)
    clean_far = [0] * len(clean_near)

    echo_wave = _sine_wave(320.0, sr, f_len * 3, 14000.0)
    bleed_wave = [int(0.8 * s) for s in echo_wave]
    echo_near = [0] * f_len + bleed_wave + [0] * f_len
    echo_far = [0] * f_len + echo_wave + [0] * f_len
    return [
        {"sample_rate_hz": sr, "frame_ms": 20, "hangover_frames": 2, "near_samples": clean_near, "far_samples": clean_far},
        {"sample_rate_hz": sr, "frame_ms": 20, "hangover_frames": 2, "near_samples": echo_near, "far_samples": echo_far},
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pcm-echo-leakage-vad-profiler",
        description="Profile 16kHz/24kHz/48kHz PCM RMS, ZCR, echo leakage, and VAD hangover transitions.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in clean speech and echo-bleed demos")
    parser.add_argument("--input", type=str, help="Path to JSON PCM payload")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        reports = [profile_pcm_stream(p).to_dict() for p in _demo_payloads()]
        if args.json:
            print(json.dumps({"demo": True, "reports": reports}, indent=2))
        else:
            for idx, rep in enumerate(reports, start=1):
                print(
                    f"demo[{idx}] valid={rep['valid']} frames={rep['total_frames']} "
                    f"speech={rep['speech_frame_count']} hangover={rep['hangover_frame_count']} "
                    f"suppressed={rep['echo_suppressed_frames']}"
                )
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        report = profile_pcm_stream(payload)
    except (OSError, json.JSONDecodeError, PcmProfilerError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"valid={report.valid} frames={report.total_frames} speech={report.speech_frame_count} "
            f"hangover={report.hangover_frame_count} suppressed={report.echo_suppressed_frames}"
        )
        for f in report.findings:
            print(f"[{f.severity}] {f.code} (frame {f.frame_index}): {f.message}")
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
