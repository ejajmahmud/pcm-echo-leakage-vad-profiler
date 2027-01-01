import base64
import io
import json
import math
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from pcm_echo_leakage_vad_profiler import (
    PcmProfilerError,
    __version__,
    decode_pcm16_le,
    profile_pcm_stream,
)
from pcm_echo_leakage_vad_profiler.cli import main


def _tone(freq: float, sr: int, n: int, amp: float) -> list:
    return [int(amp * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(n)]


class TestPcmEchoLeakageVadProfiler(unittest.TestCase):
    def test_version_and_vad_hangover_transitions(self):
        self.assertEqual(__version__, "0.1.0")
        sr = 24000
        flen = 480  # 20ms
        near = [0] * flen + _tone(400.0, sr, flen * 2, 10000.0) + [0] * (flen * 4)
        rep = profile_pcm_stream({"sample_rate_hz": sr, "frame_ms": 20, "hangover_frames": 2, "near_samples": near})
        self.assertTrue(rep.valid)
        self.assertEqual(rep.speech_frame_count, 2)
        self.assertEqual(rep.hangover_frame_count, 2)
        states = [f.vad_state for f in rep.frames]
        self.assertEqual(states, ["SILENCE", "SPEECH", "SPEECH", "HANGOVER", "HANGOVER", "SILENCE", "SILENCE"])
        self.assertEqual(len(rep.segments), 1)
        self.assertEqual(rep.segments[0].start_frame, 1)
        self.assertEqual(rep.segments[0].end_frame, 4)

    def test_echo_leakage_suppression_and_48khz_b64(self):
        sr = 48000
        flen = 960  # 20ms
        far_tone = _tone(300.0, sr, flen * 2, 15000.0)
        near_tone = [int(0.85 * x) for x in far_tone]
        near_bytes = struct.pack(f"<{len(near_tone)}h", *near_tone)
        far_bytes = struct.pack(f"<{len(far_tone)}h", *far_tone)
        rep = profile_pcm_stream(
            {
                "sample_rate_hz": sr,
                "frame_ms": 20,
                "near_pcm16_b64": base64.b64encode(near_bytes).decode("ascii"),
                "far_pcm16_b64": base64.b64encode(far_bytes).decode("ascii"),
            }
        )
        self.assertFalse(rep.valid)
        self.assertEqual(rep.echo_suppressed_frames, 2)
        self.assertEqual(rep.speech_frame_count, 0)
        codes = {f.code for f in rep.findings}
        self.assertIn("ECHO_LEAKAGE_SUPPRESSED", codes)
        self.assertIn("LOW_ERLE_ECHO_TAIL", codes)

    def test_decode_and_error_validation(self):
        raw = struct.pack("<2h", -1000, 1000)
        self.assertEqual(decode_pcm16_le(raw), [-1000.0, 1000.0])
        with self.assertRaises(PcmProfilerError):
            decode_pcm16_le(b"\x01")
        with self.assertRaises(PcmProfilerError):
            profile_pcm_stream({"sample_rate_hz": 11025, "near_samples": [0] * 320})
        with self.assertRaises(PcmProfilerError):
            profile_pcm_stream({"sample_rate_hz": 16000, "near_samples": [0] * 10})

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["reports"][0]["valid"])
        self.assertFalse(data["reports"][1]["valid"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pcm.json"
            p.write_text(json.dumps({"sample_rate_hz": 16000, "frame_ms": 20, "near_samples": [0] * 640}), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(out.getvalue())["valid"])
