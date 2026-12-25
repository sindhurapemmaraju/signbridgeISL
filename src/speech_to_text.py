"""Microphone capture and Speech-to-Text transcription for Voice to ISL."""

from __future__ import annotations

import io
import subprocess
import wave
from dataclasses import dataclass
from typing import Optional

import numpy as np
import speech_recognition as sr

try:
    import sounddevice as _sd
except Exception:
    _sd = None


@dataclass
class TranscriptionResult:
    """Structured result from speech recognition."""

    success: bool
    text: str
    error_message: Optional[str] = None


def _numpy_pcm16_to_wav_bytes(audio_int16: np.ndarray, sample_rate: int) -> bytes:
    """Encode a mono int16 NumPy array into in-memory WAV bytes."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())
    return buffer.getvalue()


def list_input_microphones() -> list[str]:
    """Return available audio input device names on the local machine."""
    if _sd is None:
        return []
    try:
        devices = _sd.query_devices()
        return [
            d["name"]
            for d in devices
            if isinstance(d, dict) and d.get("max_input_channels", 0) > 0
        ]
    except Exception:
        return []


def _wav_bytes_to_flac_bytes(wav_bytes: bytes) -> bytes:
    """Convert WAV bytes to FLAC bytes using the bundled arm64/cross-platform ffmpeg."""
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-f",
            "flac",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise OSError(f"ffmpeg FLAC conversion failed: {stderr or 'empty output'}")
    return proc.stdout


class _AudioDataWithFFmpegFallback(sr.AudioData):
    """AudioData that falls back to imageio-ffmpeg when bundled flac cannot run."""

    def get_flac_data(
        self,
        convert_rate: Optional[int] = None,
        convert_width: Optional[int] = None,
    ) -> bytes:
        try:
            return super().get_flac_data(convert_rate=convert_rate, convert_width=convert_width)
        except OSError:
            if self.sample_width > 3 and convert_width is None:
                convert_width = 3
            wav_bytes = self.get_wav_data(convert_rate, convert_width)
            return _wav_bytes_to_flac_bytes(wav_bytes)


def transcribe_audio_bytes(
    audio_bytes: bytes,
    language: str = "en-IN",
) -> TranscriptionResult:
    """Transcribe WAV/PCM audio bytes (e.g. from ``st.audio_input``) to English text."""
    if not audio_bytes:
        return TranscriptionResult(
            success=False,
            text="",
            error_message="No audio data received. Please record again or type your message.",
        )

    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            raw_audio = recognizer.record(source)
        audio_data = _AudioDataWithFFmpegFallback(
            raw_audio.frame_data,
            raw_audio.sample_rate,
            raw_audio.sample_width,
        )
    except Exception as exc:
        return TranscriptionResult(
            success=False,
            text="",
            error_message=f"Could not read recorded audio: {exc}",
        )

    try:
        transcript = recognizer.recognize_google(audio_data, language=language)
        transcript = transcript.strip()
        if not transcript:
            return TranscriptionResult(
                success=False,
                text="",
                error_message="Speech was empty. Please speak clearly or enter text manually.",
            )
        return TranscriptionResult(success=True, text=transcript)
    except sr.UnknownValueError:
        return TranscriptionResult(
            success=False,
            text="",
            error_message="Could not understand the audio clearly. Try again or edit text manually.",
        )
    except sr.RequestError as exc:
        return TranscriptionResult(
            success=False,
            text="",
            error_message=(
                f"Speech recognition service unavailable ({exc}). "
                "Please check your internet connection or use manual text input."
            ),
        )


def record_and_transcribe_microphone(
    duration_seconds: float = 4.0,
    sample_rate: int = 16000,
    language: str = "en-IN",
) -> TranscriptionResult:
    """Capture audio directly from the laptop microphone via ``sounddevice`` and transcribe."""
    if duration_seconds <= 0:
        return TranscriptionResult(
            success=False,
            text="",
            error_message="Recording duration must be positive.",
        )

    if _sd is None:
        return TranscriptionResult(
            success=False,
            text="",
            error_message=(
                "System microphone capture is unavailable in this environment. "
                "Use the Browser Microphone tab or enter text manually."
            ),
        )

    try:
        num_samples = int(duration_seconds * sample_rate)
        recording = _sd.rec(
            num_samples,
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
        )
        _sd.wait()
    except Exception as exc:
        return TranscriptionResult(
            success=False,
            text="",
            error_message=(
                f"Microphone capture failed ({exc}). "
                "Ensure microphone permissions are enabled in Windows Settings."
            ),
        )

    if recording.size == 0 or int(np.max(np.abs(recording))) < 50:
        return TranscriptionResult(
            success=False,
            text="",
            error_message="No speech detected from microphone. Please speak louder or use text input.",
        )

    wav_bytes = _numpy_pcm16_to_wav_bytes(recording.reshape(-1), sample_rate)
    return transcribe_audio_bytes(wav_bytes, language=language)
