"""
Re-export shim for `AudioEngine` (`vision_pipeline/audio_engine.py` -> `src/rendering/audio_engine.py`).
"""

from src.rendering.audio_engine import (
    AudioEngine,
    DEFAULT_KOKORO_ENDPOINT,
    DEFAULT_KOKORO_SPEED,
    DEFAULT_VOICE,
)

__all__ = [
    "AudioEngine",
    "DEFAULT_KOKORO_ENDPOINT",
    "DEFAULT_KOKORO_SPEED",
    "DEFAULT_VOICE",
]
