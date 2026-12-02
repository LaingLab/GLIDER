"""
Audio Nodes - Audio playback for experiments.

Provides an AudioPlayback node that plays WAV/MP3 files through
a user-selected sound output device. Playback is non-blocking:
the node starts audio in the background and immediately fires
the next exec output.

Requires: sounddevice, soundfile (WAV), pydub (MP3 support).
"""

import asyncio
import logging

from glider.nodes.base_node import (
    GliderNode,
    NodeCategory,
    NodeDefinition,
    PortDefinition,
    PortType,
)

logger = logging.getLogger(__name__)


class AudioPlaybackNode(GliderNode):
    """Play a WAV or MP3 audio file through a selected output device."""

    definition = NodeDefinition(
        name="AudioPlayback",
        category=NodeCategory.INTERFACE,
        description="Play an audio file (WAV/MP3)",
        inputs=[
            PortDefinition("exec", PortType.EXEC, description="Execution input"),
            PortDefinition("Volume", PortType.DATA, float, 1.0, "Playback volume (0.0-1.0)"),
        ],
        outputs=[
            PortDefinition("next", PortType.EXEC, description="Triggers after playback starts"),
            PortDefinition("playing", PortType.DATA, str, "", "File path of audio being played"),
            PortDefinition(
                "error", PortType.DATA, str, "", "Error message if playback/load failed"
            ),
        ],
        color="#5a4a2d",
    )

    PROPERTIES_SCHEMA = [
        {
            "key": "file_path",
            "label": "File",
            "type": "str",
            "default": "",
            "help": "Audio file to play.",
        },
        {
            "key": "volume",
            "label": "Volume",
            "type": "float",
            "default": 1.0,
            "min": 0,
            "max": 1,
            "help": "0–1. Overridden by the Volume input when connected.",
        },
        {
            "key": "device_index",
            "label": "Output device",
            "type": "int",
            "default": None,
            "help": "Sound output device index; null for the system default.",
        },
        {
            "key": "device_name",
            "label": "Output device name",
            "type": "str",
            "default": "",
            "help": "Name of the chosen output device, for display.",
        },
    ]

    def __init__(self):
        super().__init__()
        for field in self.PROPERTIES_SCHEMA:
            self._state.setdefault(field["key"], self.setting(field["key"]))
        self._cached_audio = None  # (data, samplerate)
        self._cached_path = None

    def update_event(self) -> None:
        """Called when inputs change."""
        pass

    async def execute(self) -> None:
        """Load and play the audio file, then fire the next exec output."""
        file_path = self.setting("file_path")
        if not file_path:
            logger.warning("AudioPlayback: no file path set")
            await self._fire_exec_output("next")
            return

        # Read volume from connected input or fall back to state
        volume = self.get_input_by_name("Volume")
        if volume is None:
            volume = self.setting("volume")
        volume = max(0.0, min(1.0, float(volume)))

        device_index = self.setting("device_index")

        try:
            import numpy as np

            if self._cached_path == file_path and self._cached_audio is not None:
                data, samplerate = self._cached_audio
            else:
                data, samplerate = await asyncio.to_thread(self._load_audio, file_path)
                self._cached_audio = (data, samplerate)
                self._cached_path = file_path

            # Apply volume scaling
            if volume != 1.0:
                data = (data * volume).astype(np.float32)

            import sounddevice as sd

            # Start playback first; only emit the "playing" event if sd.play()
            # returns without error.  This keeps the CSV honest: a row means the
            # device actually started playing.
            sd.play(data, samplerate, device=device_index)
            self.set_output(1, file_path)
            logger.info(
                f"AudioPlayback: playing '{file_path}' "
                f"(sr={samplerate}, vol={volume}, device={device_index})"
            )
        except ImportError as e:
            err_msg = f"Missing audio package: {e}"
            logger.error(f"AudioPlayback: missing dependency - {e}")
            self.set_output(2, f"{file_path}: {err_msg}")
            self.set_error(err_msg)
        except Exception as e:
            err_msg = str(e)
            logger.error(f"AudioPlayback: playback error - {err_msg}")
            self.set_output(2, f"{file_path}: {err_msg}")
            self.set_error(err_msg)

        await self._fire_exec_output("next")

    @staticmethod
    def _load_audio(file_path: str):
        """
        Load an audio file and return (numpy_array, samplerate).

        Tries soundfile first (supports WAV, FLAC, OGG, MP3 via libsndfile).
        Falls back to pydub for MP3 if soundfile cannot handle it.
        """
        import soundfile as sf

        try:
            data, samplerate = sf.read(file_path, dtype="float32")
            return data, samplerate
        except Exception:
            # soundfile couldn't decode this format; try pydub for MP3
            if not file_path.lower().endswith(".mp3"):
                raise

        import numpy as np
        from pydub import AudioSegment

        seg = AudioSegment.from_mp3(file_path)
        samplerate = seg.frame_rate
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
        # Normalise int samples to -1..1
        samples = samples / (2 ** (seg.sample_width * 8 - 1))
        if seg.channels > 1:
            samples = samples.reshape(-1, seg.channels)
        return samples, samplerate

    async def stop(self) -> None:
        """Stop any active playback."""
        try:
            import sounddevice as sd

            sd.stop()
        except ImportError:
            pass  # no sounddevice means nothing can be playing

    def exec_output(self, index: int = 0) -> None:
        """Trigger execution output."""
        for callback in self._update_callbacks:
            callback("next", True)


def register_audio_nodes(flow_engine) -> None:
    """Register audio nodes with the flow engine."""
    flow_engine.register_node("AudioPlayback", AudioPlaybackNode)
    logger.info("Registered audio nodes")
