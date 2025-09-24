"""Utility helpers for working with the Kokoro TTS model."""
from __future__ import annotations

import importlib
import io
import re
import threading
import time
from dataclasses import dataclass
from typing import Dict, Generator, Iterable, List, Optional, Tuple

import numpy as np


@dataclass
class SynthesisChunk:
    """A single streamed synthesis result produced for a text chunk."""

    index: int
    total: int
    text: str
    audio: np.ndarray
    sample_rate: int


class KokoroTTS:
    """Convenience wrapper around the Kokoro 82M model with streaming support."""

    _model_lock = threading.Lock()

    def __init__(
        self,
        repo_id: str = "hexgrad/Kokoro-82M",
        default_voice: str = "Heart",
        device: Optional[str] = None,
        target_sample_rate: int = 24000,
    ) -> None:
        self.repo_id = repo_id
        self.default_voice = default_voice
        self.device = device
        self.target_sample_rate = target_sample_rate

        self._kokoro = None
        self._tokenizer = None
        self._model = None
        self._voices = None

    # ------------------------------------------------------------------
    # lazy loading helpers
    # ------------------------------------------------------------------
    def _ensure_backend(self) -> None:
        if self._kokoro is not None:
            return

        try:
            self._kokoro = importlib.import_module("kokoro")
        except ModuleNotFoundError as exc:  # pragma: no cover - informative error path
            raise RuntimeError(
                "The 'kokoro' package is required. Install it with `pip install kokoro-tts`."
            ) from exc

    def _ensure_model(self) -> None:
        if self._model is not None and self._tokenizer is not None and self._voices is not None:
            return

        self._ensure_backend()

        with self._model_lock:
            if self._model is not None:
                return

            kokoro = self._kokoro

            # Multiple packaging layouts exist in the wild. We try a couple of well-known ones
            # so the UI continues to work even if the user installs a slightly different wheel.
            loader_error: Optional[Exception] = None

            # Strategy #1: the high-level `Kokoro` convenience class.
            try:
                KokoroClass = getattr(kokoro, "Kokoro")
                self._model = KokoroClass.from_pretrained(self.repo_id, device=self.device)
                self._tokenizer = getattr(self._model, "tokenizer", None)
                if hasattr(self._model, "voices"):
                    self._voices = self._normalise_voice_table(self._model.voices)
                elif hasattr(self._model, "list_voices"):
                    self._voices = {name: name for name in self._model.list_voices()}
                else:
                    self._voices = None
                return
            except Exception as exc:  # pragma: no cover - fallback behaviour
                loader_error = exc
                self._model = None
                self._tokenizer = None
                self._voices = None

            # Strategy #2: functional loader helpers.
            try:
                load_model = getattr(kokoro, "load_model")
                self._model = load_model(self.repo_id, device=self.device)
                load_tokenizer = getattr(kokoro, "load_tokenizer", None)
                if load_tokenizer is not None:
                    self._tokenizer = load_tokenizer()
                else:
                    self._tokenizer = getattr(self._model, "tokenizer", None)

                load_voices = getattr(kokoro, "load_voices", None)
                if load_voices is not None:
                    voices_raw = load_voices()
                    self._voices = self._normalise_voice_table(voices_raw)
                else:
                    self._voices = None
                return
            except Exception as exc:  # pragma: no cover - fallback behaviour
                loader_error = exc
                self._model = None
                self._tokenizer = None
                self._voices = None

            raise RuntimeError(
                "Unable to initialise the Kokoro model. Please verify the installed 'kokoro' "
                "package exposes a `Kokoro.from_pretrained` method or the helper functions "
                "`load_model`, `load_tokenizer`, and `load_voices`."
            ) from loader_error

    # ------------------------------------------------------------------
    def list_voices(self) -> List[str]:
        self._ensure_model()

        if not self._voices:
            # Best-effort fallback: attempt to query via a helper on the model.
            if hasattr(self._model, "list_voices"):
                voices = self._model.list_voices()
                return sorted(set(self._standardise_voice_name(v) for v in voices))
            return [self._standardise_voice_name(self.default_voice)]

        return sorted(self._voices.keys())

    # ------------------------------------------------------------------
    def generate_stream(
        self,
        text: str,
        voice: Optional[str] = None,
        *,
        chunk_char_limit: int = 300,
        chunk_overlap_sentences: int = 0,
        strip_silence: bool = False,
    ) -> Generator[SynthesisChunk, None, Tuple[np.ndarray, int]]:
        """Generate audio for ``text`` voice-by-voice, streaming chunk results.

        The generator yields :class:`SynthesisChunk` instances and, once fully consumed,
        returns the concatenated audio array and sample rate.
        """

        cleaned = self._clean_text(text)
        if not cleaned:
            raise ValueError("Text input is empty after cleaning.")

        voice_choice = self._resolve_voice(voice)
        chunks = list(self._chunk_text(cleaned, chunk_char_limit))
        total = len(chunks)

        if total == 0:
            raise ValueError("No text chunks were produced; please provide more input text.")

        audio_segments: List[np.ndarray] = []
        sample_rate = self.target_sample_rate

        for idx, chunk_text in enumerate(chunks, start=1):
            audio, sample_rate = self._synthesise(chunk_text, voice_choice)
            if strip_silence:
                audio = self._strip_leading_trailing_silence(audio)

            audio_segments.append(audio)
            yield SynthesisChunk(index=idx, total=total, text=chunk_text, audio=audio, sample_rate=sample_rate)

        concatenated = self._concatenate(audio_segments)
        return concatenated, sample_rate

    # ------------------------------------------------------------------
    def to_wav_bytes(self, audio: np.ndarray, sample_rate: int) -> bytes:
        """Convert a mono float32 array in the range [-1, 1] into 16-bit WAV bytes."""
        if audio.ndim != 1:
            # Flatten any remaining dimensions (e.g. [channels, samples]) to mono.
            audio = audio.reshape(-1)

        clipped = np.clip(audio, -1.0, 1.0)
        int16_audio = np.asarray((clipped * 32767).round(), dtype=np.int16)

        buffer = io.BytesIO()
        with io.BufferedWriter(buffer, buffer_size=1024 * 32) as buff:
            import wave

            with wave.open(buff, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(int16_audio.tobytes())
        return buffer.getvalue()

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _synthesise(self, text: str, voice: str) -> Tuple[np.ndarray, int]:
        self._ensure_model()

        kokoro = self._kokoro
        model = self._model

        # Normalise voice lookup when we have metadata.
        voice_handle = None
        if self._voices:
            voice_handle = self._voices.get(self._standardise_voice_name(voice))

        # Strategy #1: high-level API on the model instance.
        if hasattr(model, "generate"):
            try:
                audio = model.generate(text=text, voice=voice_handle or voice)
                if isinstance(audio, tuple) and len(audio) == 2:
                    audio, sample_rate = audio
                else:
                    sample_rate = getattr(model, "sample_rate", self.target_sample_rate)
                audio_np = self._to_numpy(audio)
                return audio_np, sample_rate
            except TypeError:
                # Some APIs expect different positional args; fall through to other strategies.
                pass

        # Strategy #2: separate tokenizer + model call.
        tokens = None
        if self._tokenizer is not None:
            tokenizer = self._tokenizer
            if callable(tokenizer):
                tokens = tokenizer(text)
            elif hasattr(tokenizer, "encode"):
                tokens = tokenizer.encode(text)

        if tokens is None:
            # last resort: try to use a helper provided by the package
            encode = getattr(kokoro, "encode", None)
            if encode is not None:
                tokens = encode(text)

        if tokens is None:
            raise RuntimeError(
                "Failed to obtain tokenised text for Kokoro. Please update the `KokoroTTS` wrapper "
                "to match the installed package version."
            )

        infer = None
        if hasattr(self._model, "generate"):
            infer = self._model.generate
        else:
            infer = getattr(kokoro, "generate", None)

        if infer is None:
            raise RuntimeError(
                "The Kokoro package does not expose a callable `generate` function."
            )

        audio = infer(tokens, voice=voice_handle or voice)
        audio_np = self._to_numpy(audio)
        sample_rate = getattr(self._model, "sample_rate", self.target_sample_rate)
        return audio_np, sample_rate

    @staticmethod
    def _to_numpy(audio: Iterable) -> np.ndarray:
        if isinstance(audio, np.ndarray):
            return audio.astype(np.float32)
        try:
            import torch

            if isinstance(audio, torch.Tensor):
                return audio.detach().cpu().numpy().astype(np.float32)
        except ModuleNotFoundError:
            pass

        return np.asarray(audio, dtype=np.float32)

    @staticmethod
    def _concatenate(segments: List[np.ndarray]) -> np.ndarray:
        if not segments:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(segments)

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def _resolve_voice(self, requested: Optional[str]) -> str:
        choice = requested or self.default_voice
        standard = self._standardise_voice_name(choice)
        available = self.list_voices()
        if standard not in available:
            # fall back to default if unknown
            standard = self._standardise_voice_name(self.default_voice)
        return standard

    @staticmethod
    def _standardise_voice_name(name: str) -> str:
        return name.strip().lower().replace("_", " ")

    def _normalise_voice_table(self, voices_raw: Dict) -> Dict[str, object]:
        voices: Dict[str, object] = {}
        if isinstance(voices_raw, dict):
            for key, value in voices_raw.items():
                if isinstance(value, dict):
                    # nested language -> voice mapping
                    for nested_key, nested_value in value.items():
                        voices[self._standardise_voice_name(nested_key)] = nested_value
                else:
                    voices[self._standardise_voice_name(key)] = value
        return voices

    @staticmethod
    def _chunk_text(text: str, limit: int) -> Iterable[str]:
        # Primary split: sentences.
        sentences = re.split(r"(?<=[.!?])\s+", text)
        buffer: List[str] = []
        current_length = 0
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if current_length + len(sentence) <= limit:
                buffer.append(sentence)
                current_length += len(sentence) + 1
                continue

            if buffer:
                yield " ".join(buffer)
                buffer = []
                current_length = 0

            if len(sentence) <= limit:
                buffer.append(sentence)
                current_length = len(sentence)
            else:
                # Hard split for very long sentences.
                for i in range(0, len(sentence), limit):
                    yield sentence[i : i + limit]

        if buffer:
            yield " ".join(buffer)

    @staticmethod
    def _strip_leading_trailing_silence(audio: np.ndarray, threshold: float = 1e-3) -> np.ndarray:
        if audio.size == 0:
            return audio
        abs_audio = np.abs(audio)
        start_indices = np.where(abs_audio > threshold)[0]
        if start_indices.size == 0:
            return np.zeros(0, dtype=audio.dtype)
        start = start_indices[0]
        end = start_indices[-1] + 1
        return audio[start:end]


def timestamp_label() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
