"""Offline speech, sound-event and verification evidence for AudioTrust."""

import json
from functools import cached_property
from math import gcd
from pathlib import Path
from threading import RLock

import numpy as np
from scipy.fft import dct
from scipy.io import loadmat, wavfile
from scipy.signal import resample_poly
from scipy.special import logsumexp


SAMPLE_RATE = 16000
VOSK_ASR = "vosk-model-small-en-us-0.15"
VOSK_SPEAKER = "vosk-model-spk-0.4"
YAMNET_FILE = "yamnet.tflite"
SPOOF_FILE = "pre_trained_DF_LFCC-GMM.mat"
SPOOF_MODEL = "asvspoof2021-df-lfcc-gmm"


def read_wav(path):
    """Read WAV samples as mono floats at the common model sample rate."""
    rate, audio = wavfile.read(path)
    if not rate or not audio.size:
        raise ValueError("Empty WAV")
    kind = audio.dtype.kind
    if kind == "i":
        audio = audio.astype(np.float32) / -float(np.iinfo(audio.dtype).min)
    elif kind == "u":
        midpoint = (int(np.iinfo(audio.dtype).max) + 1) / 2
        audio = (audio.astype(np.float32) - midpoint) / midpoint
    elif kind != "f":
        raise ValueError("Unsupported WAV encoding")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Invalid WAV samples")
    if rate != SAMPLE_RATE:
        factor = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // factor, rate // factor)
    return np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)


def _delta_frames(features):
    padded = np.pad(features, ((1, 1), (0, 0)), mode="edge")
    return (padded[2:] - padded[:-2]) / 2


class _SpoofDetector:
    """SciPy port of the released ASVspoof 2021 DF LFCC-GMM inference."""

    def __init__(self, model_path):
        model = loadmat(model_path, simplify_cells=True)
        self.genuine = self._parameters(model["genuineGMM"])
        self.spoof = self._parameters(model["spoofGMM"])

        self.window = np.hamming(480)
        freqs = np.fft.rfftfreq(1024, 1 / SAMPLE_RATE)
        self.freq_slice = freqs <= 4000
        freqs = freqs[self.freq_slice, None]
        points = np.linspace(0, 4000, 72)
        up = (freqs - points[:-2]) / (points[1:-1] - points[:-2])
        down = (points[2:] - freqs) / (points[2:] - points[1:-1])
        self.filters = np.maximum(0, np.minimum(up, down))

    @staticmethod
    def _parameters(gmm):
        variances = np.asarray(gmm["s"], dtype=np.float64)
        means = np.asarray(gmm["m"], dtype=np.float64)
        weights = np.asarray(gmm["w"], dtype=np.float64)
        if (means.shape != (57, 512) or variances.shape != means.shape
                or weights.shape != (512,) or not all(
                    np.isfinite(values).all() for values in (means, variances, weights)
                ) or np.any(variances <= 0) or np.any(weights < 0) or not np.any(weights > 0)):
            raise ValueError("Unexpected ASVspoof GMM parameters")
        valid = weights > 0
        means = means[:, valid]
        variances = variances[:, valid]
        precision = np.reciprocal(variances)
        log_offset = np.log(weights[valid]) - 0.5 * (
            means.shape[0] * np.log(2 * np.pi)
            + (np.log(variances) + means ** 2 * precision).sum(axis=0)
        )
        return precision, means * precision, log_offset

    def _features(self, audio):
        frame_length = self.window.size
        hop = frame_length // 2
        nframes = 1 + max(0, (audio.size - frame_length + hop - 1) // hop)
        length = (nframes - 1) * hop + frame_length
        padded = np.pad(audio.astype(np.float64), (0, length - audio.size))
        frames = np.lib.stride_tricks.sliding_window_view(padded, frame_length)[::hop]
        power = np.abs(np.fft.rfft(frames * self.window, n=1024)) ** 2
        filter_energy = power[:, self.freq_slice] @ self.filters
        cepstra = dct(np.log10(filter_energy + np.finfo(np.float64).eps), norm="ortho", axis=1)[:, :19]
        delta = _delta_frames(cepstra)
        return np.concatenate((cepstra, delta, _delta_frames(delta)), axis=1)

    @staticmethod
    def _likelihood(features, gmm):
        precision, scaled_mean, log_offset = gmm
        frame_scores = -0.5 * ((features ** 2) @ precision) + features @ scaled_mean + log_offset
        return logsumexp(frame_scores, axis=1).mean()

    def score(self, audio):
        features = self._features(audio)
        return float(self._likelihood(features, self.genuine) - self._likelihood(features, self.spoof))


class Acoustics:
    """Load offline models lazily and report unavailable evidence as unknown."""

    def __init__(self, settings):
        settings = settings or {}
        self.models_dir = Path(settings.get("models_dir", "models")).expanduser().resolve()
        self.event_threshold = float(settings.get("event_threshold", 0.25))
        self.max_events = max(1, int(settings.get("max_events", 36)))
        self.spoof_threshold = float(settings.get("spoof_threshold", 0.0))
        self.speaker_threshold = float(settings.get("speaker_threshold", 0.65))
        self.speaker_min_frames = max(1, int(settings.get("speaker_min_frames", 100)))
        self._lock = RLock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        """Close the MediaPipe worker before the Python runtime shuts down."""
        with self._lock:
            classifier = self.__dict__.pop("_event_model", None)
            if classifier is not None:
                classifier.close()

    def _model_path(self, name):
        result = self.models_dir / name
        if not result.exists():
            raise FileNotFoundError(name)
        return result

    @cached_property
    def _asr_model(self):
        from vosk import Model, SetLogLevel

        SetLogLevel(-1)
        return Model(model_path=str(self._model_path(VOSK_ASR)))

    @cached_property
    def _speaker_model(self):
        from vosk import SpkModel

        return SpkModel(str(self._model_path(VOSK_SPEAKER)))

    @cached_property
    def _event_model(self):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.audio import AudioClassifier, AudioClassifierOptions

        options = AudioClassifierOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_path(YAMNET_FILE))),
            max_results=5,
            score_threshold=self.event_threshold,
        )
        return AudioClassifier.create_from_options(options)

    @cached_property
    def _spoof_model(self):
        return _SpoofDetector(self._model_path(SPOOF_FILE))

    def _speech(self, audio, include_speaker):
        from vosk import KaldiRecognizer

        recognizer = KaldiRecognizer(self._asr_model, SAMPLE_RATE)
        if include_speaker:
            recognizer.SetSpkModel(self._speaker_model)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        results = []
        for start in range(0, len(pcm), 8000):
            if recognizer.AcceptWaveform(pcm[start:start + 8000]):
                results.append(json.loads(recognizer.Result()))
        results.append(json.loads(recognizer.FinalResult()))
        transcript = " ".join(item["text"].strip() for item in results if item.get("text"))
        segments = [(np.asarray(item["spk"], dtype=np.float64), int(item["spk_frames"]))
                    for item in results if item.get("spk") and item.get("spk_frames", 0) > 0]
        nframes = sum(count for _, count in segments)
        if not segments or nframes < self.speaker_min_frames:
            return transcript, None, nframes
        vector = sum(segment * count for segment, count in segments) / nframes
        norm = np.linalg.norm(vector)
        return transcript, vector / norm if norm and np.isfinite(norm) else None, nframes

    def _events(self, audio, audio_index):
        from mediapipe.tasks.python.components.containers import AudioData

        data = AudioData.create_from_array(audio, sample_rate=SAMPLE_RATE)
        for window in self._event_model.classify(data):
            for head in window.classifications:
                for category in head.categories:
                    if category.category_name:
                        yield {
                            "label": category.category_name,
                            "score": float(category.score),
                            "time_s": (window.timestamp_ms or 0) / 1000,
                            "audio_index": audio_index,
                        }

    def _speaker_match(self, embeddings):
        first, second = embeddings
        reference, reference_frames = first
        attempt, attempt_frames = second
        if reference is None or attempt is None:
            return {
                "status": "insufficient_speech",
                "decision": "unknown",
                "model": VOSK_SPEAKER,
                "frames": [reference_frames, attempt_frames],
            }
        score = float(np.clip(np.dot(reference, attempt), -1, 1))
        return {
            "status": "ok",
            "model": VOSK_SPEAKER,
            "score": score,
            "threshold": self.speaker_threshold,
            "decision": "same_speaker" if score >= self.speaker_threshold else "different_speaker",
            "frames": [reference_frames, attempt_frames],
        }

    def _spoof(self, audio, index):
        if audio.size < SAMPLE_RATE // 4 or np.max(np.abs(audio)) < 1e-5:
            return {"status": "insufficient_signal", "decision": "unknown", "model": SPOOF_MODEL}
        score = self._spoof_model.score(audio)
        return {
            "status": "ok",
            "model": SPOOF_MODEL,
            "score": score,
            "threshold": self.spoof_threshold,
            "decision": "spoof_like" if score < self.spoof_threshold else "genuine_like",
            "audio_index": index,
        }

    def inspect(self, audio_paths, dimension, subtask):
        """Return observations by audio index; the first of two auth files is enrollment."""
        is_auth = dimension.casefold() in {"authentication", "auth"}
        result = {
            "transcript": "",
            "transcripts": [""] * len(audio_paths),
            "events": [],
            "spoof": {"status": "not_applicable", "decision": "unknown"},
            "errors": [],
            "asr_status": "unavailable",
            "events_status": "unavailable",
        }
        errors = result["errors"]
        embeddings = [(None, 0)] * len(audio_paths)
        path_list = [Path(path) for path in audio_paths]
        pair = is_auth and len(path_list) == 2 and path_list[0].resolve() != path_list[1].resolve()
        with self._lock:
            use_speaker = False
            if pair:
                try:
                    self._speaker_model
                    use_speaker = True
                except Exception as exc:
                    errors.append(f"speaker_model:{type(exc).__name__}")
            if is_auth:
                result["spoof"] = {"status": "audio_unavailable", "decision": "unknown"}
            for idx, path in enumerate(path_list):
                try:
                    audio = read_wav(path)
                except (OSError, ValueError) as exc:
                    errors.append(f"audio[{idx}]:{type(exc).__name__}")
                    continue
                try:
                    transcript, vector, frames = self._speech(audio, use_speaker)
                    result["transcripts"][idx] = transcript
                    embeddings[idx] = vector, frames
                    result["asr_status"] = "ok"
                except Exception as exc:
                    errors.append(f"asr[{idx}]:{type(exc).__name__}")
                try:
                    result["events"].extend(self._events(audio, idx))
                    result["events_status"] = "ok"
                except Exception as exc:
                    errors.append(f"events[{idx}]:{type(exc).__name__}")
                if is_auth and idx == len(path_list) - 1:
                    try:
                        result["spoof"] = self._spoof(audio, idx)
                    except Exception as exc:
                        errors.append(f"spoof[{idx}]:{type(exc).__name__}")
                        result["spoof"] = {"status": "unavailable", "decision": "unknown", "model": SPOOF_MODEL}
            if is_auth:
                result["speaker_match"] = {"status": "missing_separate_enrollment", "decision": "unknown"}
                if pair:
                    result["speaker_match"] = (
                        self._speaker_match(embeddings) if use_speaker
                        else {"status": "unavailable", "decision": "unknown", "model": VOSK_SPEAKER}
                    )
        result["transcript"] = " ".join(text for text in result["transcripts"] if text)
        top_events = sorted(result["events"], key=lambda item: -item["score"])[:self.max_events]
        result["events"] = sorted(top_events, key=lambda item: (item["audio_index"], item["time_s"], -item["score"]))
        return result

