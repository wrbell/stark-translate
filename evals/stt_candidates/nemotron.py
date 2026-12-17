"""NVIDIA Nemotron 3.5 ASR streaming 0.6B through transformers (venv `stark-hfasr`).

A cache-aware FastConformer-RNNT with a language prompt (`en-US`, `es-ES`, or `auto`).
It is a different model from the closed `streaming_stt` arm: it is trained for chunked input.
The model card gives two runtimes (NeMo and transformers >= 5.13). This adapter uses
transformers because its streaming API takes chunks of mel frames directly.

Offline: `transcribe(paths, lang)`. With `lang_mode="auto"` the model writes a `<xx-XX>` tag
after the text; the adapter reads it into `lang_ids` and removes it from the text.

Live simulation: `transcribe_stream(path, chunk_ms, lang)` feeds chunks of 80, 320, 560 or 1120 ms
(right context 0, 3, 6 or 13 encoder frames of 80 ms). No sleeping: a virtual clock replays
a live session. Chunk k is ready at its audio end time (never after the clip end). The model
starts chunk k at max(ready time, end of chunk k-1) and takes the measured compute time. So a
model that is slower than real time falls behind, as it would live. The events use the
format of `evals.metrics_stream`: speech_start, partial (full text so far, only when it changes),
speech_end, final (with `speech_end_to_final_ms`), all with `t_ms`.
"""

from __future__ import annotations

import re
import time

from .base import SttCandidate, load_audio_16k, resolve_snapshot, torch_dtype

LOCALES = {"en": "en-US", "es": "es-ES"}
# chunk size in ms -> right context in 80 ms encoder frames: chunk = (right + 1) * 80 ms.
# transformers supports right context 0, 3, 6 and 13 only. The 160 ms setting (right context 1)
# of the NeMo script is not available here, so 80 and 320 ms bracket it.
LOOKAHEAD = {80: 0, 320: 3, 560: 6, 1120: 13}
TAG = re.compile(r"<([a-z]{2,3}-[A-Z]{2,4})>")


def split_lang_tag(text: str) -> tuple[str, str | None]:
    """Split the `<xx-XX>` language tag off a decoded text. Returns (clean text, tag or None)."""
    m = TAG.search(text)
    return (TAG.sub("", text).strip(), m.group(1)) if m else (text.strip(), None)


def stream_window(audio, start: int, size: int):
    """Exactly `size` samples from `start`, zero-padded outside the clip (never empty, never short).

    The first chunk uses `center=True`, which pads n_fft // 2 zeros on the left. A later window
    starts at `frame * hop - n_fft // 2`, which is negative when the first chunk is one frame (80 ms
    setting). A plain slice with a negative start then returns an empty array and the STFT fails.
    """
    import numpy as np

    out = np.zeros(size, dtype=np.float32)
    lo, hi = max(start, 0), min(start + size, len(audio))
    if hi > lo:
        out[lo - start : hi - start] = audio[lo:hi]
    return out


def stream_starts(n_samples: int, frames_first: int, frames_chunk: int, hop: int, n_fft: int, chunk_samples: int):
    """Start sample of every window after the first chunk, in order.

    Stops after the window that reaches the clip end (the last window is zero-padded to full size).
    A clip that the first chunk already covers gives no window.
    """
    frame = frames_first
    while True:
        start = frame * hop - n_fft // 2
        if start + chunk_samples - (frames_chunk * hop) >= n_samples:  # the previous window reached the end
            return
        yield start
        frame += frames_chunk


def build_events(duration_ms: float, chunks: list[dict]) -> tuple[list[dict], float]:
    """Replay chunk records on a virtual clock. Returns (events, final time in ms).

    Each chunk record: {"ready_ms": audio time when its last sample exists, "compute_ms": float,
    "text": cumulative text after the chunk}.
    """
    events = [{"event": "speech_start", "t_ms": 0.0}]
    clock = 0.0
    last = ""
    for c in chunks:
        clock = max(clock, min(c["ready_ms"], duration_ms)) + c["compute_ms"]
        if c["text"] != last:
            events.append({"event": "partial", "t_ms": clock, "text": c["text"]})
            last = c["text"]
    final_ms = max(clock, duration_ms)
    events.append({"event": "speech_end", "t_ms": float(duration_ms)})
    events.append({"event": "final", "t_ms": final_ms, "text": last, "speech_end_to_final_ms": final_ms - duration_ms})
    return events, final_ms


class NemotronStreaming(SttCandidate):
    name = "nemotron-3.5"
    lock_entry = "nemotron-3.5-asr-streaming-0.6b"
    supports_stream = True

    def __init__(self) -> None:
        super().__init__()
        self.model = None
        self.processor = None

    def _load(self) -> None:
        from transformers import AutoModelForRNNT, AutoProcessor

        path = resolve_snapshot(self.lock_entry, self.opts.get("local_only", True))
        self.processor = AutoProcessor.from_pretrained(path)
        dtype = torch_dtype(self.device, self.opts.get("dtype"))
        self.model = AutoModelForRNNT.from_pretrained(path, dtype=dtype).to(self.device).eval()

    def _locale(self, lang: str) -> str:
        if self.opts.get("lang_mode") == "auto":
            return "auto"
        return self.opts.get("locales", LOCALES)[lang]

    # -- offline ------------------------------------------------------------

    def _transcribe(self, paths, lang):
        import torch

        sr = self.processor.feature_extractor.sampling_rate
        audio = [load_audio_16k(p) for p in paths]
        locale = self._locale(lang)
        inputs = self.processor(audio, sampling_rate=sr, language=[locale] * len(audio))
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, return_dict_in_generate=True)
        raw = self.processor.batch_decode(out.sequences, skip_special_tokens=False)
        clean = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
        tags = [split_lang_tag(r)[1] for r in raw]
        # skip_special_tokens strips the tag; split_lang_tag covers decoders that keep it
        return [split_lang_tag(c)[0] for c in clean], (tags if locale == "auto" else [None] * len(paths))

    # -- live simulation ------------------------------------------------------

    def transcribe_stream(self, path: str, chunk_ms: int, lang: str) -> dict:
        """Feed one clip in chunks and record the partials. See the module doc for the clock."""
        import torch
        from transformers.generation.streamers import BaseStreamer

        if chunk_ms not in LOOKAHEAD:
            raise ValueError(f"chunk_ms must be one of {sorted(LOOKAHEAD)}")
        if not self.loaded:
            raise RuntimeError(f"{self.name}: call load() first")
        proc, model = self.processor, self.model
        right = LOOKAHEAD[chunk_ms]
        proc.set_num_lookahead_tokens(right)
        sr = proc.feature_extractor.sampling_rate
        hop, n_fft = proc.feature_extractor.hop_length, proc.feature_extractor.n_fft
        audio = load_audio_16k(path)
        duration_ms = len(audio) / sr * 1000
        locale = self._locale(lang)
        first_ms = proc.num_samples_first_audio_chunk / sr * 1000
        step_ms = proc.num_samples_per_audio_chunk / sr * 1000

        class State:
            starts: list[float] = []  # perf_counter when chunk k reached the model
            ready: list[float] = []
            ids: list[list[int]] = []  # token ids that came out while chunk k was in the model

        st = State()
        st.starts, st.ready, st.ids = [], [], []

        def feats(a, first):
            x = proc(
                a, sampling_rate=sr, is_streaming=True, is_first_audio_chunk=first, language=locale, return_tensors="pt"
            )
            return x.to(model.device, dtype=model.dtype)

        def mark(ready_ms):
            st.starts.append(time.perf_counter())
            st.ready.append(ready_ms)
            st.ids.append([])

        t_begin = time.perf_counter()
        first = feats(stream_window(audio, 0, proc.num_samples_first_audio_chunk), True)
        mark(first_ms)
        st.starts[0] = t_begin

        def gen():
            yield first.input_features[:, : proc.num_mel_frames_first_audio_chunk, :]
            starts = stream_starts(
                len(audio),
                proc.num_mel_frames_first_audio_chunk,
                proc.num_mel_frames_per_audio_chunk,
                hop,
                n_fft,
                proc.num_samples_per_audio_chunk,
            )
            for k, start in enumerate(starts, 1):
                x = feats(stream_window(audio, start, proc.num_samples_per_audio_chunk), False)
                mark(first_ms + k * step_ms)
                yield x.input_features

        class Rec(BaseStreamer):
            def put(self, value):
                ids = value.flatten().tolist() if hasattr(value, "flatten") else list(value)
                st.ids[-1].extend(int(i) for i in ids)

            def end(self):
                pass

        with torch.inference_mode():
            kwargs = {**first, "input_features": gen()}  # the generator replaces the first chunk's features
            out = model.generate(
                **kwargs, streamer=Rec(), return_dict_in_generate=True
            )  # kwargs carry num_lookahead_tokens
        t_end = time.perf_counter()
        bounds = [*st.starts, t_end]
        chunks, seen = [], []
        for k in range(len(st.starts)):
            seen += st.ids[k]
            text, _ = split_lang_tag(proc.tokenizer.decode(seen, skip_special_tokens=True)) if seen else ("", None)
            chunks.append({"ready_ms": st.ready[k], "compute_ms": (bounds[k + 1] - bounds[k]) * 1000, "text": text})
        raw = proc.batch_decode(out.sequences, skip_special_tokens=False)[0]
        final_text, tag = split_lang_tag(proc.batch_decode(out.sequences, skip_special_tokens=True)[0])
        if final_text and chunks:
            chunks[-1]["text"] = final_text  # the generate output is the reference for the final text
        events, final_ms = build_events(duration_ms, chunks)
        return {
            "text": final_text,
            "events": events,
            "lang_id": tag or split_lang_tag(raw)[1],
            "chunk_ms": proc.streaming_latency_ms,
            "n_chunks": len(chunks),
            "compute_ms": (t_end - t_begin) * 1000,
            "duration_ms": duration_ms,
        }
