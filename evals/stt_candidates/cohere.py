"""Cohere Transcribe 2 and Nano (transformers >= 5.27, AutoModelForSpeechSeq2Seq).

Model card API: `processor.apply_transcription_request(audio, language=...)`, then
`model.generate`. The model can detect the language but does not print a label,
so `lang_ids` stays None. Audio over 35 s is split by the processor.
"""

from __future__ import annotations

from .base import SttCandidate, resolve_snapshot, torch_dtype


class CohereTranscribe(SttCandidate):
    name = "cohere"
    lock_entry = "cohere-transcribe-2.0"

    def __init__(self, key: str | None = None) -> None:
        super().__init__()
        if key:
            self.lock_entry = key
        self.model = None
        self.processor = None

    def _load(self) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        path = resolve_snapshot(self.lock_entry, self.opts.get("local_only", True))
        self.processor = AutoProcessor.from_pretrained(path)
        dtype = torch_dtype(self.device, self.opts.get("dtype"))
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=dtype).to(self.device).eval()

    def decoding(self) -> dict:
        gen = getattr(self.model, "generation_config", None)
        return {
            "beam": getattr(gen, "num_beams", None) or 1,
            "max_new_tokens": int(self.opts.get("max_new_tokens", 448)),
        }

    def _transcribe(self, paths, lang):
        import torch

        # `language` is a code, or None to let the model detect it (opt "auto_lang").
        language = None if self.opts.get("auto_lang") else lang
        inputs = self.processor.apply_transcription_request(list(paths), language=language)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, max_new_tokens=int(self.opts.get("max_new_tokens", 448)))
        texts = self.processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
        return list(texts), [None] * len(paths)


class CohereNano(CohereTranscribe):
    name = "cohere-nano"
    lock_entry = "cohere-transcribe-2.0-nano"
