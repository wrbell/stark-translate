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
        if self.opts.get("compile") and not self.opts.get("static_cache"):
            raise ValueError("cohere: opt compile needs static_cache=true")
        kw = {"attn_implementation": self.opts["attn"]} if self.opts.get("attn") else {}
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=dtype, **kw).to(self.device).eval()

    def decoding(self) -> dict:
        gen = getattr(self.model, "generation_config", None)
        out = {
            "beam": getattr(gen, "num_beams", None) or 1,
            "max_new_tokens": int(self.opts.get("max_new_tokens", 448)),
        }
        for key in ("attn", "static_cache", "compile", "compile_mode"):
            if self.opts.get(key):
                out[key] = self.opts[key]
        if self.opts.get("compile"):
            out["compile_mode"] = self.opts.get("compile_mode", "reduce-overhead")
        return out

    def _speed_kwargs(self) -> dict:
        """Extra `generate` kwargs for the speed opts. Empty by default.

        In transformers 5.27 a static cache turns on auto-compile on CUDA, so a static
        cache without `compile` sets `disable_compile` to keep the two arms separate.
        With `compile`, the latency pass compiles in its two untimed warm-up runs of the
        first clip; later clips of a new length may still recompile.
        """
        if not self.opts.get("static_cache"):
            return {}
        if not self.opts.get("compile"):
            return {"cache_implementation": "static", "disable_compile": True}
        from transformers import CompileConfig

        mode = self.opts.get("compile_mode", "reduce-overhead")
        return {"cache_implementation": "static", "compile_config": CompileConfig(mode=mode)}

    def _transcribe(self, paths, lang):
        import torch

        # `language` is a code, or None to let the model detect it (opt "auto_lang").
        language = None if self.opts.get("auto_lang") else lang
        inputs = self.processor.apply_transcription_request(list(paths), language=language)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs, max_new_tokens=int(self.opts.get("max_new_tokens", 448)), **self._speed_kwargs()
            )
        texts = self.processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
        return list(texts), [None] * len(paths)


class CohereNano(CohereTranscribe):
    name = "cohere-nano"
    lock_entry = "cohere-transcribe-2.0-nano"
