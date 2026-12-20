"""Cohere Transcribe 2 and Nano (transformers >= 5.27, AutoModelForSpeechSeq2Seq).

Model card API: `processor.apply_transcription_request(audio, language=...)`, then
`model.generate`. The model can detect the language but does not print a label,
so `lang_ids` stays None. Audio over 35 s is split by the processor.
"""

from __future__ import annotations

import time

import numpy as np

from .base import SAMPLE_RATE, SttCandidate, load_audio_16k, resolve_snapshot, torch_dtype

# The processor splits audio longer than max_audio_clip_s - overlap_chunk_second (35 - 5 s).
# Padding never goes past this, so a padded clip is never split.
MAX_BUCKET_S = 30.0


def bucket_lengths(bucket_s: float) -> list[int]:
    """Sample counts of all buckets: multiples of `bucket_s` up to `MAX_BUCKET_S`."""
    step = round(bucket_s * SAMPLE_RATE)
    if step <= 0:
        raise ValueError("cohere: pad_bucket_s must be greater than 0")
    return list(range(step, round(MAX_BUCKET_S * SAMPLE_RATE) + 1, step))


def pad_to_bucket(wave: np.ndarray, bucket_s: float) -> np.ndarray:
    """Right-pad with zeros to the next bucket. A clip over the largest bucket stays unchanged."""
    n = len(wave)
    for length in bucket_lengths(bucket_s):
        if n <= length:
            return wave if n == length else np.pad(wave, (0, length - n))
    return wave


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
        if self.opts.get("pad_bucket_s") is not None:
            bucket_lengths(float(self.opts["pad_bucket_s"]))
        if self.opts.get("reuse_cache") and not (
            self.opts.get("static_cache") and self.opts.get("pad_bucket_s") is not None
        ):
            # Without buckets every clip length would keep its own cache.
            raise ValueError("cohere: opt reuse_cache needs static_cache=true and pad_bucket_s")
        self._caches = {}
        if self.opts.get("warmup_buckets") and not (
            self.opts.get("pad_bucket_s") is not None and self.opts.get("compile")
        ):
            raise ValueError("cohere: opt warmup_buckets needs pad_bucket_s and compile=true")
        # use_kernels=False: transformers 5.27 enables hub kernels by default when `kernels` is installed;
        # keep the pinned torch code path (no unpinned hub downloads).
        kw = {"use_kernels": False}
        if self.opts.get("attn"):
            kw["attn_implementation"] = self.opts["attn"]
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=dtype, **kw).to(self.device).eval()
        if self.opts.get("lora"):
            # PEFT adapter from training/train_cohere_lora.py; merged into the weights, so decoding is unchanged.
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(self.opts["lora"])).merge_and_unload()
            self.model.eval()
        self.warmup_s = self.warmup_n = None
        if self.opts.get("warmup_buckets"):
            self._warmup()

    def _warmup(self) -> None:
        """One generate on silence per bucket length, so the graph captures happen at load."""
        t0 = time.perf_counter()
        lengths = bucket_lengths(float(self.opts["pad_bucket_s"]))
        for n in lengths:
            self._generate([np.zeros(n, dtype=np.float32)], "en")
        self.warmup_s = round(time.perf_counter() - t0, 3)
        self.warmup_n = len(lengths)

    def decoding(self) -> dict:
        gen = getattr(self.model, "generation_config", None)
        out = {
            "beam": getattr(gen, "num_beams", None) or 1,
            "max_new_tokens": int(self.opts.get("max_new_tokens", 448)),
        }
        for key in (
            "attn",
            "static_cache",
            "compile",
            "compile_mode",
            "pad_bucket_s",
            "warmup_buckets",
            "reuse_cache",
            "lora",
        ):
            if self.opts.get(key):
                out[key] = self.opts[key]
        if self.opts.get("compile"):
            out["compile_mode"] = self.opts.get("compile_mode", "reduce-overhead")
        if getattr(self, "warmup_n", None) is not None:
            out["warmup_s"] = self.warmup_s
            out["warmup_n_buckets"] = self.warmup_n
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
        audio = list(paths)
        if self.opts.get("pad_bucket_s") is not None:
            # The feature extractor takes audio_lengths and the attention mask from the
            # waveform it gets, so padding here makes every clip in a bucket the same shape.
            audio = [pad_to_bucket(load_audio_16k(p), float(self.opts["pad_bucket_s"])) for p in audio]
        return self._generate(audio, lang), [None] * len(audio)

    def _generate(self, audio, lang):
        import torch

        # `language` is a code, or None to let the model detect it (opt "auto_lang").
        language = None if self.opts.get("auto_lang") else lang
        inputs = self.processor.apply_transcription_request(audio, language=language)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        kw = dict(max_new_tokens=int(self.opts.get("max_new_tokens", 448)), **self._speed_kwargs())
        key = None
        if self.opts.get("reuse_cache"):
            # transformers 5.27 builds a new StaticCache in every generate() (generation/utils.py
            # `_prepare_static_cache`), so CUDA graphs see new tensor addresses. Keep one cache per input shape
            # and pass it back with `cache=`; that call must not also set `cache_implementation`.
            key = tuple(tuple(getattr(inputs.get(k), "shape", ())) for k in ("input_features", "decoder_input_ids"))
            if key in self._caches:
                kw.pop("cache_implementation")
                kw["cache"] = self._caches[key]
            else:
                kw["return_dict_in_generate"] = True  # the first call returns the cache that generate built
        with torch.inference_mode():
            if "cache" in kw:
                # The cache tensors were made in inference mode; an in-place reset is allowed only there.
                kw["cache"].reset()
            outputs = self.model.generate(**inputs, **kw)
        if key is not None and key not in self._caches:
            self._caches[key] = outputs.cache
            outputs = outputs.sequences
        texts = self.processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
        return list(texts)


class CohereNano(CohereTranscribe):
    name = "cohere-nano"
    lock_entry = "cohere-transcribe-2.0-nano"
