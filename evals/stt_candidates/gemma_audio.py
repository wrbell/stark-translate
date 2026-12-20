"""Google Gemma 4 E2B / E4B (instruction-tuned) as a transcriber, through audio input. Exploratory screen only.

transformers 5.27.1 facts (venv stark-hfasr):
- Model class `Gemma4ForConditionalGeneration` (models/gemma4/modeling_gemma4.py:2601), loaded with
  `AutoModelForMultimodalLM` (models/auto/modeling_auto.py:1244).
- The processor takes `text=` and `audio=` (processing_utils.py:739) and swaps each `<|audio|>` of the chat template
  for the audio soft tokens (processing_gemma4.py:222-233). The feature extractor wants 16 kHz mono
  (feature_extraction_gemma4.py:98) and truncates audio above 480000 samples = 30 s (feature_extraction_gemma4.py:230);
  `audio_seq_length` = 750 tokens x 40 ms caps one segment at 30 s as well (processing_gemma4.py:102-135).
  A longer clip is therefore split here into 30 s parts; the texts are joined with a space.
- The chat template accepts `enable_thinking` and has no thinking block when it is false (chat_template.jinja:186).
- The per-layer embedding table `embed_tokens_per_layer` (modeling_gemma4.py:1561) is 262144 x layers x 256 values
  (about 5.6 GB for E4B in bf16) and is only a lookup (`get_per_layer_inputs`, modeling_gemma4.py:1699). With
  opt `ple_device=cpu` it stays on the CPU and its output moves to the GPU by two hooks. E4B defaults to cpu.
"""

from __future__ import annotations

import os
import re

import numpy as np

from .base import SAMPLE_RATE, SttCandidate, load_audio_16k, resolve_snapshot, torch_dtype

MAX_CLIP_S = 30.0  # audio tower limit, see the module docstring
LANG_NAMES = {"en": "English", "es": "Spanish"}
PLE_DEVICES = ("cpu", "gpu")


def build_prompt(lang: str) -> str:
    if lang not in LANG_NAMES:
        raise ValueError(f"gemma-audio: language {lang!r} is not in {tuple(LANG_NAMES)}")
    name = LANG_NAMES[lang]
    return (
        f"Transcribe this {name} speech word for word in {name}. Do not translate. "
        "Write the transcript only, with normal punctuation and capitalization, and nothing else."
    )


def validate_opts(opts: dict) -> None:
    if opts.get("ple_device", "cpu") not in PLE_DEVICES:
        raise ValueError(f"gemma-audio: opt ple_device must be one of {PLE_DEVICES}")
    try:
        ok = int(opts.get("max_new_tokens", 448)) > 0
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError("gemma-audio: opt max_new_tokens must be a positive integer")


_CHANNEL = re.compile(r"<\|channel>.*?<channel\|>", re.S)
_SPECIAL = re.compile(r"<(?:turn\|>|\|turn>|eos>|bos>|pad>)")
_LEAD = re.compile(r"^(?:sure|okay|here is|here's|here are)[^\n:]*:\s*\n+", re.I)
_FENCE = re.compile(r"^```[a-z]*\n(.*?)\n?```$", re.S)


def strip_wrapper(text: str) -> str:
    """Remove special tokens, an empty thought block, one lead-in line and a code fence. Content stays as it is."""
    text = text.split("<turn|>")[0]
    text = _CHANNEL.sub("", text)
    text = _SPECIAL.sub("", text).strip()
    text = _LEAD.sub("", text)
    m = _FENCE.match(text.strip())
    return (m.group(1) if m else text).strip()


def split_waveform(wave: np.ndarray, max_s: float = MAX_CLIP_S) -> list[np.ndarray]:
    step = round(max_s * SAMPLE_RATE)
    return [wave[i : i + step] for i in range(0, max(len(wave), 1), step)]


class Gemma4Audio(SttCandidate):
    name = "gemma4-audio"
    lock_entry = "gemma-4-e4b-it"
    default_ple = "cpu"

    def __init__(self) -> None:
        super().__init__()
        self.model = None
        self.processor = None

    def _load(self) -> None:
        validate_opts(self.opts)
        os.environ["USE_HUB_KERNELS"] = "NO"  # no unpinned hub kernels (transformers 5.27 default is on)
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        path = resolve_snapshot(self.lock_entry, self.opts.get("local_only", True))
        self.processor = AutoProcessor.from_pretrained(path)
        dtype = torch_dtype(self.device, self.opts.get("dtype"))
        kw = {"use_kernels": False}
        if self.opts.get("attn"):
            kw["attn_implementation"] = self.opts["attn"]
        model = AutoModelForMultimodalLM.from_pretrained(path, dtype=dtype, **kw)
        self.ple_device = self.opts.get("ple_device", self.default_ple)
        if self.ple_device == "cpu" and self.device != "cpu":
            self._move_keeping_ple_on_cpu(model)
        else:
            model = model.to(self.device)
        self.model = model.eval()

    def _move_keeping_ple_on_cpu(self, model) -> None:
        """Move every weight to the GPU except the per-layer embedding table; two hooks bridge the devices."""
        ple = model.model.language_model.embed_tokens_per_layer
        model.to(self.device)
        ple.to("cpu")
        dev = self.device
        ple.register_forward_pre_hook(lambda mod, args: tuple(a.to("cpu") for a in args))
        ple.register_forward_hook(lambda mod, args, out: out.to(dev))

    def decoding(self) -> dict:
        out = {"beam": 1, "max_new_tokens": int(self.opts.get("max_new_tokens", 448)), "thinking": False}
        out["ple_device"] = getattr(self, "ple_device", self.opts.get("ple_device", self.default_ple))
        if self.opts.get("attn"):
            out["attn"] = self.opts["attn"]
        return out

    def _transcribe(self, paths, lang):
        texts = []
        for p in paths:  # one clip at a time: no padding rules for a batch
            parts = [self._generate(w, lang) for w in split_waveform(load_audio_16k(p))]
            texts.append(" ".join(x for x in parts if x))
        return texts, [None] * len(paths)

    def _generate(self, wave, lang) -> str:
        import torch

        messages = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": build_prompt(lang)}]}]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.processor(text=prompt, audio=[wave], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=int(self.opts.get("max_new_tokens", 448)),
                do_sample=False,
                num_beams=1,
            )
        new = out[0, inputs["input_ids"].shape[-1] :]
        return strip_wrapper(self.processor.tokenizer.decode(new, skip_special_tokens=False))


class Gemma4E2BAudio(Gemma4Audio):
    name = "gemma4-e2b-audio"
    lock_entry = "gemma-4-e2b-it"
    default_ple = "gpu"


class Gemma4E4BAudio(Gemma4Audio):
    name = "gemma4-e4b-audio"
    lock_entry = "gemma-4-e4b-it"
    default_ple = "cpu"
