"""IBM Granite Speech 4.1: the autoregressive 2B model and the non-autoregressive 2B-NAR model.

AR: `AutoModelForSpeechSeq2Seq` with a chat prompt that holds `<|audio|>`.
NAR: `AutoModel` with `trust_remote_code`; one forward pass edits a CTC hypothesis.
The card asks for flash_attention_2 on the NAR model. The adapter falls back to sdpa
when flash-attn is missing and records the choice in `describe()`.
Neither model returns a language result, so `lang_ids` stays None.
"""

from __future__ import annotations

from .base import SttCandidate, load_audio_16k, resolve_snapshot, torch_dtype

PROMPT = "<|audio|>transcribe the speech with proper punctuation and capitalization."


class GraniteSpeech(SttCandidate):
    name = "granite-2b"
    lock_entry = "granite-speech-4.1-2b"
    langs = ("en", "es")

    def __init__(self) -> None:
        super().__init__()
        self.model = None
        self.processor = None

    def _load(self) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        path = resolve_snapshot(self.lock_entry, self.opts.get("local_only", True))
        self.processor = AutoProcessor.from_pretrained(path)
        dtype = torch_dtype(self.device, self.opts.get("dtype"))
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=dtype).to(self.device).eval()

    def _transcribe(self, paths, lang):
        import torch

        tok = self.processor.tokenizer
        chat = [{"role": "user", "content": PROMPT}]
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        texts = []
        for p in paths:  # one clip at a time: the prompt has no padding rules for batches
            wav = torch.from_numpy(load_audio_16k(p)).unsqueeze(0)
            inputs = self.processor(prompt, wav, device=self.device, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                out = self.model.generate(
                    **inputs, max_new_tokens=int(self.opts.get("max_new_tokens", 400)), do_sample=False, num_beams=1
                )
            new = out[0, inputs["input_ids"].shape[-1] :].unsqueeze(0)
            texts.append(tok.batch_decode(new, add_special_tokens=False, skip_special_tokens=True)[0])
        return texts, [None] * len(paths)


class GraniteSpeechNAR(SttCandidate):
    name = "granite-nar"
    lock_entry = "granite-speech-4.1-2b-nar"
    langs = ("en", "es")

    def __init__(self) -> None:
        super().__init__()
        self.model = None
        self.processor = None
        self.attn = None

    def _load(self) -> None:
        from transformers import AutoModel, AutoProcessor

        path = resolve_snapshot(self.lock_entry, self.opts.get("local_only", True))
        self.attn = self.opts.get("attn") or ("flash_attention_2" if _has_flash_attn() else "sdpa")
        dtype = torch_dtype(self.device, self.opts.get("dtype"))
        self.model = (
            AutoModel.from_pretrained(path, trust_remote_code=True, attn_implementation=self.attn, dtype=dtype)
            .to(self.device)
            .eval()
        )
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)

    def describe(self) -> dict:
        d = super().describe()
        d["attn"] = self.attn
        return d

    def _transcribe(self, paths, lang):
        import torch

        waves = [torch.from_numpy(load_audio_16k(p)) for p in paths]
        inputs = self.processor(waves, device=self.device)
        with torch.inference_mode():
            out = self.model.transcribe(**inputs)
        return list(self.processor.batch_decode(out.preds)), [None] * len(paths)


def _has_flash_attn() -> bool:
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    return True
