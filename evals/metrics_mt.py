"""MT metrics behind one interface: scorer.score(src, hyp, refs) -> per-segment list.

Model scorers load lazily on the first call. Importing this module loads nothing.

Multi-reference rule (DESIGN "Reference protocol"): neural metrics score the
hypothesis against each reference and return the MEAN per segment, so matching
only one reference does not win. `ref_agg="best"` (max, or min for MetricX)
reproduces the old numbers. The per-reference scores stay in `last_ref_scores`.
chrF++ and BLEU use sacrebleu's native multi-reference scoring. QE metrics
ignore refs. Model revisions come from `metric_models.lock.json`.

Direction: `higher_is_better` is False for MetricX. Reports use `normalize()`
so that a larger value is always better.

Licenses (internal evaluation only): CometKiwi is CC-BY-NC-SA 4.0. XCOMET-XL
and COMET-22 are Apache 2.0 or similar permissive; MetricX is Apache 2.0.
Check the model cards before any redistribution.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

METRIC_LOCK = Path(__file__).with_name("metric_models.lock.json")

MT5_TOKENIZERS = {"large": "google/mt5-large", "xl": "google/mt5-xl"}
METRICX_SCORE_TOKEN = 250089  # <extra_id_10>, the regression read-out token
METRICX_MAX_LEN = 1536


def load_metric_lock() -> dict[str, str]:
    return {k: v for k, v in json.loads(METRIC_LOCK.read_text()).items() if not k.startswith("_")}


def pinned_revision(model_id: str) -> str:
    try:
        return load_metric_lock()[model_id]
    except KeyError:
        raise KeyError(f"metric model {model_id} is not pinned in {METRIC_LOCK.name}") from None


def aggregate_refs(per_ref: Sequence[Sequence[float]], mode: str, higher_is_better: bool) -> list[float]:
    """One value per segment from its per-reference scores. `best` follows the metric direction."""
    if mode == "mean":
        return [sum(v) / len(v) for v in per_ref]
    if mode == "best":
        pick = max if higher_is_better else min
        return [pick(v) for v in per_ref]
    raise ValueError(f"ref_agg must be 'mean' or 'best', got {mode!r}")


def _per_reference(predict, make_input, src, hyp, refs) -> list[list[float]]:
    flat = [(i, r) for i in range(len(hyp)) for r in refs[i]]
    scores = predict([make_input(src[i], hyp[i], r) for i, r in flat])
    out: list[list[float]] = [[] for _ in hyp]
    for (i, _), s in zip(flat, scores, strict=True):
        out[i].append(s)
    return out


class Scorer:
    name = "base"
    ref_agg = "mean"
    last_ref_scores: list[list[float]] | None = None
    higher_is_better = True
    needs_refs = True

    def score(self, src: Sequence[str], hyp: Sequence[str], refs: Sequence[Sequence[str]]) -> list[float]:
        raise NotImplementedError

    def _agg(self, per_ref):
        self.last_ref_scores = [list(v) for v in per_ref]
        return aggregate_refs(per_ref, self.ref_agg, self.higher_is_better)

    def normalize(self, values: Sequence[float]) -> list[float]:
        return list(values) if self.higher_is_better else [-v for v in values]

    def close(self) -> None:
        """Release the loaded model, so the next metric fits in RAM and VRAM. Safe to call twice."""
        loaded = False
        for attr in ("_model", "_tok"):
            if getattr(self, attr, None) is not None:
                setattr(self, attr, None)
                loaded = True
        if not loaded:
            return
        import gc
        import sys

        gc.collect()  # Lightning and HF models hold reference cycles
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


class SacreScorer(Scorer):
    def __init__(self, kind: str):
        self.kind = kind
        self.name = {"chrf": "chrf++", "bleu": "bleu"}[kind]

    def score(self, src, hyp, refs):
        if self.kind == "chrf":
            from sacrebleu.metrics import CHRF

            metric = CHRF(word_order=2)
        else:
            from sacrebleu.metrics import BLEU

            metric = BLEU(effective_order=True)
        return [metric.sentence_score(h, list(r)).score for h, r in zip(hyp, refs, strict=True)]


class CometScorer(Scorer):
    """COMET-22, XCOMET-XL and CometKiwi. `qe=True` drops the reference."""

    def __init__(
        self, name: str, model_id: str, qe: bool, device: str = "cpu", batch_size: int = 16, ref_agg: str = "mean"
    ):
        self.name, self.model_id, self.qe, self.ref_agg = name, model_id, qe, ref_agg
        self.needs_refs = not qe
        self.device, self.batch_size = device, batch_size
        self._model = None
        self.error_spans: list = []

    def _load(self):
        if self._model is None:
            from comet import load_from_checkpoint
            from huggingface_hub import snapshot_download

            root = snapshot_download(self.model_id, revision=pinned_revision(self.model_id))
            self._model = load_from_checkpoint(str(Path(root) / "checkpoints" / "model.ckpt"))
        return self._model

    def _predict(self, data: list[dict]) -> list[float]:
        model = self._load()
        gpus = 1 if self.device.startswith("cuda") else 0
        out = model.predict(data, batch_size=self.batch_size, gpus=gpus, progress_bar=False)
        meta = getattr(out, "metadata", None)
        spans = getattr(meta, "error_spans", None)
        if spans is not None:
            self.error_spans = list(spans)
        return [float(s) for s in out.scores]

    def score(self, src, hyp, refs):
        if self.qe:
            return self._predict([{"src": s, "mt": h} for s, h in zip(src, hyp, strict=True)])
        make = lambda s, h, r: {"src": s, "mt": h, "ref": r}
        return self._agg(_per_reference(self._predict, make, src, hyp, refs))


def metricx_input(src: str, hyp: str, ref: str | None) -> str:
    """MetricX-24 input format. Reference mode includes the reference."""
    if ref is None:
        return f"source: {src} candidate: {hyp}"
    return f"source: {src} candidate: {hyp} reference: {ref}"


class MetricXScorer(Scorer):
    """MetricX-24 Hybrid (mT5 regression). Lower is better, range 0..25.

    transformers has no MetricX class. The checkpoint is an mT5 encoder-decoder
    whose score is the decoder logit of token 250089 at the first step, fed a
    zero decoder input, clamped to [0, 25] (see google-research/metricx). We load
    it with MT5ForConditionalGeneration and read that logit. The final EOS token
    is dropped from the input, as in the reference implementation. Verify
    against the reference repo on the GPU self-test before trusting absolute values.
    """

    higher_is_better = False

    def __init__(
        self, model_id: str, size: str, qe: bool, device: str = "cpu", batch_size: int = 8, ref_agg: str = "mean"
    ):
        self.model_id, self.size, self.qe, self.ref_agg = model_id, size, qe, ref_agg
        self.needs_refs = not qe
        self.name = f"metricx24-{size}-{'qe' if qe else 'ref'}"
        self.device, self.batch_size = device, batch_size
        self._tok = self._model = None

    def _load(self):
        if self._model is None:
            import torch
            import transformers

            tok_id = MT5_TOKENIZERS[self.size]
            self._tok = transformers.AutoTokenizer.from_pretrained(tok_id, revision=pinned_revision(tok_id))
            dtype = torch.bfloat16 if self.size == "xl" and self.device.startswith("cuda") else torch.float32
            self._model = transformers.MT5ForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype=dtype, revision=pinned_revision(self.model_id)
            )
            self._model.to(self.device).eval()
        return self._tok, self._model

    def _predict(self, texts: list[str]) -> list[float]:
        import torch

        tok, model = self._load()
        out: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            ids = tok(texts[i : i + self.batch_size], max_length=METRICX_MAX_LEN, truncation=True)["input_ids"]
            ids = [x[:-1] for x in ids]  # drop EOS
            width = max(len(x) for x in ids)
            pad = tok.pad_token_id
            input_ids = torch.tensor([x + [pad] * (width - len(x)) for x in ids], device=self.device)
            mask = (input_ids != pad).long()
            dec = torch.zeros((input_ids.shape[0], 1), dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = model(input_ids=input_ids, attention_mask=mask, decoder_input_ids=dec).logits
            pred = logits[:, 0, METRICX_SCORE_TOKEN].float().clamp(0, 25)
            out.extend(pred.cpu().tolist())
        return out

    def score(self, src, hyp, refs):
        if self.qe:
            return self._predict([metricx_input(s, h, None) for s, h in zip(src, hyp, strict=True)])
        return self._agg(_per_reference(self._predict, metricx_input, src, hyp, refs))


def build_scorer(name: str, device: str = "cpu", ref_agg: str = "mean") -> Scorer:
    """Registry. Names: chrf, bleu, comet22, xcomet-xl, cometkiwi,
    metricx-large-ref, metricx-large-qe, metricx-xl-ref, metricx-xl-qe."""
    if name in ("chrf", "bleu"):
        return SacreScorer(name)
    if name == "comet22":
        return CometScorer("comet22", "Unbabel/wmt22-comet-da", qe=False, device=device, ref_agg=ref_agg)
    if name == "xcomet-xl":
        return CometScorer("xcomet-xl", "Unbabel/XCOMET-XL", qe=False, device=device, ref_agg=ref_agg)
    if name == "cometkiwi":
        return CometScorer("cometkiwi", "Unbabel/wmt23-cometkiwi-da-xl", qe=True, device=device, ref_agg=ref_agg)
    if name.startswith("metricx-"):
        _, size, mode = name.split("-")
        ids = {
            "large": "google/metricx-24-hybrid-large-v2p6",
            "xl": "google/metricx-24-hybrid-xl-v2p6-bfloat16",
        }
        return MetricXScorer(ids[size], size, qe=(mode == "qe"), device=device, ref_agg=ref_agg)
    raise KeyError(f"unknown metric '{name}'")
