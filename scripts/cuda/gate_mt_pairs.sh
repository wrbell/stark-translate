#!/usr/bin/env bash
# Gate MT pairs on a scored run root. CPU + agy only (no GPU). Per pair "arm:control":
#   1) judged term report, 2) regate without judges, 3) the pairwise judges only when every guardrail holds,
#   4) final regate with the judge verdict. Never overwrites a file; a failed step skips that pair.
#   $base.inputs.sha256 hashes the inputs, this script and the evals/ tree (not HEAD: an unrelated commit keeps
#   paid judge results): a pair whose outputs predate a change is refused (STALE).
# Outputs: $GATES/<arm>__vs__<control>.{terms,nojudge,judge,gate}.json
# Usage:  R=<run root> DEV=<dev set file> ITEMS=<term items file> GATES=<output dir> \
#         PAIRS="arm:control arm2:control" scripts/cuda/gate_mt_pairs.sh
# Example: R=/mnt/e/data/eval_v2/runs/dev_v2_20261217 DEV=/mnt/e/data/eval_v2/mt_sermon_en_es/dev_v2.jsonl \
#          ITEMS=/mnt/e/data/eval_v2/terms/terms_v1.1.jsonl GATES=$R/gates_r4 PAIRS="e4b_qat_v120:control_e4b_q4km_b9022" ...
# Settings: REPO (default: this repo), PY (default stark-eval python; needs spaCy es_core_news_md).
set -u
: "${R:?set R (run root)}" "${DEV:?set DEV (dev set file)}" "${ITEMS:?set ITEMS (term items file)}"
: "${GATES:?set GATES (output dir)}" "${PAIRS:?set PAIRS (\"arm:control ...\")}"
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/mnt/e/venvs/stark-eval/bin/python}"
cd "$REPO" || exit 2
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh
# Without es_core_news_md, evals.terms falls back to a stemmer.
"$PY" -c 'import spacy; spacy.load("es_core_news_md")' || { echo "no spaCy es_core_news_md in $PY"; exit 3; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
G="$GATES"
mkdir -p "$G"
for p in $PAIRS; do
    arm=${p%%:*}; ctl=${p#*:}; base="$G/${arm}__vs__${ctl}"
    for need in "$R/$arm/terms_full.jsonl" "$R/$ctl/terms_full.jsonl" "$R/scores/${arm}__sermon_en_es.json" "$R/scores/${ctl}__sermon_en_es.json" \
        "$R/$arm/sermon_en_es.jsonl" "$R/$ctl/sermon_en_es.jsonl" "$DEV" "$ITEMS"; do
        [ -f "$need" ] || { echo "SKIP $p: missing $need"; continue 2; }
    done
    # Reuse only what the same inputs and code made: a manifest of their hashes guards every output of the pair.
    sum=$({ sha256sum "$R/$arm/terms_full.jsonl" "$R/$ctl/terms_full.jsonl" "$R/$arm/sermon_en_es.jsonl" \
        "$R/$ctl/sermon_en_es.jsonl" "$R/scores/${arm}__sermon_en_es.json" "$R/scores/${ctl}__sermon_en_es.json" \
        "$DEV" "$ITEMS" "${BASH_SOURCE[0]}" | cut -d' ' -f1; git -C "$REPO" rev-parse HEAD:evals; } | sha256sum | cut -d' ' -f1)
    manifest="$base.inputs.sha256"
    if [ -e "$manifest" ]; then
        [ "$(cat "$manifest")" = "$sum" ] || { echo "STALE $p: inputs or code changed since $manifest; use a new GATES dir"; continue; }
    elif compgen -G "$base.*.json" >/dev/null; then
        echo "STALE $p: outputs exist without $manifest; use a new GATES dir"; continue
    else
        echo "$sum" > "$manifest"
    fi
    echo "=== $p ($(date +%T))"
    [ -e "$base.terms.json" ] || "$PY" -m evals.terms --items "$ITEMS" --system "$R/$arm/terms_full.jsonl" \
        --control "$R/$ctl/terms_full.jsonl" --terms-judge --out "$base.terms.json" || { echo "FAIL terms $p"; continue; }
    common=(--root "$R" --arm "$arm" --control "$ctl" --set sermon_en_es --set-file "$DEV")
    # The term report counts only when bound to the item and hypothesis files it scored (#382).
    terms=(--terms-report "$base.terms.json" --terms-items "$ITEMS" --terms-system "$R/$arm/terms_full.jsonl"
        --terms-control "$R/$ctl/terms_full.jsonl")
    [ -e "$base.nojudge.json" ] || "$PY" -m evals.rebaseline regate "${common[@]}" --scores-root "$R" "${terms[@]}" \
        --out "$base.nojudge.json" || { echo "FAIL regate $p"; continue; }
    # Judges whenever every guardrail holds and only the judge is missing: a pair with no claim (a runtime pin)
    # needs them too, but a gate that lacks another input (an unbound term suite, a metric) cannot pass.
    held=$("$PY" -c 'import json, sys
g = json.load(open(sys.argv[1]))["gate"]
ok = all(r["pass"] for r in g.get("guardrails", []))
other = [m for m in g.get("missing_inputs", []) if not m.startswith("judge")]
print("yes" if ok and not other else "no")
for m in other:
    print("missing:", m, file=sys.stderr)' "$base.nojudge.json")
    echo "every guardrail held and only the judge is missing, run the judges: $held"
    [ "$held" = yes ] || continue
    [ -e "$base.judge.json" ] || "$PY" -m evals.rebaseline judge "${common[@]}" --judge-n 200 --out "$base.judge.json" \
        || { echo "FAIL judge $p"; continue; }
    [ -e "$base.gate.json" ] || "$PY" -m evals.rebaseline regate "${common[@]}" --scores-root "$R" "${terms[@]}" \
        --judge-verdict "$base.judge.json" --out "$base.gate.json" || echo "FAIL final regate $p"
    "$PY" -c "import json,sys; g=json.load(open(sys.argv[1]))['gate']; print('VERDICT', g['verdict'], g.get('missing_inputs'))" "$base.gate.json"
done
echo "done $(date +%T)"
