# Final pilot evaluation protocol

Run all evaluations against a fixed local SQLite snapshot and the unchanged RC8.1 inference code. Record versions and environment. Avoid interpreting prior release reports as the latest regression. The fixed 5 retrieval queries (2 English, 3 Han/mixed), 4 modes and 2 repetitions give 40 requests. A contract pass requires HTTP 200, requested mode, nonempty unique in-library PMIDs. First requests may include model loading; report per-mode median HTTP-200 latency and denominators. TestClient measures in-process ASGI wall time, not network/browser latency. Latency for small samples is descriptive.

## Retrieval relevance

Use `retrieval_labels_private.csv`; read abstracts from `retrieval_pool_sources_private.json` (no mode/rank shown). Grade 0 unrelated, 1 partially relevant, 2 directly relevant to query. Grade independently of mode and without viewing results ranking. All pooled candidates for a query must be judged before computing Precision@5, pooled Recall@5, MRR@5 and pooled nDCG@5. Recall denominator and ideal DCG come from pooled judged results, not the full corpus. A mode that failed its first request is not in the pool; macro results include only complete query-mode pairs and must report coverage. No unjudged-as-irrelevant assumption.

## RAG and Agent

Three historical RAG questions are replayed, auditing PMID, quotes against the current full abstract, rejected items and nonempty verified answer coverage. Label each item `supported`, `contradicted`, `insufficient`, `unassessable` in entailment; `correct`, `incorrect`, `unassessable` in scientific_validity. Read `benchmark_private.json` and `rag_sources_private.json`; an exact quote does not automatically support the whole claim. Evaluate conflicts as well as claims. Report decided-label coverage and positive fraction among decided items, not treating blank labels as correct. Agent replays ten tasks with direct/MCP tool checks; review actual `answer_draft` and tool outputs separately in `benchmark_private.json` and label correctness. No successful tool execution alone proves final answer correctness.

## Extraction pilot (real local abstracts, not external validation)

Fixed seed 20261215, up to six abstracts screening positive for ratios/CI and four other eligible abstracts, sampled without consulting production parser predictions. This is a stratified convenience pilot from the existing library (possible prior use, not an independently collected external cohort); a negative screen does not prove no effects. Read `extraction_sources_private.json` first, without opening predictions. Edit `extraction_gold_private.json` using the original source: set reviewed=true only after labeling all eligible effects and facts, including explicitly reviewed negatives. `effects` accepts records like this fictional example:

```json
{"measure":"HR","estimate":"1.85","ci_lower":"1.42","ci_upper":"2.41","outcome":"all-cause mortality","exposure":null,"comparison":null,"model":"Model 2","subgroup":null,"adjustment":"age and sex"}
```

Include all explicitly reported HR, OR and RR rows, including missing or non-95% intervals (set both CI fields null for a missing or non-95% CI). Keep duplicate numeric tuples if they describe separate estimates; include adjusted and crude effects separately. Record facts as `{"field":"sample_size","value":"12580"}`; allowed facts: study_design, population, sample_size, exposure, outcome, follow_up. Use source wording; null for unreported fields. Do not infer effects, combine models, or convert different effect types. Record ambiguous or unsupported formats in notes. Gold labels may be checked by a second reviewer; the notebook does not claim gold labels are blinded or independently double-reviewed.

Score with `python final_benchmark.py score --out <private-evaluation-folder>`. Decimal-normalized numeric tuples use multiset TP/FP/FN; deterministic-only baseline and live hybrid output reported separately. Each semantic field is scored as a multiset of (numeric tuple, normalized field text), whole effect row as numeric tuple plus all six fields, and facts by field/value. String matching is conservative and can penalize synonyms. Inspect disagreements manually; these metrics do not measure semantic equivalence. Failed live requests count as empty predictions for reviewed cases; skipped live evaluation is not scored. Blank reviews never count as negative or correct. All JSON/CSV including the gold set stay local. Report n reviewed and denominators, and any source selection bias.

## Release acceptance

Report engineering gates separately from scientific pilot metrics. Browser, clean environment, security/privacy and license review require explicit human completion. No medical use, stable-version or scientific-accuracy claim from fixture results alone.
