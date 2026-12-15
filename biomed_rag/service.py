
import time
from .schemas import (
    GeneratedRAGPayload, EvidenceSource, RAGResponse,
    ValidatedClaim, ValidatedConflict, RejectedOutput,
)
from .evidence import build_context, normalize_quote
from .provider import (
    parse_generated_payload, ModelTimeoutError,
    ModelUnavailableError, InvalidModelOutputError,
)

class RAGService:
    def __init__(
        self, retrieval_service, evidence_repository, provider,
        max_total_context_chars=18000, max_abstract_chars=4500,
    ):
        self.retrieval_service = retrieval_service
        self.evidence_repository = evidence_repository
        self.provider = provider
        self.max_total_context_chars = max_total_context_chars
        self.max_abstract_chars = max_abstract_chars

    def _abstention(self, question, mode, retrieval, pmids, warnings, reason, started):
        return RAGResponse(
            question=question,
            answer_summary=reason,
            claims=[],
            conflicts=[],
            limitations=[reason],
            evidence_sources=[],
            retrieved_pmids=pmids,
            evidence_count=0,
            requested_mode=mode,
            actual_mode=retrieval.get("actual_mode", mode),
            score_type=retrieval.get("score_type"),
            citation_validation_status="not_applicable",
            claim_entailment_status="not_assessed",
            rejected_outputs=[],
            abstained=True,
            model=getattr(self.provider, "model", "unknown"),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            warnings=warnings,
        )

    @staticmethod
    def _validate_quotes(citations, quotes, evidence_by_pmid, require_two=False):
        if not citations:
            return False, "No citation PMID was supplied."
        if require_two and len(set(citations)) < 2:
            return False, "A conflict note must cite at least two distinct PMIDs."
        if len(set(citations)) != len(citations):
            return False, "Duplicate citation PMID."
        quote_pmids = set()
        for quote in quotes:
            pmid = quote.pmid
            if pmid not in evidence_by_pmid:
                return False, f"PMID {pmid} is not in the retrieved evidence set."
            source = evidence_by_pmid[pmid].get("abstract_for_prompt", "")
            if not source:
                return False, f"PMID {pmid} has no abstract in the model context."
            if normalize_quote(quote.quote) not in normalize_quote(source):
                return False, f"Quoted text does not match the supplied abstract for PMID {pmid}."
            quote_pmids.add(pmid)
        missing_quote = set(citations) - quote_pmids
        extra_quote = quote_pmids - set(citations)
        if missing_quote:
            return False, "Every cited PMID must have its own verified quote."
        if extra_quote:
            return False, "Evidence quote references a PMID not listed in the citations."
        return True, "Quote presence verified; semantic entailment not assessed."

    def answer(self, request):
        started = time.perf_counter()
        question = request.question.strip()
        retrieval = self.retrieval_service.search(
            question, mode=request.mode, top_k=request.top_k, rewrite=request.rewrite
        )
        hits = retrieval.get("items", [])
        retrieved_pmids = list(dict.fromkeys(str(hit["pmid"]) for hit in hits))
        warnings = list(retrieval.get("warnings", []))

        if not retrieved_pmids:
            return self._abstention(
                question, request.mode, retrieval, [], warnings,
                "没有检索到符合条件的文献，因此不生成研究结论。", started
            )

        records = self.evidence_repository.fetch_by_pmids(retrieved_pmids)
        evidence_items = []
        missing_records = []
        missing_abstracts = []

        for hit in hits:
            pmid = str(hit["pmid"])
            record = records.get(pmid)
            if record is None:
                missing_records.append(pmid)
                continue
            abstract = (record.get("abstract") or "").strip()
            if not abstract:
                missing_abstracts.append(pmid)
                continue
            evidence_items.append({
                **record,
                "abstract": abstract,
                "abstract_for_prompt": "",
                "abstract_truncated": False,
                "retrieval_rank": hit.get("rank"),
                "retrieval_score": hit.get("score"),
            })

        if missing_records:
            warnings.append("Database records missing for retrieved PMIDs: " + ", ".join(missing_records))
        if missing_abstracts:
            warnings.append("Abstract missing; excluded from generation: " + ", ".join(missing_abstracts))

        if not evidence_items:
            return self._abstention(
                question, request.mode, retrieval, retrieved_pmids, warnings,
                "检索结果没有可用于综合分析的摘要，因此不调用模型。", started
            )

        context = build_context(
            evidence_items,
            max_total_chars=self.max_total_context_chars,
            max_abstract_chars=self.max_abstract_chars,
        )
        evidence_by_pmid = {
            item["pmid"]: item for item in evidence_items if item.get("abstract_for_prompt")
        }
        if not evidence_by_pmid or not context.strip():
            return self._abstention(
                question, request.mode, retrieval, retrieved_pmids, warnings,
                "上下文构建后没有可用摘要证据，因此不调用模型。", started
            )

        raw = self.provider.generate(
            question, context, GeneratedRAGPayload.model_json_schema()
        )
        generated = parse_generated_payload(raw, GeneratedRAGPayload)

        valid_claims, valid_conflicts, rejected = [], [], []
        for claim in generated.claims:
            ok, reason = self._validate_quotes(
                claim.citation_pmids, claim.evidence_quotes, evidence_by_pmid
            )
            if ok:
                valid_claims.append(ValidatedClaim(
                    claim_id=claim.claim_id,
                    text=claim.text,
                    citation_pmids=claim.citation_pmids,
                    evidence_quotes=claim.evidence_quotes,
                ))
            else:
                rejected.append(RejectedOutput(
                    item_type="claim", item_id=claim.claim_id, reason=reason
                ))

        for index, conflict in enumerate(generated.conflicts, start=1):
            ok, reason = self._validate_quotes(
                conflict.pmids, conflict.evidence_quotes, evidence_by_pmid, require_two=True
            )
            if ok:
                valid_conflicts.append(ValidatedConflict(
                    topic=conflict.topic,
                    description=conflict.description,
                    pmids=conflict.pmids,
                    evidence_quotes=conflict.evidence_quotes,
                ))
            else:
                rejected.append(RejectedOutput(
                    item_type="conflict", item_id=f"conflict_{index}", reason=reason
                ))

        if rejected:
            warnings.append(
                f"{len(rejected)} model output item(s) failed citation/quote validation and were removed."
            )

        if rejected and (valid_claims or valid_conflicts):
            validation_status = "partial"
        elif rejected:
            validation_status = "rejected"
        elif valid_claims or valid_conflicts:
            validation_status = "verified_quote_presence"
        else:
            validation_status = "no_claims"

        abstained = not valid_claims and not valid_conflicts
        # Never expose free-form model summary: it could repeat rejected claims.
        if abstained:
            summary = "未获得通过引用与原文片段检查的陈述，无法生成可核查的研究结论。"
        else:
            summary = "；".join(c.text for c in valid_claims)
            if valid_conflicts:
                summary += ("；" if summary else "") + "存在待人工核实的研究差异，请查看 conflicts。"
        limitations = ["仅验证 PMID 与原文片段存在性，未验证语义支持、研究质量或因果关系。"]
        if rejected:
            limitations.append("部分或全部模型输出被引用检查拦截。")

        sources = [
            EvidenceSource(
                pmid=item["pmid"],
                title=item["title"],
                journal=str(item["journal"]) if item.get("journal") is not None else None,
                year=str(item["year"]) if item.get("year") is not None else None,
                url=item.get("url"),
                abstract_truncated=item["abstract_truncated"],
            )
            for item in evidence_by_pmid.values()
        ]

        return RAGResponse(
            question=question,
            answer_summary=summary,
            claims=valid_claims,
            conflicts=valid_conflicts,
            limitations=limitations,
            evidence_sources=sources,
            retrieved_pmids=retrieved_pmids,
            evidence_count=len(evidence_by_pmid),
            requested_mode=request.mode,
            actual_mode=retrieval.get("actual_mode", request.mode),
            score_type=retrieval.get("score_type"),
            citation_validation_status=validation_status,
            claim_entailment_status="not_assessed",
            rejected_outputs=rejected,
            abstained=abstained,
            model=getattr(self.provider, "model", "unknown"),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            warnings=warnings,
        )
