"""Shared quote-presence policy; NOT entailment or scientific validation."""
import unicodedata
from collections.abc import Mapping
POLICY = "nfc_whitespace_case_sensitive_v1"

def normalize_quote(text):
    if not isinstance(text, str): return ""
    return " ".join(unicodedata.normalize("NFC", text).split())

def verify_item(citations, quotes, abstracts, *, require_two=False):
    if not isinstance(citations, (list,tuple)) or not citations or any(not isinstance(p,str) or not p.isascii() or not p.isdigit() for p in citations):
        return False, False, "Missing or invalid citation PMID."
    ids=set(citations)
    if len(ids)!=len(citations) or (require_two and len(ids)<2):
        return False, False, "Duplicate PMID or insufficient distinct conflict citations."
    if not isinstance(quotes,(list,tuple)) or not quotes or any(not isinstance(q,Mapping) for q in quotes):
        return False, False, "Missing or invalid evidence quotes."
    qids=[q.get("pmid") for q in quotes]
    if any(not isinstance(p,str) for p in qids) or set(qids)!=ids or not ids<=abstracts.keys():
        return False, False, "Citation and quote PMIDs must match supplied evidence."
    for q in quotes:
        p=q['pmid']; quote=normalize_quote(q.get('quote')); source=normalize_quote(abstracts[p])
        if len(quote)<12 or not source or quote not in source:
            return True, False, f"Quote does not match supplied abstract for PMID {p} under {POLICY}."
    return True, True, "Quote presence verified; semantic entailment not assessed."
