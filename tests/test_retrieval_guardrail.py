import numpy as np
import pytest

from grounded_rag.chunker import Chunk
from grounded_rag.embed import HashEmbedder
from grounded_rag.guardrail import PRIOR, Guardrail, lexical_support
from grounded_rag.retriever import HybridRetriever, rrf

CHUNKS = [
    Chunk("a#1", "a.md", "§ x", "Relief valves are tested every 6 months."),
    Chunk("b#1", "b.md", "§ y", "The pump must never run dry for more than 10 seconds."),
    Chunk("c#1", "c.md", "§ z", "Forklifts are parked in bay four overnight."),
]


class ReverseReranker:
    name = "reverse"

    def score(self, query, texts):
        return [float(i) for i in range(len(texts))]  # prefers the last candidate


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_every_mode_ranks_relevant_chunk_first(mode):
    r = HybridRetriever(HashEmbedder(), mode=mode)
    r.build(CHUNKS)
    assert r.search("how long can the pump run dry", k=2)[0].chunk.id == "b#1"


def test_rrf_rewards_agreement():
    fused = rrf([np.array([0, 1, 2]), np.array([0, 2, 1])], 3)
    assert fused.argmax() == 0 and fused[1] == fused[2]


def test_reranker_reorders_candidates():
    r = HybridRetriever(HashEmbedder(), reranker=ReverseReranker(), candidates=3)
    r.build(CHUNKS)
    hits = r.search("pump run dry", k=1)
    assert len(hits) == 1 and hits[0].rerank == 2.0


def test_expansion_changes_dense_query():
    r = HybridRetriever(HashEmbedder(), mode="dense")
    r.build(CHUNKS)
    assert r.search("bay", k=1, expansion="forklifts parked overnight")[0].chunk.id == "c#1"


def test_bad_mode_rejected():
    with pytest.raises(ValueError):
        HybridRetriever(HashEmbedder(), mode="magic")


def test_index_save_load_roundtrip(tmp_path):
    r = HybridRetriever(HashEmbedder())
    r.build(CHUNKS)
    r.save(tmp_path, {"k": 1})
    r2 = HybridRetriever(HashEmbedder())
    assert r2.load(tmp_path) == {"k": 1}
    assert r2.search("relief valves tested", k=1)[0].chunk.id == "a#1"


def test_lexical_support_ignores_citation_markers():
    assert lexical_support("tested every 6 months [1]", [CHUNKS[0].text]) == 1.0
    assert lexical_support("", ["anything"]) == 0.0


FEATS = {"retrieval": 0.8, "rerank": 0.9, "grounded": 1.0, "lexical": 1.0, "model_abstained": False}


def test_guardrail_passes_strong_evidence():
    v = Guardrail(PRIOR).check(FEATS)
    assert not v.abstain and v.confidence > 0.5


def test_guardrail_flags_weak_evidence_with_reason():
    v = Guardrail(PRIOR).check({**FEATS, "retrieval": 0.2, "grounded": 0.0, "lexical": 0.3})
    assert v.abstain and v.needs_review and "weakest signal" in v.reasons[0]


def test_guardrail_respects_model_abstain():
    v = Guardrail(PRIOR).check({**FEATS, "model_abstained": True})
    assert v.abstain and v.confidence == 0.0


def test_guardrail_loads_calibration_file(tmp_path):
    p = tmp_path / "cal.json"
    p.write_text('{"weights": [0, 0, 0, 0], "bias": 0.0, "threshold": 0.6}')
    g = Guardrail.from_file(str(p))
    assert g.score(FEATS) == 0.5 and g.check(FEATS).abstain
