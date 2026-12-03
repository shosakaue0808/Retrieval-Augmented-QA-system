"""Local CPU checks for the core algorithms. Run with python test_rag.py."""

import math

import torch

from rag_core import (bm25_score, bm25_search, best_span, build_inverted_index, build_prompt, chunk_words,
                      dense_search, dpr_loss, exact_match, mrr, recall_at_k, token_f1)

PASS, FAIL = "  PASS  ", "  FAIL  "
results = []


def check(name, fn, detail=""):
    try:
        condition = bool(fn())
        extra = detail
    except NotImplementedError:
        condition, extra = False, "not implemented yet"
    except Exception as err:
        condition, extra = False, "%s: %s" % (type(err).__name__, err)
    results.append(condition)
    print("%s %s%s" % (PASS if condition else FAIL, name, "" if condition or not extra else "\n         " + extra))


DOCS = [["utah", "utes", "utes"], ["utes", "football"], ["football", "stadium", "stadium", "utah"]]
LENGTHS = [len(d) for d in DOCS]


def reference_bm25(query, d, k=1.2, b=0.75):
    N, avg = len(DOCS), sum(LENGTHS) / len(DOCS)
    total = 0.0
    for t in set(query):
        df = sum(1 for doc in DOCS if t in doc)
        tf = DOCS[d].count(t)
        if tf:
            total += math.log(N / df) * tf / (k * (1 - b + b * LENGTHS[d] / avg) + tf)
    return total


def main():
    print("\n--- chunking ------------------------------------------------")
    text = " ".join("w%d" % i for i in range(120))
    check("120 words, size 100, overlap 20 -> 2 chunks",
          lambda: len(chunk_words(text, 100, 20)) == 2)
    check("the second chunk starts 80 words in",
          lambda: chunk_words(text, 100, 20)[1].split()[0] == "w80")
    check("chunks cover every word",
          lambda: set(" ".join(chunk_words(text, 30, 5)).split()) == set(text.split()))
    check("a short text is one chunk", lambda: chunk_words("a b c", 100, 20) == ["a b c"])
    check("an empty text is no chunks", lambda: chunk_words("", 100, 20) == [])

    print("\n--- inverted index and BM25 --------------------------------")
    check("postings hold counts per document",
          lambda: build_inverted_index(DOCS)["utes"] == {0: 2, 1: 1})
    check("only documents containing the term are in its postings",
          lambda: build_inverted_index(DOCS)["stadium"] == {2: 2})
    index = None
    try:
        index = build_inverted_index(DOCS)
    except Exception:
        pass
    for d in range(3):
        check("bm25_score matches the formula on document %d" % d,
              lambda d=d: abs(bm25_score(["utes", "stadium", "utes"], d, index, LENGTHS)
                              - reference_bm25(["utes", "stadium"], d)) < 1e-6)
    check("a term in no document adds nothing",
          lambda: bm25_score(["zebra"], 0, index, LENGTHS) == 0.0)
    check("bm25_search ranks best first",
          lambda: [d for d, _ in bm25_search(["utes", "stadium"], index, LENGTHS, top_k=3)]
          == sorted(range(3), key=lambda d: -reference_bm25(["utes", "stadium"], d)))
    check("bm25_search skips documents that share no term with the query",
          lambda: [d for d, _ in bm25_search(["stadium"], index, LENGTHS, top_k=3)] == [2])

    print("\n--- dense retrieval -----------------------------------------")
    torch.manual_seed(0)
    q, p = torch.randn(4, 8), torch.randn(10, 8)
    check("dense_search returns [num_queries, top_k]",
          lambda: tuple(dense_search(q, p, 3)[1].shape) == (4, 3))
    check("dense_search scores are dot products, best first",
          lambda: torch.allclose(dense_search(q, p, 3)[0], torch.topk(q @ p.T, 3, dim=-1).values))
    pos, negs = torch.randn(8), torch.randn(3, 8)
    ref_loss = -torch.log_softmax(torch.cat([pos[None], negs]) @ q[0], dim=-1)[0]
    check("dpr_loss is the NLL of the positive among n + 1",
          lambda: abs(float(dpr_loss(q[0], pos, negs)) - float(ref_loss)) < 1e-5)

    print("\n--- retrieval metrics ---------------------------------------")
    check("MRR averages the reciprocal ranks across queries",
          lambda: abs(mrr([[4, 1, 7], [2, 9, 4], [5, 3, 8]], [4, 4, 3]) - (1 + 1 / 3 + 1 / 2) / 3) < 1e-9)
    check("MRR is 0 when nothing is found", lambda: mrr([[1, 2]], [9]) == 0.0)
    check("recall@k", lambda: recall_at_k([[4, 1, 7], [2, 9, 4], [5, 3, 8]], [4, 4, 3], 2) == 2 / 3)

    print("\n--- reader --------------------------------------------------")
    P = torch.zeros(6, 2)
    P[1, 0] = 6.0      # start score 6 at token 1
    P[3, 1] = 4.0      # end score 4 at token 3, so span (1, 3) scores 10
    P[0, 1] = 9.0      # end score 9 at token 0: (1, 0) would score 15 but ends before it starts; (0, 0) scores 9
    S, E = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    check("best_span finds the best allowed span", lambda: tuple(best_span(P, S, E, 15)) == (1, 3),
          "spans that end before they start must be masked")
    check("best_span respects max_answer_len", lambda: tuple(best_span(P, S, E, 2)) == (0, 0),
          "with max_answer_len=2, (1, 3) is too long and the best allowed span is (0, 0)")
    check("best_span returns Python ints", lambda: all(isinstance(x, int) for x in best_span(P, S, E, 15)))
    check("build_prompt contains the question and every passage",
          lambda: all(s in build_prompt("Who?", ["alpha passage", "beta passage"])
                      for s in ["Who?", "alpha passage", "beta passage"]))

    print("\n--- answer metrics ------------------------------------------")
    gold, pred = "The capital of France is Paris.", "Paris is the capital of France."
    check("Exact Match detects reordered words", lambda: exact_match(pred, gold) == 0.0)
    check("Exact Match ignores case, punctuation and articles",
          lambda: exact_match("the New York Knicks", "New York Knicks!") == 1.0)
    check("F1 is 1 for the same tokens in a different order", lambda: abs(token_f1(pred, gold) - 1.0) < 1e-9)
    check("F1 with precision 1 and recall 2/3", lambda: abs(token_f1("New York", "New York Knicks") - 0.8) < 1e-9)
    check("F1 counts repeated tokens", lambda: abs(token_f1("utes utes utes", "utes utes") - 0.8) < 1e-9)
    check("F1 is 0 with nothing shared", lambda: token_f1("Salt Lake City", "1890") == 0.0)

    print("\n%d / %d checks passed" % (sum(results), len(results)))


if __name__ == "__main__":
    main()
