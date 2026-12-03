"""Passage chunking, retrieval, answer selection, prompting, and QA metrics."""

import math
import re
from collections import Counter

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def simple_tokenize(text):
    """Lowercase, then keep runs of letters and digits. "Jarvik-7!" -> ["jarvik", "7"]"""
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize_answer(s):
    """SQuAD-style normalization: lowercase, drop punctuation and the articles a/an/the, squeeze spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch.isalnum() or ch.isspace())
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


# ---------------------------------------------------------------------------
# Passage chunking
# ---------------------------------------------------------------------------

def chunk_words(text, chunk_size=100, overlap=20):
    """
    Split a document into chunks of `chunk_size` whitespace-separated words, where
    each chunk starts `chunk_size - overlap` words after the previous one.

    The last chunk may be shorter, and no chunk is entirely contained in the one
    before it (so a 120-word text with the defaults gives two chunks, not three).
    An empty text gives no chunks.

    Returns a list of strings.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    words = text.split()
    chunks = []
    start_idx = 0
    while start_idx < len(words):
        end_idx = min(start_idx + chunk_size, len(words))
        chunks.append(" ".join(words[start_idx:end_idx]))
        # Stop before a trailing chunk would repeat words already covered.
        if end_idx == len(words):
            break
        start_idx += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Sparse retrieval
# ---------------------------------------------------------------------------

def build_inverted_index(docs_tokens):
    """
    docs_tokens: list of documents, each a list of tokens; the document id is its
                 position in the list

    Returns the inverted index: {term: {doc_id: count of term in that document}}.
    The postings of a term hold only the documents that contain it, so the
    document frequency of a term is len(index[term]).

        [["utah", "utes", "utes"], ["utes", "football"]]
        -> {"utah": {0: 1}, "utes": {0: 2, 1: 1}, "football": {1: 1}}
    """
    inverted_idx = {}
    for i in range(len(docs_tokens)): # each doc with idx
        doc_tokens = docs_tokens[i]
        for word in doc_tokens:
            current_status = inverted_idx.get(word, {}) # get status of doc id with frequency on the word
            current_status[i] = current_status.get(i, 0) + 1 # increment frequency
            inverted_idx[word] = current_status # update status of doc id with frequency on the word
    return inverted_idx


def bm25_score(query_tokens, doc_id, index, doc_lengths, k=1.2, b=0.75):
    """
    BM25 score of one document for a query (Jurafsky & Martin, Ch. 11), summed
    over the DISTINCT query terms t:

        log(N / df_t) * tf_{t,d} / (k * (1 - b + b * |d| / |d_avg|) + tf_{t,d})

    N is the number of documents, df_t the number of documents containing t,
    tf_{t,d} the count of t in d, |d| the length of d in tokens and |d_avg| the
    average document length. A term not in d, or in no document, adds nothing.

    Read everything from `index` and `doc_lengths` (doc_lengths[d] is |d|).
    Returns a float.
    """
    score = 0.0
    N = len(doc_lengths)
    if N == 0:
        return 0
    d_avg = sum(doc_lengths)/N

    for token in set(query_tokens):
        token_freq = index.get(token, {})
        df_t = len(token_freq)
        tf_td = token_freq.get(doc_id, 0)

        if(df_t == 0 or tf_td == 0):
            continue

        score += math.log(N/df_t) * tf_td/(k*(1-b+b*doc_lengths[doc_id]/d_avg) +tf_td)
    return score


def bm25_search(query_tokens, index, doc_lengths, top_k=5, k=1.2, b=0.75):
    """
    Score only the documents that share at least one term with the query (look
    them up in the postings; that is what the inverted index is for), and return
    the best `top_k` as (doc_id, score) pairs, best first. Break ties by the
    smaller doc_id.
    """
    candidates = set()
    for token in set(query_tokens):
        candidates.update(index.get(token, {}))

    scored = [
        (doc_id, bm25_score(query_tokens, doc_id, index, doc_lengths, k, b))
        for doc_id in candidates
    ]
    return sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:top_k]



# ---------------------------------------------------------------------------
# Dense retrieval
# ---------------------------------------------------------------------------

def dense_search(query_vecs, passage_vecs, top_k=5):
    """
    Exact maximum inner product search.

    query_vecs:   tensor [num_queries, dim]
    passage_vecs: tensor [num_passages, dim]

    Returns (scores, ids), both [num_queries, top_k], best first, where the
    score of a passage is the dot product of its vector with the query's.
    One matrix multiplication; no loops.
    """
    scores = query_vecs.matmul(passage_vecs.T)
    # Get the topk best passage for each query. One query is one row 
    top_kscores, ids = torch.topk(scores, k=top_k, dim=1)
    return top_kscores, ids



def dpr_loss(q_vec, pos_vec, neg_vecs):
    """
    Dense retriever training loss for one question and one positive passage.

    q_vec:    tensor [dim], the question
    pos_vec:  tensor [dim], the positive passage
    neg_vecs: tensor [n, dim], the negative passages

    Score all n + 1 candidates by dot product with q_vec, take a softmax over them,
    and return the negative log-likelihood of the positive one, as a scalar tensor.
    """
    log_sftmax = nn.LogSoftmax(dim = 0)
    loss_fn = nn.NLLLoss()
    pos_vec = pos_vec.unsqueeze(0)
    candidates = torch.cat([pos_vec, neg_vecs], dim=0)

    scores = candidates.matmul(q_vec)
    log_probs = log_sftmax(scores)
    target = torch.tensor([0], dtype=torch.long, device=log_probs.device)
    loss = loss_fn(log_probs.unsqueeze(0), target)
    return loss


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def mrr(rankings, gold_ids):
    """
    Mean reciprocal rank.

    rankings: one ranked list of doc ids per query, best first
    gold_ids: the id of the one relevant document for each query

    For each query, 1 / (position of the gold id, counting from 1), or 0 if it is
    not in the list. Returns the average over queries, a float.
    """
    if not rankings:
        return 0.0

    score = 0.0
    for i in range(len(rankings)):
        ranking= rankings[i]
        for j in range(len(ranking)):
            if ranking[j] == gold_ids[i]:
                score += 1/(j+1)
                break
    return score / len(rankings)

def recall_at_k(rankings, gold_ids, k):
    """
    Fraction of queries whose gold id is among the first k of their ranking.

    If the relevant document ranks first, third, and outside the results for
    three queries, recall@1 is 1/3 and recall@3 is 2/3.
    """
    if not rankings:
        return 0.0

    hit = 0
    for ranking, gold_id in zip(rankings, gold_ids):
        if gold_id in ranking[:k]:
            hit += 1
    return hit / len(rankings)


# ---------------------------------------------------------------------------
# Reader and generator
# ---------------------------------------------------------------------------

def best_span(P, S, E, max_answer_len=15):
    """
    Extract the highest-scoring answer span from a passage.

    P: tensor [n, d], the final representation of each passage token
    S: tensor [d], the start vector;  E: tensor [d], the end vector

    The score of the span from token i to token j is S . P[i] + E . P[j]. Return
    the (i, j) of the highest-scoring span with i <= j and j - i + 1 <=
    max_answer_len, as two Python ints. Compute all n x n span scores at once and
    mask the spans that are not allowed with float('-inf'); no loops.
    """
    # take dot produt between S and P of each row, and E and P of each row
    start_score = P.matmul(S)
    end_score = P.matmul(E)
    # addition by broadcasting
    span_scores = start_score.unsqueeze(1) + end_score.unsqueeze(0) # start_score [n, 1], end_score [1, n] 
    rows, _ = span_scores.shape

    # make upper triangle mask with 1 and include and above diagonal
    end_after_start = torch.triu(
        torch.ones(rows, rows, dtype=torch.bool, device=span_scores.device),
        diagonal=0,
    )

    # make lower triangle mask with 1
    short_enough = torch.tril(
        torch.ones(rows, rows, dtype=torch.bool, device=span_scores.device),
        diagonal=max_answer_len - 1
    )

    mask = end_after_start & short_enough

    # if fill position of masked entry in scores to be -inf
    span_scores = span_scores.masked_fill(
        mask == 0,
        float("-inf")
    )

    best_flat = torch.argmax(span_scores).item()
    start = best_flat // rows
    end = best_flat % rows
    return start, end






def build_prompt(question, passages):
    """
    Build a prompt with numbered passages followed by the question and a
    request for a short answer based on those passages.
    """
    prompt_parts = []

    for i, passage in enumerate(passages, start=1):
        prompt_parts.append(
            f"Passage {i}:\n{passage}"
        )

    context = "\n\n".join(prompt_parts)

    prompt = (
        f"{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using the passages. "
        "Give only a short answer."
    )

    return prompt


# ---------------------------------------------------------------------------
# Answer metrics
# ---------------------------------------------------------------------------

def exact_match(prediction, gold):
    """1.0 if normalize_answer(prediction) == normalize_answer(gold), else 0.0."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(gold) else 0.0


def token_f1(prediction, gold):
    """
    Token F1 after normalize_answer, splitting on whitespace and treating each
    answer as a bag of tokens (a token that occurs twice in both counts twice).
    Precision: share of predicted tokens that are gold. Recall: share of gold
    tokens that are predicted. F1: their harmonic mean, or 0.0 if no token is
    shared.
    """
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    shared = Counter(pred_tokens) & Counter(gold_tokens)
    num_shared = sum(shared.values())

    if num_shared == 0:
        return 0.0

    precision = num_shared / len(pred_tokens)
    recall = num_shared / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)
