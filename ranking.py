"""Shared ranking and evidence logic for the app and benchmark."""

from collections import Counter
from dataclasses import dataclass
from math import log1p
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


LEXICAL_METHODS = ('Pairwise 70/30 baseline', 'TF-IDF', 'BM25')
SEMANTIC_METHODS = ('Sentence embeddings', 'Hybrid', 'Cross-encoder reranking')
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
MODEL_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
TOKEN_PATTERN = re.compile(r'[^\W_]+(?:[.+#-][^\W_]+)*(?:\+\+|#)?')
STOP_WORDS = frozenset('a an and are as at be by for from in is of on or that the to with'.split())


@dataclass(frozen=True)
class Resume:
    name: str
    pages: tuple[str, ...]


@dataclass(frozen=True)
class Evidence:
    requirement: str
    priority: str
    status: str
    page: int | None = None
    quote: str = ''


def redact_contacts(text):
    text = re.sub(r'\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b', ' ', text)
    return re.sub(r'(?<!\w)\+?\d[\d(). \t-]{8,}\d(?!\w)',
                  lambda match: ' ' if sum(char.isdigit() for char in match[0]) >= 10 else match[0], text)


def tokens(text):
    return [word for word in TOKEN_PATTERN.findall(text.lower()) if word not in STOP_WORDS]


def features(words):
    return set(words) | {' '.join(pair) for pair in zip(words, words[1:])}


def tfidf_scores(query, documents):
    if not any(tokens(text) for text in documents):
        return np.zeros(len(documents))
    vectorizer = TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(documents)
    return (matrix @ vectorizer.transform([query]).T).toarray().ravel()


def pairwise_baseline(query, documents):
    job_features = features(tokens(query))
    scores = []
    for document in documents:
        coverage = len(job_features & features(tokens(document))) / max(1, len(job_features))
        pair_score = tfidf_scores(query, [query, document])[1]
        scores.append(0.7 * coverage + 0.3 * pair_score)
    return np.asarray(scores)


def bm25_scores(query, documents):
    counts = [Counter(tokens(document)) for document in documents]
    average_length = max(1, sum(sum(row.values()) for row in counts) / len(counts))
    scores = np.zeros(len(counts))
    for term in dict.fromkeys(tokens(query)):
        frequency = sum(term in row for row in counts)
        idf = log1p((len(counts) - frequency + 0.5) / (frequency + 0.5))
        for index, row in enumerate(counts):
            length_factor = 0.25 + 0.75 * sum(row.values()) / average_length
            scores[index] += idf * row[term] * 2.5 / (row[term] + 1.5 * length_factor)
    return scores


def document_chunks(document):
    words = document.split()
    return [' '.join(words[start:start + 100]) for start in range(0, max(1, len(words) - 20), 80)]


def semantic_scores(query, documents, encoder, backend='NumPy'):
    # Overlapping chunks keep long resumes within the encoder's input limit in typical prose.
    chunks = []
    boundaries = []
    for document in documents:
        boundaries.append(len(chunks))
        chunks.extend(document_chunks(document))
    boundaries.append(len(chunks))
    vectors = np.asarray(encoder.encode([query, *chunks], normalize_embeddings=True))
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks) + 1 or not np.isfinite(vectors).all():
        raise ValueError('The embedding model returned invalid vectors.')
    if backend == 'FAISS':
        import faiss

        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors[1:])
        values, positions = index.search(vectors[:1], len(chunks))
        similarities = np.empty(len(chunks), dtype=np.float32)
        similarities[positions[0]] = values[0]
    else:
        similarities = vectors[1:] @ vectors[0]
    return np.asarray([similarities[start:end].max() for start, end in zip(boundaries, boundaries[1:])])


def hybrid_scores(lexical, semantic, lexical_weight):
    def normalize(scores):
        spread = np.ptp(scores)
        return (scores - scores.min()) / spread if spread else np.zeros_like(scores)

    return lexical_weight * normalize(lexical) + (1 - lexical_weight) * normalize(semantic)


def rerank_shortlist(query, documents, retrieval_scores, reranker, top_k):
    order = ranked_indices(retrieval_scores)
    shortlist = order[:top_k]
    pairs, boundaries = [], [0]
    for index in shortlist:
        pairs.extend((query, chunk) for chunk in document_chunks(documents[index]))
        boundaries.append(len(pairs))
    values = np.asarray(reranker.predict(pairs, show_progress_bar=False)).reshape(-1)
    if len(values) != len(pairs) or not np.isfinite(values).all():
        raise ValueError('The cross-encoder returned invalid passage scores.')
    best = [start + int(values[start:end].argmax()) for start, end in zip(boundaries, boundaries[1:])]
    return order, {index: (float(values[hit]), pairs[hit][1]) for index, hit in zip(shortlist, best)}


def shortlist_scores(retrieval_order, passages, top_k):
    shortlist, tail = retrieval_order[:top_k], retrieval_order[top_k:]
    order = sorted(shortlist, key=lambda index: -passages[index][0]) + tail
    scores = np.empty(len(retrieval_order))
    scores[order] = np.arange(len(retrieval_order), 0, -1)
    return scores


def rerank_scores(query, documents, retrieval_scores, reranker, top_k):
    order, passages = rerank_shortlist(query, documents, retrieval_scores, reranker, top_k)
    return shortlist_scores(order, passages, top_k)


def scoring_inputs(job, resumes):
    query = redact_contacts('\n'.join(requirement for _, requirement in parse_requirements(job)))
    documents = [redact_contacts('\n'.join(resume.pages)) for resume in resumes]
    return query, documents


def score_resumes(job, resumes, methods, encoder=None, lexical_weight=0.5, *,
                  reranker=None, top_k=20, backend='NumPy'):
    if not resumes:
        return {method: np.array([]) for method in methods}
    query, documents = scoring_inputs(job, resumes)
    scores = {}
    if LEXICAL_METHODS[0] in methods:
        scores[LEXICAL_METHODS[0]] = pairwise_baseline(query, documents)
    if 'TF-IDF' in methods:
        scores['TF-IDF'] = tfidf_scores(query, documents)
    if 'BM25' in methods or 'Hybrid' in methods:
        scores['BM25'] = bm25_scores(query, documents)
    if any(method in methods for method in SEMANTIC_METHODS):
        if encoder is None:
            raise ValueError('Sentence embeddings require an encoder.')
        scores['Sentence embeddings'] = semantic_scores(query, documents, encoder, backend)
    if 'Cross-encoder reranking' in methods:
        if reranker is None or top_k < 1:
            raise ValueError('Reranking requires a cross-encoder and a positive shortlist size.')
        scores['Cross-encoder reranking'] = rerank_scores(query, documents,
                                                         scores['Sentence embeddings'], reranker, top_k)
    if 'Hybrid' in methods:
        scores['Hybrid'] = hybrid_scores(scores['BM25'], scores['Sentence embeddings'], lexical_weight)
    return {method: scores[method] for method in methods}


def ranked_indices(scores):
    return np.argsort(-np.asarray(scores), kind='stable').tolist()


def parse_requirements(job):
    for line in job.splitlines():
        line = re.sub(r'^\s*(?:[-*•]|\d+[.)])\s+', '', line).strip()
        if not tokens(line):
            continue
        prefix, separator, remainder = line.partition(':')
        priority = prefix.strip().lower()
        if separator and priority in {'required', 'preferred'} and tokens(remainder):
            yield priority.capitalize(), remainder.strip()
        else:
            yield 'Unspecified', line


def resume_evidence(job, resume):
    passages = []
    for page_number, page in enumerate(resume.pages, start=1):
        # Keep adjacent PDF lines together so wrapped requirements can still match.
        for passage in re.split(r'\n\s*\n|(?<=[.!?])\s+', page):
            quote = ' '.join(redact_contacts(passage).split())
            words = tokens(quote)
            if words:
                passages.append((page_number, quote, words, set(words)))
    results = []
    for priority, requirement in parse_requirements(job):
        wanted = tokens(requirement)
        wanted_set = set(wanted)
        best = Evidence(requirement, priority, 'No evidence found')
        best_count = 0
        for page, quote, words, word_set in passages:
            exact = any(words[i:i + len(wanted)] == wanted for i in range(len(words) - len(wanted) + 1))
            if exact:
                best = Evidence(requirement, priority, 'Phrase match', page, quote)
                break
            overlap = len(wanted_set & word_set)
            if overlap > best_count and overlap >= max(2, (len(wanted_set) + 1) // 2):
                best = Evidence(requirement, priority, 'Partial wording match', page, quote)
                best_count = overlap
        results.append(best)
    return results


def add_semantic_leads(evidence, resume, encoder):
    passages = [(page, chunk) for page, text in enumerate(resume.pages, 1)
                for chunk in document_chunks(redact_contacts(text)) if chunk.strip()]
    if not passages:
        return evidence
    updated = []
    for item in evidence:
        if item.quote:
            updated.append(item)
            continue
        vectors = np.asarray(encoder.encode([item.requirement, *(text for _, text in passages)],
                                            normalize_embeddings=True))
        page, quote = passages[int(np.argmax(vectors[1:] @ vectors[0]))]
        updated.append(Evidence(item.requirement, item.priority, 'Semantic lead for review', page, quote))
    return updated
