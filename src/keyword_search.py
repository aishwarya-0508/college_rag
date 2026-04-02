import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import re
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

# ── Stop words ────────────────────────────
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can",
    "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "and", "or", "but", "not", "this", "that", "it", "its",
    "as", "if", "then", "than", "so", "up", "out", "about",
    "into", "through", "during", "before", "after", "above",
    "between", "each", "all", "both", "few", "more", "most",
    "other", "some", "such", "no", "nor", "only", "own", "same",
    "per", "i", "we", "you", "he", "she", "they", "their", "our"
}

# ── Simple lemmatization rules ─────────────
LEMMA_RULES = [
    ("ations", "ate"), ("ation", "ate"), ("ating", "ate"),
    ("ments", "ment"), ("nesses", "ness"), ("ities", "ity"),
    ("ies", "y"), ("ves", "f"), ("ees", "ee"),
    ("ers", "er"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""),
]

def lemmatize(word):
    """Apply simple suffix rules to normalize a word."""
    if len(word) <= 3:
        return word
    for suffix, replacement in LEMMA_RULES:
        if word.endswith(suffix) and len(word) - len(suffix) > 2:
            return word[:-len(suffix)] + replacement
    return word

def tokenize(text, use_lemmatization=True, remove_stop_words=True):
    """
    Convert text to clean tokens.
    Steps: lowercase → remove punctuation → split →
           remove stop words → optional lemmatization
    """
    text   = text.lower()
    text   = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    if remove_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    else:
        tokens = [t for t in tokens if len(t) > 1]
    if use_lemmatization:
        tokens = [lemmatize(t) for t in tokens]
    return tokens


class InvertedIndex:
    """
    Builds an inverted index from document chunks.
    Supports TF-IDF-style ranking and matched term explanation.
    """

    def __init__(self):
        # term → {doc_id: [positions]}
        self.index        = defaultdict(lambda: defaultdict(list))
        self.documents    = {}   # doc_id → {text, metadata}
        self.doc_lengths  = {}   # doc_id → token count
        self.total_docs   = 0

    def build(self, chunks, use_lemmatization=True):
        """Build index from list of chunk dicts."""
        self.index       = defaultdict(lambda: defaultdict(list))
        self.documents   = {}
        self.doc_lengths = {}

        for idx, chunk in enumerate(chunks):
            doc_id   = str(idx)
            text     = chunk.get("chunk_text", chunk.get("text", ""))
            metadata = chunk.get("metadata", {})

            tokens = tokenize(text, use_lemmatization)

            self.documents[doc_id]   = {"text": text, "metadata": metadata}
            self.doc_lengths[doc_id] = len(tokens)

            for pos, token in enumerate(tokens):
                self.index[token][doc_id].append(pos)

        self.total_docs = len(self.documents)
        logger.info("Index built: %d terms, %d documents",
                    len(self.index), self.total_docs)

    def _tf(self, term, doc_id):
        """Term Frequency = occurrences / total tokens in doc."""
        count = len(self.index[term].get(doc_id, []))
        length = self.doc_lengths.get(doc_id, 1)
        return count / length if length > 0 else 0

    def _idf(self, term):
        """Inverse Document Frequency = log(N / df)."""
        df = len(self.index.get(term, {}))
        if df == 0:
            return 0
        return math.log(self.total_docs / df)

    def search(self, query, top_k=5, use_lemmatization=True, remove_stop_words=True):
        """
        Search the index for a query.
        Returns top_k results sorted by TF-IDF score with explanations.
        """
        query_tokens = tokenize(
            query,
            use_lemmatization=use_lemmatization,
            remove_stop_words=remove_stop_words,
        )
        if not query_tokens:
            return []

        scores        = defaultdict(float)
        matched_terms = defaultdict(set)

        for token in query_tokens:
            if token not in self.index:
                continue
            idf = self._idf(token)
            for doc_id in self.index[token]:
                tf = self._tf(token, doc_id)
                scores[doc_id]        += tf * idf
                matched_terms[doc_id].add(token)

        if not scores:
            return []

        # Sort by score descending
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for doc_id, score in ranked[:top_k]:
            doc  = self.documents[doc_id]
            meta = doc["metadata"]
            score_breakdown = []
            for term in query_tokens:
                if doc_id in self.index.get(term, {}):
                    tf = self._tf(term, doc_id)
                    idf = self._idf(term)
                    score_breakdown.append({
                        "term": term,
                        "tf": round(tf, 6),
                        "idf": round(idf, 6),
                        "frequency": len(self.index[term].get(doc_id, [])),
                        "contribution": round(tf * idf, 6),
                    })
            score_breakdown = sorted(
                score_breakdown, key=lambda x: x["contribution"], reverse=True
            )
            results.append({
                "text":          doc["text"],
                "metadata":      meta,
                "score":         round(score, 4),
                "matched_terms": list(matched_terms[doc_id]),
                "query_tokens":  query_tokens,
                "doc_id":        doc_id,
                "score_breakdown": score_breakdown,
                "ranking_reason": (
                    "Higher rank due to stronger TF-IDF contribution and multiple matched terms."
                    if len(score_breakdown) > 1
                    else "Ranked by a single strong query term match."
                ),
            })

        return results

    def index_stats(self):
        """Return basic index statistics."""
        return {
            "total_terms":     len(self.index),
            "total_documents": self.total_docs,
            "avg_doc_length":  round(
                sum(self.doc_lengths.values()) / max(self.total_docs, 1), 1
            ),
        }


# Global index instance
_index = InvertedIndex()

def build_index(chunks, use_lemmatization=True):
    """Build the global inverted index from chunks."""
    _index.build(chunks, use_lemmatization)
    return _index

def keyword_search(query, top_k=5, use_lemmatization=True, remove_stop_words=True):
    """Run keyword search on the global index."""
    return _index.search(
        query,
        top_k=top_k,
        use_lemmatization=use_lemmatization,
        remove_stop_words=remove_stop_words,
    )

def get_index_stats():
    return _index.index_stats()

def get_index():
    return _index


def get_sample_inverted_index(limit=20):
    """Return a small sample of term -> document IDs mapping."""
    terms = sorted(_index.index.keys())[:limit]
    sample = []
    for term in terms:
        docs = _index.index[term]
        sample.append({
            "term": term,
            "document_ids": sorted(list(docs.keys())),
            "document_frequency": len(docs),
        })
    return sample