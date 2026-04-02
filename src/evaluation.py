import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from src.keyword_search import keyword_search

logger = logging.getLogger(__name__)

# ── Default labeled queries ───────────────
DEFAULT_EVAL_QUERIES = [
    {
        "query": "minimum attendance percentage semester exams",
        "relevant_docs": ["Student_Handbook_2025.txt"],
        "description": "Attendance policy query",
    },
    {
        "query": "scholarship second year GPA merit",
        "relevant_docs": ["Scholarship_Notice_2025.txt"],
        "description": "Scholarship eligibility query",
    },
    {
        "query": "placement backlog eligibility campus",
        "relevant_docs": ["Placement_Policy_2025.txt"],
        "description": "Placement policy query",
    },
    {
        "query": "library fine late return book",
        "relevant_docs": ["Student_Handbook_2025.txt", "Library_Rules_2025.txt"],
        "description": "Library fine query",
    },
    {
        "query": "semester start date academic calendar",
        "relevant_docs": ["Academic_Calendar_2025.txt"],
        "description": "Academic calendar query",
    },
]

# ✅ SINGLE CORRECT METRIC FUNCTION
def compute_metrics(retrieved_names, relevant_docs):
    retrieved_set = set(retrieved_names)
    relevant_set = set(relevant_docs)

    tp = len(retrieved_set & relevant_set)
    fp = len(retrieved_set - relevant_set)
    fn = len(relevant_set - retrieved_set)

    precision = tp / len(retrieved_set) if len(retrieved_set) > 0 else 0
    recall = tp / len(relevant_set) if len(relevant_set) > 0 else 0

    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0

    return round(precision, 3), round(recall, 3), round(f1, 3), fp, fn


def run_evaluation(eval_queries=None, top_k=5, use_lemmatization=True):
    if eval_queries is None:
        eval_queries = DEFAULT_EVAL_QUERIES

    results = []

    for item in eval_queries:
        query = item["query"]
        relevant_docs = item["relevant_docs"]
        description = item.get("description", query)

        retrieved = keyword_search(
            query,
            top_k=top_k,
            use_lemmatization=use_lemmatization,
        )

        # Extract names
        retrieved_names = [
            res["metadata"].get("document_name", "unknown")
            for res in retrieved
        ]

        # ✅ REMOVE DUPLICATES (IMPORTANT)
        retrieved_names = list(set(retrieved_names))

        # ✅ CORRECT METRICS
        p, r, f1, fp, fn = compute_metrics(retrieved_names, relevant_docs)

        results.append({
            "query": query,
            "description": description,
            "relevant_docs": relevant_docs,
            "retrieved_docs": retrieved_names,
            "precision": p,
            "recall": r,
            "f1": f1,
            "false_positives": list(set(retrieved_names) - set(relevant_docs)),
            "false_negatives": list(set(relevant_docs) - set(retrieved_names)),
            "num_retrieved": len(retrieved_names),
        })

        logger.info("Query: '%s' | P=%.3f R=%.3f F1=%.3f", query, p, r, f1)

    return results


def average_metrics(results):
    if not results:
        return {"avg_precision": 0, "avg_recall": 0, "avg_f1": 0}

    n = len(results)

    avg_precision = sum(r["precision"] for r in results) / n
    avg_recall = sum(r["recall"] for r in results) / n
    avg_f1 = sum(r["f1"] for r in results) / n

    # ✅ ENSURE VALUES ≤ 1
    return {
        "avg_precision": round(min(avg_precision, 1.0), 3),
        "avg_recall": round(min(avg_recall, 1.0), 3),
        "avg_f1": round(min(avg_f1, 1.0), 3),
    }