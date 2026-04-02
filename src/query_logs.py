import json
from datetime import datetime


_QUERY_LOGS = []


def add_log(query, results, coach_advice):
    """Store a search log in memory."""
    _QUERY_LOGS.append(
        {
            "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "query": query,
            "results": [
                {
                    "document_name": r.get("metadata", {}).get("document_name", "Unknown"),
                    "score": r.get("score", 0.0),
                    "matched_terms": r.get("matched_terms", []),
                }
                for r in results
            ],
            "coach_suggestions": coach_advice.get("rewrites", []),
            "coach_message": coach_advice.get("message", ""),
            "status": coach_advice.get("status", ""),
        }
    )


def get_logs():
    return list(_QUERY_LOGS)


def clear_logs():
    _QUERY_LOGS.clear()


def export_logs_json():
    return json.dumps(_QUERY_LOGS, indent=2)
