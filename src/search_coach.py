import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from src.keyword_search import tokenize

logger = logging.getLogger(__name__)

# ── Query rewrite suggestions by topic ────
TOPIC_REWRITES = {
    "attendance": [
        "minimum attendance percentage semester",
        "attendance shortage detention policy",
        "medical leave attendance exemption",
    ],
    "exam": [
        "examination rules regulations malpractice",
        "end semester exam passing marks",
        "supplementary exam eligibility fee",
    ],
    "fee": [
        "tuition fee payment deadline structure",
        "hostel fee semester charges",
        "fine late fee payment penalty",
    ],
    "scholarship": [
        "merit scholarship eligibility GPA",
        "need based scholarship income certificate",
        "second year scholarship backlog criteria",
    ],
    "placement": [
        "placement eligibility CGPA backlog",
        "campus placement policy criteria",
        "backlog student placement eligibility",
    ],
    "library": [
        "library fine late return book",
        "library borrowing rules loan period",
        "library membership borrow limit",
    ],
    "hostel": [
        "hostel curfew rules regulations",
        "hostel fee room charges semester",
        "hostel guest ragging policy",
    ],
}

# ── Clarifying questions by topic ─────────
CLARIFYING_QUESTIONS = {
    "attendance":  "Are you asking about attendance for theory, practical, or both?",
    "exam":        "Are you asking about mid-term, end-semester, or supplementary exams?",
    "fee":         "Are you asking about tuition fee, hostel fee, or fine/penalty?",
    "scholarship": "Are you asking about merit, need-based, or sports scholarship?",
    "placement":   "Are you asking about eligibility criteria or the placement process?",
    "library":     "Are you asking about fine amount, borrowing limit, or timings?",
    "hostel":      "Are you asking about hostel rules, fees, or room allocation?",
}

# ── Topic keywords for detection ──────────
TOPIC_KEYWORDS = {
    "attendance": ["attendance", "attend", "absent", "present", "shortage", "detain"],
    "exam":       ["exam", "examination", "test", "marks", "pass", "fail", "malpractice", "supplementary"],
    "fee":        ["fee", "fees", "fine", "payment", "charges", "tuition", "penalty"],
    "scholarship": ["scholarship", "award", "merit", "stipend", "financial", "aid"],
    "placement":  ["placement", "job", "company", "backlog", "eligible", "campus", "drive"],
    "library":    ["library", "book", "borrow", "return", "loan", "late", "fine"],
    "hostel":     ["hostel", "room", "curfew", "warden", "accommodation", "mess"],
}


def detect_topic(query):
    """Detect the most likely topic of a query."""
    tokens = tokenize(query.lower(), use_lemmatization=False)
    scores = {}
    for topic, keywords in TOPIC_KEYWORDS.items():
        scores[topic] = sum(1 for t in tokens if any(k in t for k in keywords))
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


def is_weak_result(results, threshold=2):
    """Check if results are too few or scores too low."""
    if not results:
        return True
    if len(results) < threshold:
        return True
    if results[0]["score"] < 0.001:
        return True
    return False


class SearchCoach:
    """
    Agentic Search Coach.

    Observes retrieval results → decides action:
      - If results are strong   → confirm and explain
      - If results are weak     → suggest query rewrites
      - If query is too short   → ask clarifying question
      - If topic detected       → suggest topic filters
    """

    def __init__(self):
        self.query_history = []

    def observe_and_advise(self, query, results):
        """
        Main agent loop.
        Returns a dict with:
            status       : "strong" | "weak" | "empty"
            message      : coach message to display
            rewrites     : list of suggested query rewrites
            clarification: clarifying question if needed
            topic        : detected topic
        """
        self.query_history.append(query)
        tokens = tokenize(query, use_lemmatization=False)
        topic  = detect_topic(query)

        advice = {
            "status":        "strong",
            "message":       "",
            "rewrites":      [],
            "clarification": "",
            "topic":         topic,
        }

        # ── Case 1: Empty query ────────────────
        if not query.strip():
            advice["status"]  = "empty"
            advice["message"] = "Please enter a search query."
            return advice

        # ── Case 2: Quantity query needs clarification ─────────
        if "how many" in query.lower():
            advice["status"]        = "weak"
            advice["message"]       = (
                "Your question asks for a count, but context may be ambiguous. "
                "Please specify course/semester or subject area."
            )
            advice["clarification"] = "Can you clarify exact scope (e.g., how many subjects in 1st year CS)?"
            advice["rewrites"]      = [
                "How many subjects are there in first-year CS?",
                "How many core subjects does my department have?",
                "How many theory and practical subjects are in this program?",
            ]
            return advice

        # ── Case 3: Very short query ───────────
        if len(tokens) <= 1:
            advice["status"]        = "weak"
            advice["message"]       = (
                f"Your query '{query}' is too short. "
                f"Try adding more specific words."
            )
            advice["clarification"] = CLARIFYING_QUESTIONS.get(
                topic, "Can you describe what you are looking for in more detail?"
            )
            if topic:
                advice["rewrites"] = TOPIC_REWRITES.get(topic, [])[:3]
            return advice

        # ── Case 3: No results ─────────────────
        if not results:
            advice["status"]  = "empty"
            advice["message"] = (
                f"No results found for '{query}'. "
                f"The documents may not contain this information, "
                f"or try different keywords."
            )
            if topic:
                advice["rewrites"]      = TOPIC_REWRITES.get(topic, [])[:3]
                advice["clarification"] = CLARIFYING_QUESTIONS.get(topic, "")
            else:
                advice["rewrites"] = self._generic_rewrites(query)
            return advice

        # ── Case 4: Weak results ───────────────
        if is_weak_result(results):
            advice["status"]  = "weak"
            advice["message"] = (
                f"Found {len(results)} result(s) but confidence is low. "
                f"Consider refining your query."
            )
            if topic:
                advice["rewrites"]      = TOPIC_REWRITES.get(topic, [])[:3]
                advice["clarification"] = CLARIFYING_QUESTIONS.get(topic, "")
            return advice

        # ── Case 5: Strong results ─────────────
        top    = results[0]
        terms  = ", ".join(top["matched_terms"][:5])
        advice["status"]  = "strong"
        advice["message"] = (
            f"Found {len(results)} result(s). "
            f"Top match from '{top['metadata'].get('document_name', 'document')}' "
            f"(score: {top['score']:.4f}). "
            f"Matched terms: {terms}."
        )
        return advice

    def _generic_rewrites(self, query):
        """Generate generic rewrites by expanding the query."""
        tokens = tokenize(query)
        rewrites = []
        if tokens:
            rewrites.append(" ".join(tokens))
            rewrites.append(f"{query} policy rules")
            rewrites.append(f"{query} college regulations")
        return rewrites[:3]

    def get_history(self):
        return self.query_history

    def clear_history(self):
        self.query_history = []


# Global coach instance
_coach = SearchCoach()

def get_coach():
    return _coach