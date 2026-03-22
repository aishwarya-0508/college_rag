import logging
logger = logging.getLogger(__name__)

def prefer_latest(chunks):
    from collections import defaultdict
    groups = defaultdict(list)
    for chunk in chunks:
        groups[chunk["metadata"].get("document_name", "unknown")].append(chunk)
    result = []
    for name, group in groups.items():
        def safe_year(c):
            try:
                return int(c["metadata"].get("year", 0) or 0)
            except:
                return 0
        best_year = max(safe_year(c) for c in group)
        result.extend([c for c in group if safe_year(c) == best_year])
    return result

def flag_conflicts(chunks):
    from collections import defaultdict
    ver_map = defaultdict(set)
    for chunk in chunks:
        ver_map[chunk["metadata"].get("document_name", "")].add(
            chunk["metadata"].get("version", "1.0"))
    for chunk in chunks:
        name = chunk["metadata"].get("document_name", "")
        chunk["metadata"]["conflict"] = len(ver_map[name]) > 1
    return chunks
