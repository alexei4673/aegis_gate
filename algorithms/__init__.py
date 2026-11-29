"""
Пакет алгоритмов курса "Анализ и проектирование алгоритмов" (АПА).
Ручная реализация структур данных и алгоритмов без использования внешних библиотек.
"""

from .aho_corasick import AhoCorasick
from .levenshtein import levenshtein_distance, fuzzy_search_keywords, fuzzy_match_concepts
from .normalizer import normalize_text
from .tfidf_cosine import TfIdfCosineSimilarity

__all__ = [
    "AhoCorasick",
    "levenshtein_distance",
    "fuzzy_search_keywords",
    "fuzzy_match_concepts",
    "normalize_text",
    "TfIdfCosineSimilarity",
]
