"""
Пакет алгоритмов курса "Анализ и проектирование алгоритмов" (АПА).
Ручная реализация структур данных и алгоритмов без использования внешних библиотек.
"""

from .aho_corasick import AhoCorasick
from .levenshtein import levenshtein_distance, fuzzy_search_keywords
from .tfidf_cosine import TfIdfCosineSimilarity

__all__ = [
    "AhoCorasick",
    "levenshtein_distance",
    "fuzzy_search_keywords",
    "TfIdfCosineSimilarity",
]
