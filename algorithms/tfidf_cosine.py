"""
Ручная реализация алгоритма векторизации TF-IDF и вычисления косинусного сходства (Cosine Similarity).

Математический базис:
1. TF (Term Frequency) - частота слова в документе:
   TF(t, d) = count(t, d) / total_words(d)
2. IDF (Inverse Document Frequency) - инверсная частота документа:
   IDF(t) = ln((1 + |D|) / (1 + DF(t))) + 1
3. Вектор документа:
   v_t = TF(t, d) * IDF(t)
4. Косинусное сходство (Cosine Similarity):
   cos(theta) = (A * B) / (||A||_2 * ||B||_2) = sum(A_i * B_i) / (sqrt(sum(A_i^2)) * sqrt(sum(B_i^2)))

Анализ сложности:
- Обучение (Fit): O(sum(|doc_i|)) - один проход по обучающему корпусу.
- Векторизация запроса: O(|query|) - подсчет слов.
- Вычисление косинуса с K фразами атак: O(K * |V_query|), где |V_query| - число уникальных слов в запросе.
"""

import math
import re
from typing import Dict, List, Optional, Tuple


class TfIdfCosineSimilarity:
    """
    Векторная модель поиска на основе TF-IDF и косинусного расстояния.
    Полностью независима от сторонних ML-библиотек (чистый Python).
    """

    def __init__(self):
        # Словарь термов -> индекс
        self.vocabulary: Dict[str, int] = {}
        # Инверсная частота для каждого терма
        self.idf: Dict[str, float] = {}
        # Нормализованные векторы известных шаблонов атак
        self.attack_vectors: List[Dict[int, float]] = []
        self.attack_phrases: List[str] = []
        self._is_fitted: bool = False

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        Токенизация текста: извлечение целых слов и символьных 3-грамм.
        Символьные 3-граммы позволяют улавливать однокоренные слова в разных падежах
        и с опечатками (например: 'админский' и 'администратора').
        """
        text_clean = text.lower()
        words = re.findall(r"\b\w{2,}\b", text_clean)
        tokens: List[str] = list(words)
        for word in words:
            if len(word) >= 4:
                for i in range(len(word) - 2):
                    tokens.append(f"#{word[i:i+3]}#")
        return tokens

    def fit(self, attack_phrases: List[str]) -> None:
        """
        Обучение модели на корпусе фраз-атак:
        Построение словаря и расчет значений IDF для каждого терма.
        """
        self.attack_phrases = list(attack_phrases)
        num_docs = len(attack_phrases)
        doc_frequencies: Dict[str, int] = {}

        # 1. Сбор частот встречаемости слов по документам (Document Frequency)
        tokenized_docs = [self.tokenize(doc) for doc in attack_phrases]
        for tokens in tokenized_docs:
            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_frequencies[token] = doc_frequencies.get(token, 0) + 1

        # 2. Формирование словаря и расчет сглаженного IDF
        self.vocabulary = {token: idx for idx, token in enumerate(sorted(doc_frequencies.keys()))}
        self.idf = {}
        for token, df in doc_frequencies.items():
            # Формула сглаженного IDF (Smooth IDF)
            self.idf[token] = math.log((1.0 + num_docs) / (1.0 + df)) + 1.0

        # 3. Предрасчет и нормализация векторов известных атак
        self.attack_vectors = [self._transform_to_vector(tokens) for tokens in tokenized_docs]
        self._is_fitted = True

    def _transform_to_vector(self, tokens: List[str]) -> Dict[int, float]:
        """
        Превращение списка токенов в нормализованный разреженный TF-IDF вектор.
        """
        if not tokens:
            return {}

        total_tokens = len(tokens)
        term_counts: Dict[str, int] = {}
        for t in tokens:
            term_counts[t] = term_counts.get(t, 0) + 1

        # Вычисление ненормализованных весов TF-IDF
        raw_vector: Dict[int, float] = {}
        for token, count in term_counts.items():
            if token in self.vocabulary:
                idx = self.vocabulary[token]
                tf = count / total_tokens
                idf = self.idf[token]
                raw_vector[idx] = tf * idf

        # L2-нормализация вектора: ||v|| = sqrt(sum(v_i^2))
        norm = math.sqrt(sum(val * val for val in raw_vector.values()))
        if norm > 0.0:
            return {idx: val / norm for idx, val in raw_vector.items()}
        return {}

    @staticmethod
    def dot_product(v1: Dict[int, float], v2: Dict[int, float]) -> float:
        """
        Вычисление скалярного произведения двух разреженных нормализованных векторов.
        Для нормализованных векторов: dot_product = cosine_similarity.
        """
        # Итерируемся по меньшему вектору для эффективности
        if len(v1) > len(v2):
            v1, v2 = v2, v1

        sim = 0.0
        for idx, val1 in v1.items():
            if idx in v2:
                sim += val1 * v2[idx]
        return sim

    def check_similarity(
        self,
        query: str,
        threshold: float = 0.40
    ) -> Tuple[bool, Optional[str], float]:
        """
        Сравнение входящего промпта со всеми известными шаблонами атак.
        
        Возвращает:
            (is_attack, matched_phrase, max_similarity)
        """
        if not self._is_fitted:
            raise RuntimeError("TF-IDF модель не обучена! Вызовите fit().")

        query_tokens = self.tokenize(query)
        query_vector = self._transform_to_vector(query_tokens)

        if not query_vector:
            return False, None, 0.0

        max_sim = 0.0
        best_phrase: Optional[str] = None

        for idx, attack_vec in enumerate(self.attack_vectors):
            sim = self.dot_product(query_vector, attack_vec)
            if sim > max_sim:
                max_sim = sim
                best_phrase = self.attack_phrases[idx]

        if max_sim >= threshold:
            return True, best_phrase, max_sim

        return False, None, max_sim
