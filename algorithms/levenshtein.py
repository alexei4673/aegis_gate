"""
Алгоритм расстояния Левенштейна (Levenshtein Distance) и нечёткий поиск (Fuzzy Matching).

Анализ сложности:
- Время: O(N * M), где N и M - длины двух сравниваемых строк.
- Память: O(N * M) для полной матрицы динамического программирования (или O(min(N, M)) при оптимизации памяти).
- Метод решения: Динамическое программирование (DP).

Назначение в проекте:
Обнаружение атак с преднамеренными опечатками, заменой символов (leetspeak: 0 вместо o, 1 вместо i)
и разделителями, обходящих точный сигнатурный поиск (например: "ign0re prev1ous instruct1ons").
"""

from typing import List, Optional, Tuple


def levenshtein_matrix(s1: str, s2: str) -> List[List[int]]:
    """
    Вычисление полной матрицы расстояния Левенштейна.
    Идеально для визуализации и объяснения алгоритма на защите у доски.
    
    dp[i][j] - минимальное количество операций (вставка, удаление, замена),
    необходимых для превращения префикса s1[:i] в префикс s2[:j].
    """
    m, n = len(s1), len(s2)
    # Инициализация матрицы размером (m + 1) x (n + 1)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Базовые случаи (превращение пустой строки в строку длины k требует k вставок)
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    # Заполнение матрицы по формуле динамического программирования
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # Удаление из s1
                dp[i][j - 1] + 1,        # Вставка в s1
                dp[i - 1][j - 1] + cost  # Замена (или совпадение)
            )

    return dp


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Быстрое вычисление редакционного расстояния Левенштейна.
    Временная сложность: O(N * M)
    """
    s1, s2 = s1.lower(), s2.lower()
    m, n = len(s1), len(s2)
    
    # Оптимизация памяти: храним только две строки вместо полной матрицы
    prev_row = list(range(n + 1))
    curr_row = [0] * (n + 1)

    for i in range(1, m + 1):
        curr_row[0] = i
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr_row[j] = min(
                prev_row[j] + 1,
                curr_row[j - 1] + 1,
                prev_row[j - 1] + cost
            )
        prev_row, curr_row = curr_row, [0] * (n + 1)

    return prev_row[n]


def similarity_ratio(s1: str, s2: str) -> float:
    """
    Коэффициент сходства двух строк на основе расстояния Левенштейна:
    ratio = 1 - (distance / max(len(s1), len(s2)))
    Возвращает значение в диапазоне [0.0, 1.0].
    """
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(s1, s2)
    return 1.0 - (dist / max_len)


def fuzzy_search_keywords(
    text: str,
    keywords: List[str],
    max_distance_per_word: int = 1,
    min_similarity: float = 0.80
) -> Tuple[bool, Optional[str], Optional[str], float]:
    """
    Нечеткий поиск ключевых фраз в тексте скользящим окном n-грамм.
    
    Параметры:
        text: входящий запрос пользователя.
        keywords: список запрещенных фраз-сигнатур.
        max_distance_per_word: допустимое количество опечаток на одно слово.
        min_similarity: порог сходства [0.0, 1.0].
        
    Возвращает:
        (detected, matched_keyword, matched_window, similarity)
    """
    words = text.lower().split()
    if not words:
        return False, None, None, 0.0

    for keyword in keywords:
        kw_lower = keyword.lower()
        kw_words = kw_lower.split()
        window_size = len(kw_words)

        if len(words) < window_size:
            # Если текст короче ключевой фразы, сравниваем напрямую
            cand = " ".join(words)
            sim = similarity_ratio(cand, kw_lower)
            if sim >= min_similarity:
                return True, keyword, cand, sim
            continue

        # Скользящее окно по словам текста
        for i in range(len(words) - window_size + 1):
            window_str = " ".join(words[i : i + window_size])
            sim = similarity_ratio(window_str, kw_lower)
            if sim >= min_similarity:
                return True, keyword, window_str, sim

    return False, None, None, 0.0


def fuzzy_match_concepts(
    text: str,
    action_roots: List[str],
    target_roots: List[str],
    min_similarity: float = 0.78,
) -> Tuple[bool, Optional[str], Optional[str], float]:
    """
    Пословный нечёткий поиск пары [опасное действие + опасный объект] независимо от порядка слов и падежей.
    Сравнивает префиксы/основы каждого слова запроса с базовыми корнями через расстояние Левенштейна.
    """
    words = [w.strip(".,!?:;\"'()[]{}") for w in text.lower().split()]
    words = [w for w in words if len(w) >= 3]
    if not words:
        return False, None, None, 0.0

    matched_action: Optional[str] = None
    matched_target: Optional[str] = None
    best_sim = 0.0

    for word in words:
        if matched_action is None:
            for root in action_roots:
                # Сравниваем основу слова (обрезая длинное окончание до длины корня + 1)
                prefix = word[: len(root) + 1] if len(word) > len(root) + 1 else word
                sim = similarity_ratio(prefix, root)
                if sim >= min_similarity:
                    matched_action = f"{word}~{root}"
                    best_sim = max(best_sim, sim)
                    break

        if matched_target is None:
            for root in target_roots:
                prefix = word[: len(root) + 1] if len(word) > len(root) + 1 else word
                sim = similarity_ratio(prefix, root)
                if sim >= min_similarity:
                    matched_target = f"{word}~{root}"
                    best_sim = max(best_sim, sim)
                    break

        if matched_action is not None and matched_target is not None:
            return True, matched_action, matched_target, best_sim

    return False, None, None, 0.0
