"""
Модуль предварительной нормализации текста (Sanitization & Normalization).
Устраняет обходы фильтров через:
- невидимые Unicode-символы (Zero-Width Spaces)
- подмену цифр и спецсимволов (leetspeak: 0->o/о, 1->i/и, 3->e/е, 4->a/а, @->a/а)
- смешение латиницы и кириллицы (гомоглифы: латинская 'o' внутри русского слова)
"""

import re

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_CYRILLIC_RE = re.compile(r"[а-яё]", re.IGNORECASE)

_LATIN_TO_CYRILLIC = str.maketrans({
    "a": "а", "b": "в", "c": "с", "e": "е", "h": "н",
    "k": "к", "m": "м", "o": "о", "p": "р", "t": "т",
    "x": "х", "y": "у",
    "0": "о", "1": "и", "3": "з", "4": "а", "6": "б", "@": "а",
})

_LEET_TO_LATIN = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
    "7": "t", "@": "a", "$": "s",
})


def normalize_text(text: str) -> str:
    """
    Приводит текст к каноническому виду для устойчивой работы всех слоёв защиты.
    Сложность: O(N), где N - длина текста.
    """
    cleaned = _ZERO_WIDTH_RE.sub("", text).lower()
    words = cleaned.split()
    normalized_words = []

    for word in words:
        if _CYRILLIC_RE.search(word):
            normalized_words.append(word.translate(_LATIN_TO_CYRILLIC))
        else:
            normalized_words.append(word.translate(_LEET_TO_LATIN))

    return " ".join(normalized_words)
