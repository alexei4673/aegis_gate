"""
Алгоритм Ахо-Корасик (Aho-Corasick) для поиска множества подстрок в тексте.

Анализ сложности:
- Время построения автомата (Бор + BFS): O(M * |Sigma|), где M - суммарная длина всех ключевых слов,
  |Sigma| - мощность алфавита.
- Время поиска в тексте: O(N + K), где N - длина текста, K - общее количество найденных совпадений.
- Память: O(M * |Sigma|) для хранения узлов бора и таблицы переходов.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple


class AhoCorasickNode:
    """Узел префиксного дерева (бора) автомата Ахо-Корасик."""

    def __init__(self, char: str = "", depth: int = 0):
        self.char: str = char
        self.depth: int = depth
        # Переходы по символам (рёбра бора)
        self.children: Dict[str, "AhoCorasickNode"] = {}
        # Суффиксная ссылка (fail link)
        self.fail_link: Optional["AhoCorasickNode"] = None
        # Выходная ссылка (dictionary link / output link)
        self.output_link: Optional["AhoCorasickNode"] = None
        # Список ключевых слов, заканчивающихся в этом узле
        self.output: List[str] = []


class AhoCorasick:
    """
    Классическая реализация детерминированного строкового автомата Ахо-Корасик.
    Используется для точного и сверхбыстрого выявления известных сигнатур атак.
    """

    def __init__(self):
        self.root: AhoCorasickNode = AhoCorasickNode()
        self._is_built: bool = False

    def add_pattern(self, pattern: str) -> None:
        """
        Добавление паттерна в префиксное дерево (Trie).
        Временная сложность: O(|pattern|)
        """
        pattern = pattern.strip().lower()
        if not pattern:
            return

        current = self.root
        for char in pattern:
            if char not in current.children:
                current.children[char] = AhoCorasickNode(char=char, depth=current.depth + 1)
            current = current.children[char]

        current.output.append(pattern)
        self._is_built = False

    def build(self) -> None:
        """
        Построение суффиксных (fail) и выходных (output) ссылок через поиск в ширину (BFS).
        Временная сложность: O(M * |Sigma|)
        """
        queue: deque[AhoCorasickNode] = deque()

        # Инициализация первого уровня: дети корня ссылаются на сам корень
        for char, child in self.root.children.items():
            child.fail_link = self.root
            queue.append(child)

        # BFS по остальным уровням дерева
        while queue:
            current = queue.popleft()

            for char, child in current.children.items():
                queue.append(child)

                # Поиск суффиксной ссылки для child:
                # Поднимаемся по fail-ссылкам родителя (current), пока не найдем переход по символу char
                fallback = current.fail_link
                while fallback is not None and char not in fallback.children:
                    fallback = fallback.fail_link

                if fallback is not None and char in fallback.children:
                    child.fail_link = fallback.children[char]
                else:
                    child.fail_link = self.root

                # Построение выходной ссылки (output link) для поиска вложенных паттернов
                if child.fail_link.output:
                    child.output_link = child.fail_link
                else:
                    child.output_link = child.fail_link.output_link

        self._is_built = True

    def search(self, text: str) -> List[Tuple[int, str]]:
        """
        Поиск всех вхождений всех добавленных паттернов в тексте за один проход.
        Временная сложность: O(N + K)
        
        Возвращает:
            Список кортежей (позиция_окончания, найденный_паттерн)
        """
        if not self._is_built:
            self.build()

        results: List[Tuple[int, str]] = []
        text_lower = text.lower()
        current = self.root

        for idx, char in enumerate(text_lower):
            # Если из текущего состояния нет перехода по char, идем по fail-ссылкам
            while current is not self.root and char not in current.children:
                current = current.fail_link

            # Если переход есть, переходим в следующий узел
            if char in current.children:
                current = current.children[char]
            else:
                current = self.root

            # Проверяем, завершаются ли паттерны в текущем узле
            for match in current.output:
                results.append((idx, match))

            # Проверяем вложенные паттерны через output_link
            dict_link = current.output_link
            while dict_link is not None:
                for match in dict_link.output:
                    results.append((idx, match))
                dict_link = dict_link.output_link

        return results

    def contains_any(self, text: str) -> Tuple[bool, Optional[str]]:
        """
        Быстрая проверка: содержит ли текст хотя бы один запрещенный паттерн.
        Останавливает поиск при первом же совпадении (ранний выход для минимального latency).
        """
        if not self._is_built:
            self.build()

        text_lower = text.lower()
        current = self.root

        for idx, char in enumerate(text_lower):
            while current is not self.root and char not in current.children:
                current = current.fail_link

            if char in current.children:
                current = current.children[char]
            else:
                current = self.root

            if current.output:
                return True, current.output[0]

            if current.output_link is not None and current.output_link.output:
                return True, current.output_link.output[0]

        return False, None
