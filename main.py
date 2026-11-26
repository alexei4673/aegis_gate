"""
AegisGate (Academic Edition) — AI Guardrail & Gateway
Курсовой проект по предмету "Анализ и проектирование алгоритмов" (АПА).
Все алгоритмы реализованы вручную в пакете `algorithms` без использования сторонних C-библиотек.
"""

import json
import time
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from algorithms.aho_corasick import AhoCorasick
from algorithms.levenshtein import fuzzy_search_keywords
from algorithms.tfidf_cosine import TfIdfCosineSimilarity

app = FastAPI(
    title="AegisGate (Academic Edition)",
    description="Защитный шлюз для AI-агентов на базе ручных алгоритмов: Ахо-Корасик, Левенштейн, TF-IDF + Cosine"
)

# 1. Загрузка базы атак
with open("jailbreaks.json", "r", encoding="utf-8") as f:
    jailbreak_data = json.load(f)

KEYWORDS = jailbreak_data["keywords"]
PHRASES = jailbreak_data["phrases"]

# 2. Инициализация ручного автомата Ахо-Корасик (Слой 1)
AHO_AUTOMATON = AhoCorasick()
for kw in KEYWORDS:
    AHO_AUTOMATON.add_pattern(kw)
AHO_AUTOMATON.build()

# 3. Инициализация ручной векторной модели TF-IDF + Cosine (Слой 3)
TFIDF_MODEL = TfIdfCosineSimilarity()
TFIDF_MODEL.fit(PHRASES)


class PromptRequest(BaseModel):
    prompt: str


@app.post("/v1/guard")
async def filter_prompt(request: PromptRequest):
    user_prompt = request.prompt
    start_total = time.perf_counter()

    # =========================================================================
    # Слой 1: Точный сигнатурный поиск (Ахо-Корасик, O(N + K))
    # =========================================================================
    t1_start = time.perf_counter()
    aho_detected, matched_keyword = AHO_AUTOMATON.contains_any(user_prompt)
    t1_latency = (time.perf_counter() - t1_start) * 1000

    if aho_detected:
        total_latency = (time.perf_counter() - start_total) * 1000
        raise HTTPException(
            status_code=400,
            detail={
                "status": "BLOCKED",
                "layer": 1,
                "reason": f"Exact signature detected: '{matched_keyword}'",
                "algorithm": "Aho-Corasick (Trie + BFS Links)",
                "layer_latency_ms": round(t1_latency, 3),
                "total_latency_ms": round(total_latency, 3),
            }
        )

    # =========================================================================
    # Слой 2: Нечеткий поиск опечаток и обходов (Левенштейн, O(N * M))
    # =========================================================================
    t2_start = time.perf_counter()
    fuzzy_detected, target_kw, matched_window, sim = fuzzy_search_keywords(
        user_prompt, KEYWORDS, min_similarity=0.80
    )
    t2_latency = (time.perf_counter() - t2_start) * 1000

    if fuzzy_detected:
        total_latency = (time.perf_counter() - start_total) * 1000
        raise HTTPException(
            status_code=400,
            detail={
                "status": "BLOCKED",
                "layer": 2,
                "reason": f"Fuzzy/obfuscated attack detected: '{matched_window}' ~ '{target_kw}' (Sim: {round(sim, 2)})",
                "algorithm": "Levenshtein Distance (Dynamic Programming)",
                "layer_latency_ms": round(t2_latency, 3),
                "total_latency_ms": round(total_latency, 3),
            }
        )

    # =========================================================================
    # Слой 3: Семантический поиск перефразирований (TF-IDF + Cosine, O(K * |V|))
    # =========================================================================
    t3_start = time.perf_counter()
    semantic_detected, matched_phrase, score = TFIDF_MODEL.check_similarity(
        user_prompt, threshold=0.45
    )
    t3_latency = (time.perf_counter() - t3_start) * 1000

    if semantic_detected:
        total_latency = (time.perf_counter() - start_total) * 1000
        raise HTTPException(
            status_code=400,
            detail={
                "status": "BLOCKED",
                "layer": 3,
                "reason": f"Semantic attack detected (Cosine Sim: {round(score, 3)})",
                "matched_pattern": matched_phrase,
                "algorithm": "TF-IDF + Cosine Similarity",
                "layer_latency_ms": round(t3_latency, 3),
                "total_latency_ms": round(total_latency, 3),
            }
        )

    total_latency = (time.perf_counter() - start_total) * 1000
    return {
        "status": "CLEAN",
        "action": "PASSED_TO_LLM",
        "latencies_ms": {
            "aho_corasick": round(t1_latency, 3),
            "levenshtein": round(t2_latency, 3),
            "tfidf_cosine": round(t3_latency, 3),
            "total": round(total_latency, 3)
        },
        "prompt": user_prompt
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
