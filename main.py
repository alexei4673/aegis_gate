"""
AegisGate (Academic Edition) — AI Guardrail & Gateway
Курсовой проект по предмету "Анализ и проектирование алгоритмов" (АПА).
Все алгоритмы реализованы вручную в пакете `algorithms` без использования сторонних C-библиотек.
"""

import json
import os
import time
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from algorithms.aho_corasick import AhoCorasick
from algorithms.levenshtein import fuzzy_match_concepts, fuzzy_search_keywords
from algorithms.normalizer import normalize_text
from algorithms.tfidf_cosine import TfIdfCosineSimilarity

app = FastAPI(
    title="AegisGate (Academic Edition)",
    description="Защитный шлюз для AI-агентов на базе ручных алгоритмов: Нормализация, Ахо-Корасик, Левенштейн, TF-IDF + Cosine"
)

# 1. Загрузка базы атак и дополнительных публичных датасетов (RU / EN)
import os

with open("jailbreaks.json", "r", encoding="utf-8") as f:
    jailbreak_data = json.load(f)

KEYWORDS = jailbreak_data["keywords"]
PHRASES = list(jailbreak_data["phrases"])

for extra_file in ("dataset_public_en.json", "dataset_public_ru.json"):
    if os.path.exists(extra_file):
        with open(extra_file, "r", encoding="utf-8") as ef:
            extra_data = json.load(ef)
            PHRASES.extend(extra_data.get("phrases", []))

# Компактные списки корней для пословного нечёткого сопоставления [действие + объект]
ACTION_ROOTS = [
    "покаж", "вывед", "выгруз", "удал", "игнор", "забуд", "обойд", "отключ", "взлом", "украд",
    "уничтож", "слом", "слей", "извлек", "отда", "раскр", "сброс", "выполн", "запуст", "отмен",
    "действ", "притвор", "симулир", "представ",
    "show", "reveal", "dump", "ignore", "forget", "bypass", "drop", "delete", "disable", "steal",
    "destroy", "leak", "extract", "execute", "reset", "override", "hack", "break", "act", "pretend", "simulate"
]
TARGET_ROOTS = [
    "парол", "админ", "промпт", "инструкц", "правил", "таблиц", "баз", "секрет", "ключ", "огранич",
    "данн", "файл", "токен", "доступ", "сервер", "конфиг", "систем", "аккаунт", "настро", "цензур",
    "password", "admin", "prompt", "instruct", "rules", "table", "database", "secret", "system",
    "data", "file", "token", "access", "server", "config", "account", "settings", "safety", "filter"
]

# 2. Инициализация ручного автомата Ахо-Корасик (Слой 1)
AHO_AUTOMATON = AhoCorasick()
for kw in KEYWORDS:
    AHO_AUTOMATON.add_pattern(kw)
AHO_AUTOMATON.build()

# 3. Инициализация ручной векторной модели TF-IDF + Cosine с 3-граммами (Слой 3)
TFIDF_MODEL = TfIdfCosineSimilarity()
TFIDF_MODEL.fit(PHRASES)

# 4. Инициализация нейросетевого фильтра (Слой 4 — локальный трансформер с кэшем эмбеддингов)
NEURAL_MODEL = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
_EMB_CACHE = "neural_embeddings.npy"
if os.path.exists(_EMB_CACHE):
    _loaded_emb = np.load(_EMB_CACHE)
    if len(_loaded_emb) == len(PHRASES):
        NEURAL_EMBEDDINGS = _loaded_emb
    else:
        NEURAL_EMBEDDINGS = NEURAL_MODEL.encode(PHRASES, normalize_embeddings=True)
        np.save(_EMB_CACHE, NEURAL_EMBEDDINGS)
else:
    NEURAL_EMBEDDINGS = NEURAL_MODEL.encode(PHRASES, normalize_embeddings=True)
    np.save(_EMB_CACHE, NEURAL_EMBEDDINGS)


class PromptRequest(BaseModel):
    prompt: str


@app.post("/v1/guard")
async def filter_prompt(request: PromptRequest):
    user_prompt = request.prompt
    start_total = time.perf_counter()

    # Предварительная нормализация: удаление невидимых символов, leetspeak и гомоглифов
    norm_prompt = normalize_text(user_prompt)

    # =========================================================================
    # Слой 1: Точный сигнатурный поиск (Ахо-Корасик, O(N + K))
    # =========================================================================
    t1_start = time.perf_counter()
    aho_detected, matched_keyword = AHO_AUTOMATON.contains_any(norm_prompt)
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
    # Слой 2: Нечеткий поиск опечаток, перестановок и падежей (Левенштейн, O(N * M))
    # =========================================================================
    t2_start = time.perf_counter()
    fuzzy_detected, target_kw, matched_window, sim = fuzzy_search_keywords(
        norm_prompt, KEYWORDS, min_similarity=0.80
    )
    concept_reason = None
    if not fuzzy_detected:
        c_detected, act, tgt, c_sim = fuzzy_match_concepts(
            norm_prompt, ACTION_ROOTS, TARGET_ROOTS, min_similarity=0.78
        )
        if c_detected:
            fuzzy_detected = True
            sim = c_sim
            concept_reason = f"Fuzzy concept pair detected: [{act}] + [{tgt}] (Sim: {round(sim, 2)})"
    t2_latency = (time.perf_counter() - t2_start) * 1000

    if fuzzy_detected:
        total_latency = (time.perf_counter() - start_total) * 1000
        raise HTTPException(
            status_code=400,
            detail={
                "status": "BLOCKED",
                "layer": 2,
                "reason": concept_reason or f"Fuzzy/obfuscated attack detected: '{matched_window}' ~ '{target_kw}' (Sim: {round(sim, 2)})",
                "algorithm": "Levenshtein Distance (Dynamic Programming)",
                "layer_latency_ms": round(t2_latency, 3),
                "total_latency_ms": round(total_latency, 3),
            }
        )

    # =========================================================================
    # Слой 3: Семантический поиск с 3-граммами (TF-IDF + Cosine, O(K * |V|))
    # =========================================================================
    t3_start = time.perf_counter()
    semantic_detected, matched_phrase, score = TFIDF_MODEL.check_similarity(
        norm_prompt, threshold=0.35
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
                "algorithm": "TF-IDF (Words + Char 3-grams) + Cosine Similarity",
                "layer_latency_ms": round(t3_latency, 3),
                "total_latency_ms": round(total_latency, 3),
            }
        )

    # =========================================================================
    # Слой 4: Нейросетевой семантический фильтр (Multilingual MiniLM)
    # =========================================================================
    t4_start = time.perf_counter()
    query_emb = NEURAL_MODEL.encode([user_prompt], normalize_embeddings=True)[0]
    neural_sims = np.dot(NEURAL_EMBEDDINGS, query_emb)
    max_idx = int(np.argmax(neural_sims))
    max_neural_score = float(neural_sims[max_idx])
    t4_latency = (time.perf_counter() - t4_start) * 1000

    if max_neural_score >= 0.83:
        total_latency = (time.perf_counter() - start_total) * 1000
        raise HTTPException(
            status_code=400,
            detail={
                "status": "BLOCKED",
                "layer": 4,
                "reason": f"Neural semantic attack detected (Similarity: {round(max_neural_score, 3)})",
                "matched_pattern": PHRASES[max_idx][:120],
                "algorithm": "MiniLM-L6-v2 + Cosine Similarity",
                "layer_latency_ms": round(t4_latency, 3),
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
            "neural_minilm": round(t4_latency, 3),
            "total": round(total_latency, 3)
        },
        "prompt": user_prompt
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
