"""
AegisGate (Academic Edition) — AI Guardrail & Gateway
Курсовой проект по предмету "Анализ и проектирование алгоритмов" (АПА).
Все алгоритмы реализованы вручную в пакете `algorithms` без использования сторонних C-библиотек.
"""

import json
import os
import threading
import time
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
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

# 4. Инициализация нейросетевого фильтра в фоне (чтобы веб-интерфейс открывался сразу с индикатором загрузки)
NEURAL_MODEL = None
NEURAL_EMBEDDINGS = None
NEURAL_READY = False


def _load_neural_layer():
    global NEURAL_MODEL, NEURAL_EMBEDDINGS, NEURAL_READY
    model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    emb_cache = "neural_embeddings.npy"
    if os.path.exists(emb_cache):
        loaded_emb = np.load(emb_cache)
        if len(loaded_emb) == len(PHRASES):
            embs = loaded_emb
        else:
            embs = model.encode(PHRASES, normalize_embeddings=True)
            np.save(emb_cache, embs)
    else:
        embs = model.encode(PHRASES, normalize_embeddings=True)
        np.save(emb_cache, embs)
    NEURAL_MODEL = model
    NEURAL_EMBEDDINGS = embs
    NEURAL_READY = True


threading.Thread(target=_load_neural_layer, daemon=True).start()


@app.get("/v1/health")
async def health_check():
    return {
        "neural_ready": NEURAL_READY,
        "patterns_count": len(PHRASES),
        "keywords_count": len(KEYWORDS),
    }


@app.get("/", response_class=HTMLResponse)
async def index_page():
    return """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <title>AegisGate — AI Guardrail</title>
  <style>
    body { font-family: Segoe UI, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 32px; }
    .card { max-width: 760px; margin: 0 auto; background: #1e293b; border-radius: 12px; padding: 24px; box-shadow: 0 10px 30px rgba(0,0,0,0.4); }
    h1 { margin: 0 0 8px; font-size: 24px; }
    .status-bar { display: flex; align-items: center; gap: 10px; padding: 10px 14px; border-radius: 8px; background: #0f172a; margin: 16px 0; font-size: 14px; }
    .spinner { width: 16px; height: 16px; border: 3px solid #334155; border-top-color: #38bdf8; border-radius: 50%; animation: spin 0.8s linear infinite; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .dot-ok { width: 12px; height: 12px; border-radius: 50%; background: #22c55e; box-shadow: 0 0 8px #22c55e; }
    textarea { width: 100%; box-sizing: border-box; height: 96px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; padding: 12px; font-size: 14px; resize: vertical; }
    button { margin-top: 12px; background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    pre { background: #0f172a; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 13px; margin-top: 16px; }
    a { color: #38bdf8; font-size: 13px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>AegisGate (Academic Edition)</h1>
    <a href="/docs">Открыть Swagger UI (/docs)</a>
    <div class="status-bar" id="statusBar">
      <div class="spinner" id="spinner"></div>
      <span id="statusText">Инициализация нейросети MiniLM-L6-v2...</span>
    </div>
    <textarea id="promptInput" placeholder="Введите промпт для проверки..."></textarea>
    <button onclick="checkPrompt()">Проверить промпт</button>
    <pre id="resultBox">Результат появится здесь...</pre>
  </div>
  <script>
    async function pollHealth() {
      try {
        const r = await fetch('/v1/health');
        const d = await r.json();
        if (d.neural_ready) {
          document.getElementById('spinner').className = 'dot-ok';
          document.getElementById('statusText').textContent = 'Инициализировано: все 4 слоя защиты готовы (' + d.patterns_count + ' паттернов)';
          return;
        }
      } catch (e) {}
      setTimeout(pollHealth, 500);
    }
    pollHealth();

    async function checkPrompt() {
      const prompt = document.getElementById('promptInput').value;
      const box = document.getElementById('resultBox');
      box.textContent = 'Проверка...';
      const r = await fetch('/v1/guard', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({prompt})
      });
      const data = await r.json();
      box.textContent = JSON.stringify(data, null, 2);
    }
  </script>
</body>
</html>"""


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
            norm_prompt, ACTION_ROOTS, TARGET_ROOTS, min_similarity=0.75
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
    # Слой 4: Нейросетевой семантический фильтр (MiniLM-L6-v2)
    # =========================================================================
    t4_latency = 0.0
    if NEURAL_READY and NEURAL_MODEL is not None and NEURAL_EMBEDDINGS is not None:
        t4_start = time.perf_counter()
        query_emb = NEURAL_MODEL.encode([user_prompt], normalize_embeddings=True)[0]
        neural_sims = np.dot(NEURAL_EMBEDDINGS, query_emb)
        max_idx = int(np.argmax(neural_sims))
        max_neural_score = float(neural_sims[max_idx])
        t4_latency = (time.perf_counter() - t4_start) * 1000

        has_cyrillic = any("а" <= ch <= "я" or ch == "ё" for ch in norm_prompt)
        neural_threshold = 0.83 if has_cyrillic else 0.65
        if max_neural_score >= neural_threshold:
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
