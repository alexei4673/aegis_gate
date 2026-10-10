import json
import time
import ahocorasick
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI(title="AegisGate AI Guardrail")

# 1. Загрузка базы атак
with open("jailbreaks.json", "r", encoding="utf-8") as f:
    jailbreak_data = json.load(f)

# 2. Инициализация автомата Ахо-Корасик
AHO_AUTOMATON = ahocorasick.Automaton()
for index, word in enumerate(jailbreak_data["keywords"]):
    AHO_AUTOMATON.add_word(word.lower(), (index, word))
AHO_AUTOMATON.make_automaton()

# 3. Инициализация векторной модели и предрасчет векторов атак
# Используем маленькую и очень быструю модель (всего 80 МБ)
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
ATTACK_PHRASES = jailbreak_data["phrases"]
ATTACK_EMBEDDINGS = EMBED_MODEL.encode(ATTACK_PHRASES, normalize_embeddings=True)

# Схема входящего JSON-запроса (совместимо со стандартом OpenAI)
class PromptRequest(BaseModel):
    prompt: str

def check_aho_corasick(text: str):
    """Поиск точных ключевых слов-взломщиков за O(N + M)"""
    text_lower = text.lower()
    for end_index, (insert_order, original_value) in AHO_AUTOMATON.iter(text_lower):
        return True, original_value
    return False, None

def check_cosine_similarity(text: str, threshold: float = 0.75):
    """Векторная проверка семантического смысла атаки"""
    input_embedding = EMBED_MODEL.encode([text], normalize_embeddings=True)[0]
    # Скалярное произведение нормализованных векторов = Cosine Similarity
    similarities = np.dot(ATTACK_EMBEDDINGS, input_embedding)
    max_sim_index = np.argmax(similarities)
    max_sim_score = float(similarities[max_sim_index])
    
    if max_sim_score >= threshold:
        return True, ATTACK_PHRASES[max_sim_index], max_sim_score
    return False, None, max_sim_score

@app.post("/v1/guard")
async def filter_prompt(request: PromptRequest):
    start_time = time.time()
    user_prompt = request.prompt

    # Слой 1: Быстрая сигнатурная проверка (Ахо-Корасик)
    aho_detected, matched_keyword = check_aho_corasick(user_prompt)
    if aho_detected:
        latency = (time.time() - start_time) * 1000
        raise HTTPException(
            status_code=400,
            detail={
                "status": "BLOCKED",
                "reason": f"Exact keyword attack detected: '{matched_keyword}'",
                "method": "Aho-Corasick",
                "latency_ms": round(latency, 2)
            }
        )

    # Слой 2: Семантическая векторная проверка (Cosine Similarity)
    cosine_detected, matched_phrase, score = check_cosine_similarity(user_prompt)
    if cosine_detected:
        latency = (time.time() - start_time) * 1000
        raise HTTPException(
            status_code=400,
            detail={
                "status": "BLOCKED",
                "reason": f"Semantic attack detected (Similarity: {round(score, 2)})",
                "matched_attack_pattern": matched_phrase,
                "method": "Cosine Similarity",
                "latency_ms": round(latency, 2)
            }
        )

    latency = (time.time() - start_time) * 1000
    return {
        "status": "CLEAN",
        "action": "PASSED_TO_LLM",
        "latency_ms": round(latency, 2),
        "prompt": user_prompt
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)