from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from typing import List

app = FastAPI()
model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")

# ✅ PREFIJO PARA CONTEXTO EMOCIONAL
EMOTIONAL_PREFIX = "Expresión emocional: "

class TextInput(BaseModel):
    chunks: List[str]

@app.post("/embed")
def generate_embeddings(data: TextInput):
    # ✅ Agregar prefijo a cada texto ANTES de generar embedding
    chunks_with_prefix = [f"{EMOTIONAL_PREFIX}{chunk}" for chunk in data.chunks]
    
    embeddings = model.encode(
        chunks_with_prefix,  # ✅ Textos con prefijo
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32
    )
    return {"embeddings": embeddings.tolist()}

@app.get("/health")
def health_check():
    return {"status": "ok", "model": model.get_model_name()}

@app.get("/info")
def model_info():
    return {
        "model": model.get_model_name(),
        "prefix": EMOTIONAL_PREFIX,
        "normalized": True,
        "dimension": 768
    }