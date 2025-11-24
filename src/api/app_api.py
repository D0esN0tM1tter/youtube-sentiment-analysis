from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]  # project root
MODELS_DIR = BASE_DIR / "models"

# Modèles Pydantic
class Comment(BaseModel):
    text: str

class BatchRequest(BaseModel):
    comments: List[str]

class SentimentResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    label: int

class BatchResponse(BaseModel):
    results: List[SentimentResult]
    statistics: dict

# Initialiser FastAPI
app = FastAPI(title="YouTube Sentiment Analyzer API")

# Configurer CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Charger le modèle au démarrage
model = None
vectorizer = None

@app.on_event("startup")
async def load_model():
    global model, vectorizer
    try:
        model = joblib.load(MODELS_DIR / 'sentiment_model.joblib')
        vectorizer = joblib.load(MODELS_DIR / 'vectorizer.joblib')
        print("Modèle chargé avec succès")
    except Exception as e:
        print(f"Erreur lors du chargement du modèle: {e}")

@app.get("/health")
async def health_check():
    """Vérifie l'état de l'API"""
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": True,
        "version": "1.0.0"
    }

@app.post("/predict_batch", response_model=BatchResponse)
async def predict_batch(request: BatchRequest):
    """Analyse un batch de commentaires"""
    
    if not request.comments:
        raise HTTPException(status_code=400, detail="No comments provided")
    
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Vectoriser
        X = vectorizer.transform(request.comments)
        
        # Prédire
        predictions = model.predict(X)
        probas = model.predict_proba(X)
        
        # Mapper les labels
        sentiment_map = {-1: "Négatif", 0: "Neutre", 1: "Positif"}
        
        # Créer les résultats
        results = []
        for text, pred, proba in zip(request.comments, predictions, probas):
            results.append(SentimentResult(
                text=text[:100],  # Limiter la longueur
                sentiment=sentiment_map[pred],
                confidence=float(np.max(proba)),
                label=int(pred)
            ))
        
        # Calculer les statistiques
        unique, counts = np.unique(predictions, return_counts=True)
        total = len(predictions)
        
        statistics = {
            "total": total,
            "positive": int(counts[unique == 1][0]) if 1 in unique else 0,
            "neutral": int(counts[unique == 0][0]) if 0 in unique else 0,
            "negative": int(counts[unique == -1][0]) if -1 in unique else 0,
            "positive_percent": round((counts[unique == 1][0] / total * 100) if 1 in unique else 0, 2),
            "neutral_percent": round((counts[unique == 0][0] / total * 100) if 0 in unique else 0, 2),
            "negative_percent": round((counts[unique == -1][0] / total * 100) if -1 in unique else 0, 2)
        }
        
        return BatchResponse(results=results, statistics=statistics)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)