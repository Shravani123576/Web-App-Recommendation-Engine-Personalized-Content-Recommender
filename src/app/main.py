from fastapi import FastAPI
from src.app.api import router as api_router
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

app = FastAPI(title="Personalized Recommender API", version="0.1.0")
app.include_router(api_router, prefix='/api/v1')

@app.get('/health')
def health():
    return {'status': 'ok'}
