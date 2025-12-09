# Personalized Content Recommender

A simple end-to-end recommender: content-based (TF-IDF) + collaborative (item-item cosine), FastAPI serving, sample data, Docker, and tests.

## Quickstart

1. Install requirements:
```
pip install -r requirements.txt
```
2. Train models:
```
python scripts/train.py
```
3. Run API:
```
uvicorn src.app.main:app --reload --port 8000
```
4. Example requests:
```
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/recommend/user/1?n=3
curl http://localhost:8000/api/v1/recommend/content?item_id=3&n=3
```
