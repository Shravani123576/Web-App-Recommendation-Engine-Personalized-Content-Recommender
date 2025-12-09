Usage:
1. pip install -r requirements.txt
2. python scripts/train.py
3. uvicorn src.app.main:app --reload --port 8000
4. GET /api/v1/recommend/user/{user_id}?n=3
5. GET /api/v1/recommend/content?item_id=3&n=3
