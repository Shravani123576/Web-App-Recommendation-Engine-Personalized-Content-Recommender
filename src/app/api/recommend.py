from fastapi import APIRouter, HTTPException, Query
from typing import List, Dict, Any
from src.app.services.recommender import RecommenderService

router = APIRouter()
svc = RecommenderService()

@router.get('/recommend/user/{user_id}', response_model=Dict[str, Any])
def recommend_for_user(user_id: int, n: int = Query(5, ge=1, le=20)):
    try:
        recs = svc.recommend_for_user(user_id, n=n)
        return {'user_id': user_id, 'recommendations': recs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get('/recommend/content', response_model=Dict[str, Any])
def recommend_similar(item_id: int, n: int = Query(5, ge=1, le=20)):
    try:
        recs = svc.recommend_similar(item_id, n=n)
        return {'item_id': item_id, 'recommendations': recs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
