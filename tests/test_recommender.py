import os, joblib, pytest
from scripts.train import *
from src.app.services.recommender import RecommenderService
from pathlib import Path

def test_training_and_loading(tmp_path):
    # run training
    from subprocess import run
    run(['python', 'scripts/train.py'], check=True)
    svc = RecommenderService()
    sims = svc.recommend_similar(1, n=2)
    assert isinstance(sims, list)
    recs = svc.recommend_for_user(1, n=3)
    assert isinstance(recs, list)
