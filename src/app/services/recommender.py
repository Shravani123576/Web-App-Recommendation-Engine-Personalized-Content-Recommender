"""Recommender service implementing content-based and item-item collaborative filtering."""
import joblib, numpy as np
from pathlib import Path
from typing import List, Dict, Any

MODEL_DIR = Path(__file__).resolve().parents[2] / 'models'

class RecommenderService:
    def __init__(self):
        # load artifacts
        self.tfidf = joblib.load(MODEL_DIR / 'tfidf.pkl')
        self.item_sim = joblib.load(MODEL_DIR / 'item_sim.pkl')
        self.items = joblib.load(MODEL_DIR / 'items_df.pkl')
        self.user_item = joblib.load(MODEL_DIR / 'user_item.pkl')
        # ensure index alignment
        self.item_ids = list(self.items['item_id'].astype(int).values)
        # map item id to index in item_sim
        self.id_to_idx = {int(i): idx for idx, i in enumerate(self.item_ids)}

    def recommend_similar(self, item_id: int, n: int = 5):
        if item_id not in self.id_to_idx:
            raise ValueError('Unknown item_id')
        idx = self.id_to_idx[item_id]
        sims = self.item_sim[idx]
        # get top n excluding self
        idxs = sims.argsort()[::-1]
        recs = []
        for i in idxs:
            if i == idx:
                continue
            recs.append({'item_id': int(self.item_ids[i]), 'score': float(sims[i]), 'title': str(self.items.iloc[i].title)})
            if len(recs) >= n:
                break
        return recs

    def recommend_for_user(self, user_id: int, n: int = 5):
        # simple hybrid: collaborative (item-item on user profile) + content fallback
        if user_id not in list(self.user_item.index):
            # cold start: recommend top popular items (by average rating)
            avg = self.user_item.mean(axis=0).sort_values(ascending=False)
            recs = []
            for item_id in avg.index[:n]:
                recs.append({'item_id': int(item_id), 'score': float(avg[item_id]), 'title': str(self.items[self.items.item_id==int(item_id)].iloc[0].title)})
            return recs
        user_vec = self.user_item.loc[user_id].values  # ratings for items aligned by columns which are item_ids
        # compute score for each item as weighted sum of item similarities to items user rated >0
        scores = np.zeros(len(self.item_ids))
        for idx, item_id in enumerate(self.item_ids):
            # skip items user already rated
            if user_vec[idx] > 0:
                continue
            # similarity weighted by user's ratings
            sim_row = self.item_sim[idx]
            scores[idx] = np.dot(sim_row, user_vec)
        # get top n
        idxs = np.argsort(scores)[::-1]
        recs = []
        for i in idxs:
            if scores[i] <= 0:
                continue
            recs.append({'item_id': int(self.item_ids[i]), 'score': float(scores[i]), 'title': str(self.items.iloc[i].title)})
            if len(recs) >= n:
                break
        # fallback to content if not enough
        if len(recs) < n:
            # recommend highest average rated items not already rated
            avg = self.user_item.mean(axis=0).sort_values(ascending=False)
            for item_id in avg.index:
                if int(item_id) in [r['item_id'] for r in recs]:
                    continue
                if user_id in self.user_item.index and self.user_item.loc[user_id, int(item_id)] > 0:
                    continue
                recs.append({'item_id': int(item_id), 'score': float(avg[item_id]), 'title': str(self.items[self.items.item_id==int(item_id)].iloc[0].title)})
                if len(recs) >= n:
                    break
        return recs
