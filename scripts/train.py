"""Train content-based TF-IDF item vectors and compute item-item similarity,
also save user-item matrix for collaborative filtering. Saves artifacts to models/"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
data_dir = ROOT / 'data'
model_dir = ROOT / 'models'
model_dir.mkdir(parents=True, exist_ok=True)

items = pd.read_csv(data_dir / 'items.csv')
interactions = pd.read_csv(data_dir / 'interactions.csv')

# content: combine title + description + category
items['text'] = items['title'] + ' . ' + items['description'] + ' . ' + items['category']

tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X = tfidf.fit_transform(items['text'].values)

# item-item similarity matrix (content-based)
item_sim = cosine_similarity(X)

# build user-item matrix
user_item = interactions.pivot_table(index='user_id', columns='item_id', values='rating', fill_value=0)

# Save artifacts
joblib.dump(tfidf, model_dir / 'tfidf.pkl')
joblib.dump(item_sim, model_dir / 'item_sim.pkl')
joblib.dump(items, model_dir / 'items_df.pkl')
joblib.dump(user_item, model_dir / 'user_item.pkl')
print('Saved models to', model_dir)
