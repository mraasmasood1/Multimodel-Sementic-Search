#!/usr/bin/env python3
import os
import faiss
import numpy as np
import pandas as pd
import re

BASE = os.path.join(os.path.dirname(__file__), '..')
DATA_CSV = os.path.join(BASE, 'data', 'products.csv')
TEXT_INDEX = os.path.join(BASE, 'data', 'text.index')
IMG_INDEX = os.path.join(BASE, 'data', 'image.index')
TEXT_EMB = os.path.join(BASE, 'data', 'text_emb.npy')
IMG_EMB = os.path.join(BASE, 'data', 'image_emb.npy')

class MultiModalSearch:
    def __init__(self):
        self.df = pd.read_csv(DATA_CSV)
        self.text_index = faiss.read_index(TEXT_INDEX)
        self.img_index = faiss.read_index(IMG_INDEX)
        self.text_emb = np.load(TEXT_EMB)
        self.img_emb = np.load(IMG_EMB)

    def text_search_by_vector(self, q_emb, topk=5):
        q = q_emb.reshape(1, -1).astype('float32')
        D, I = self.text_index.search(q, topk)
        return I[0].tolist(), D[0].tolist()

    def image_search_by_vector(self, q_emb, topk=5):
        q = q_emb.reshape(1, -1).astype('float32')
        D, I = self.img_index.search(q, topk)
        return I[0].tolist(), D[0].tolist()

    def hybrid_search_vectors(self, text_vec=None, image_vec=None, weights=(0.6, 0.4), topk=5, filters=None):
        # naive: score all docs by retrieving full similarity vectors then combine
        n = len(self.df)
        scores = np.zeros(n, dtype=float)
        if text_vec is not None:
            _, text_scores = self.text_index.search(text_vec.reshape(1, -1).astype('float32'), n)
            scores += weights[0] * text_scores.flatten()
        if image_vec is not None:
            _, img_scores = self.img_index.search(image_vec.reshape(1, -1).astype('float32'), n)
            scores += weights[1] * img_scores.flatten()
        mask = np.ones(n, dtype=bool)
        if filters:
            mask = self.apply_filters(filters)
            scores = scores * mask
        idxs = np.argsort(-scores)[:topk]
        return idxs.tolist(), scores[idxs].tolist()

    def apply_filters(self, filters):
        mask = np.ones(len(self.df), dtype=bool)
        if 'category' in filters:
            mask &= (self.df['category'].str.lower() == filters['category'].lower())
        if 'max_price' in filters:
            mask &= (self.df['price'] <= float(filters['max_price']))
        if 'min_price' in filters:
            mask &= (self.df['price'] >= float(filters['min_price']))
        return mask

    def explain(self, idx, text_vec=None, image_vec=None):
        row = self.df.iloc[idx]
        explanation = { 'product_id': int(row['product_id']), 'name': row['name'], 'price': float(row['price']), 'category': row['category'] }
        text_score = None
        img_score = None
        if text_vec is not None:
            _, t = self.text_index.search(text_vec.reshape(1, -1).astype('float32'), 1)
            # the returned index for top-1 might not correspond to idx; compute dot product directly
            text_score = float(np.dot(text_vec, self.text_emb[idx]))
        if image_vec is not None:
            img_score = float(np.dot(image_vec, self.img_emb[idx]))
        explanation['text_score'] = text_score
        explanation['image_score'] = img_score
        return explanation

def parse_filters_from_text(text):
    filters = {}
    m = re.search(r'under\s*\$?(\d+)', text, re.I)
    if m:
        filters['max_price'] = float(m.group(1))
    m = re.search(r'over\s*\$?(\d+)', text, re.I)
    if m:
        filters['min_price'] = float(m.group(1))
    # categories from known list
    cats = ['shoes', 'outerwear', 'tops', 'bags', 'bottoms', 'dresses']
    for c in cats:
        if re.search(r'\b' + re.escape(c) + r'\b', text, re.I):
            filters['category'] = c
            break
    return filters
