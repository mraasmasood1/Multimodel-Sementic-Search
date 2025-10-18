#!/usr/bin/env python3
"""Generate text and image embeddings for data/products.csv and save to data/*.npy"""
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
from tqdm import tqdm

BASE = os.path.join(os.path.dirname(__file__), '..')
DATA_CSV = os.path.join(BASE, 'data', 'products.csv')
TEXT_EMB_OUT = os.path.join(BASE, 'data', 'text_emb.npy')
IMG_EMB_OUT = os.path.join(BASE, 'data', 'image_emb.npy')

# choose models
TEXT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
CLIP_MODEL = 'openai/clip-vit-base-patch32'

def load_data():
    return pd.read_csv(DATA_CSV)

def create_text_embeddings(df, out_path):
    model = SentenceTransformer(TEXT_MODEL)
    texts = (df['name'].fillna('') + '. ' + df['description'].fillna('')).tolist()
    emb = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, batch_size=64)
    # normalize
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    np.save(out_path, emb.astype('float32'))
    print('Saved text embeddings to', out_path)

def create_image_embeddings(df, out_path, device='cpu'):
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device)
    proc = CLIPProcessor.from_pretrained(CLIP_MODEL)
    paths = df['image_path'].tolist()
    batch_size = 32
    all_emb = []
    for i in tqdm(range(0, len(paths), batch_size)):
        batch_paths = paths[i:i+batch_size]
        imgs = [Image.open(p).convert('RGB').resize((224,224)) for p in batch_paths]
        inputs = proc(images=imgs, return_tensors='pt').to(device)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
            arr = feats.cpu().numpy()
            arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10)
            all_emb.append(arr)
    emb = np.vstack(all_emb)
    np.save(out_path, emb.astype('float32'))
    print('Saved image embeddings to', out_path)

if __name__ == '__main__':
    df = load_data()
    create_text_embeddings(df, TEXT_EMB_OUT)
    create_image_embeddings(df, IMG_EMB_OUT)
