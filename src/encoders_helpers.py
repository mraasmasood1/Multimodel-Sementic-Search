#!/usr/bin/env python3
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
from tqdm import tqdm

BASE = os.path.join(os.path.dirname(__file__), '..')
DATA_CSV = os.path.join(BASE, 'data', 'products.csv')

TEXT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
CLIP_MODEL = 'openai/clip-vit-base-patch32'

def encode_texts(texts, model_name=TEXT_MODEL, batch_size=64):
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, batch_size=batch_size)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    return emb.astype('float32')

def encode_image_path(img_path, clip_model=None, clip_proc=None, device='cpu'):
    # returns a single vector for one image (normalized)
    if clip_model is None:
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL).to(device)
        clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL)
    img = Image.open(img_path).convert('RGB').resize((224,224))
    inputs = clip_proc(images=[img], return_tensors='pt').to(device)
    with torch.no_grad():
        feat = clip_model.get_image_features(**inputs).cpu().numpy()[0]
        feat = feat / (np.linalg.norm(feat) + 1e-10)
    return feat.astype('float32')

def encode_image_paths(paths, clip_model=None, clip_proc=None, device='cpu', batch_size=32):
    if clip_model is None:
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL).to(device)
        clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL)
    all_emb = []
    for i in range(0, len(paths), batch_size):
        batch = paths[i:i+batch_size]
        imgs = [Image.open(p).convert('RGB').resize((224,224)) for p in batch]
        inputs = clip_proc(images=imgs, return_tensors='pt').to(device)
        with torch.no_grad():
            feats = clip_model.get_image_features(**inputs)
            arr = feats.cpu().numpy()
            arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10)
            all_emb.append(arr)
    return np.vstack(all_emb).astype('float32')
