#!/usr/bin/env python3
import os
import numpy as np
import faiss

BASE = os.path.join(os.path.dirname(__file__), '..')
TEXT_EMB = os.path.join(BASE, 'data', 'text_emb.npy')
IMG_EMB = os.path.join(BASE, 'data', 'image_emb.npy')
OUT_DIR = os.path.join(BASE, 'data')
TEXT_INDEX = os.path.join(OUT_DIR, 'text.index')
IMG_INDEX = os.path.join(OUT_DIR, 'image.index')

def build_flat_index(emb_path, out_path):
    emb = np.load(emb_path)
    d = emb.shape[1]
    # use Inner Product on normalized vectors => cosine similarity
    index = faiss.IndexFlatIP(d)
    index.add(emb)
    faiss.write_index(index, out_path)
    print(f'Wrote index to {out_path} (n={index.ntotal}, d={d})')

if __name__ == '__main__':
    build_flat_index(TEXT_EMB, TEXT_INDEX)
    build_flat_index(IMG_EMB, IMG_INDEX)
