#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np
from encoders_helpers import encode_texts, encode_image_path
from search_utils import MultiModalSearch, parse_filters_from_text

BASE = os.path.join(os.path.dirname(__file__), '..')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--text', type=str, default=None)
    p.add_argument('--image', type=str, default=None)
    p.add_argument('--topk', type=int, default=5)
    p.add_argument('--w_text', type=float, default=0.6)
    p.add_argument('--w_image', type=float, default=0.4)
    args = p.parse_args()

    search = MultiModalSearch()
    text_vec = None
    img_vec = None
    filters = None

    if args.text:
        text_vec = encode_texts([args.text])[0]
        filters = parse_filters_from_text(args.text)
    if args.image:
        if not os.path.exists(args.image):
            print('Image not found:', args.image); sys.exit(1)
        img_vec = encode_image_path(args.image)

    idxs, scores = search.hybrid_search_vectors(text_vec=text_vec, image_vec=img_vec, weights=(args.w_text,args.w_image), topk=args.topk, filters=filters)
    print('\nResults:')
    for i, s in zip(idxs, scores):
        row = search.df.iloc[i]
        print(f"- [{int(row['product_id'])}] {row['name']} (${row['price']}) category={row['category']} score={s:.4f}")
        print('  image:', row['image_path'])
    print('\nExplanations for first result:')
    if idxs:
        expl = search.explain(idxs[0], text_vec=text_vec, image_vec=img_vec)
        print(expl)

if __name__ == '__main__':
    main()
