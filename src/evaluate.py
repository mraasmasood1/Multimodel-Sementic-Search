#!/usr/bin/env python3
"""Basic evaluation using manually labeled queries.
Create a small dict 'ground_truth' mapping query -> list of product_ids considered relevant.
"""
import json
import os
from encoders_helpers import encode_texts
from search_utils import MultiModalSearch, parse_filters_from_text

BASE = os.path.join(os.path.dirname(__file__), '..')

# Example ground truth (you should edit to match your synthetic products if you want precise metrics)
ground_truth = {
    'red running shoes under $100': [],
    'leather jacket': [],
    'blue dress': [],
}

def precision_at_k(retrieved_ids, relevant_ids, k=5):
    topk = retrieved_ids[:k]
    if len(topk) == 0:
        return 0.0
    return len(set(topk).intersection(set(relevant_ids))) / k

def run_eval():
    search = MultiModalSearch()
    results = {}
    for q, relevant in ground_truth.items():
        vec = encode_texts([q])[0]
        idxs, scores = search.text_search_by_vector(vec, topk=5)
        product_ids = [int(search.df.iloc[i]['product_id']) for i in idxs]
        p5 = precision_at_k(product_ids, relevant, k=5)
        results[q] = { 'retrieved': product_ids, 'precision@5': p5 }
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    run_eval()
