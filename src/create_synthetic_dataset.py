#!/usr/bin/env python3
"""Create a synthetic product dataset with simple images for testing.
Generates CSV at data/products.csv and images in data/images/.
"""
import os
import csv
import random
from PIL import Image, ImageDraw, ImageFont
import argparse
from math import ceil

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
IM_DIR = os.path.join(OUT_DIR, 'images')
CSV_PATH = os.path.join(OUT_DIR, 'products.csv')

PRODUCT_TEMPLATES = [
    ('{color} {material} {item}', '{color} {item} with {feature} for everyday use.'),
    ('{brand} {item}', 'Premium {item} by {brand}, suitable for {use_case}.'),
    ('{color} {item} - {adjective}', 'Comfortable {adjective} {item} that is great for {use_case}.'),
]

COLORS = ['red', 'blue', 'green', 'black', 'white', 'yellow', 'brown', 'gray']
ITEMS = ['running shoes', 'sneakers', 'leather jacket', 't-shirt', 'backpack', 'handbag', 'jeans', 'dress']
MATERIALS = ['leather', 'canvas', 'synthetic', 'denim']
BRANDS = ['Astra', 'Boreal', 'Crescent', 'Dynamo']
ADJECTIVES = ['lightweight', 'durable', 'stylish', 'breathable']
FEATURES = ['cushioning', 'water resistance', 'stretch fit', 'extra pockets']
USE_CASES = ['running', 'casual wear', 'office wear', 'hiking']
CATEGORIES = ['shoes', 'outerwear', 'tops', 'bags', 'bottoms', 'dresses']

FONT = None
try:
    # PIL included font fallback
    FONT = ImageFont.load_default()
except Exception:
    FONT = None


def ensure_dirs():
    os.makedirs(IM_DIR, exist_ok=True)

def make_image(product_id, title, color_name):
    # Create a simple 224x224 image with a colored background and the title text
    img = Image.new('RGB', (224, 224), color=color_name if color_name in COLORS else 'gray')
    draw = ImageDraw.Draw(img)
    txt = title[:28]
    bbox = draw.textbbox((0, 0), txt, font=FONT)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((224-w)/2, (224-h)/2), txt, fill='white', font=FONT)
    path = os.path.join(IM_DIR, f"{product_id:04d}.jpg")
    img.save(path, quality=85)
    return path

def random_price():
    return round(random.uniform(15, 399), 2)

def generate(n=600):
    ensure_dirs()
    rows = []
    for i in range(1, n+1):
        color = random.choice(COLORS)
        item = random.choice(ITEMS)
        material = random.choice(MATERIALS)
        brand = random.choice(BRANDS)
        adj = random.choice(ADJECTIVES)
        feat = random.choice(FEATURES)
        use = random.choice(USE_CASES)
        cat = ( 'shoes' if 'shoe' in item else
                'outerwear' if 'jacket' in item else
                'tops' if 't-shirt' in item else
                'bags' if 'bag' in item else
                'bottoms' if 'jeans' in item else
                'dresses' if 'dress' in item else 'misc')
        tpl = random.choice(PRODUCT_TEMPLATES)
        name = tpl[0].format(color=color, material=material, item=item, brand=brand, adjective=adj)
        desc = tpl[1].format(color=color, material=material, item=item, brand=brand, feature=feat, use_case=use, adjective=adj)
        price = random_price()
        img_path = make_image(i, name, color)
        rows.append((i, name, desc, cat, price, img_path))

    # write CSV
    with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['product_id', 'name', 'description', 'category', 'price', 'image_path'])
        for r in rows:
            writer.writerow(r)
    print(f"Wrote {len(rows)} products to {CSV_PATH}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=600, help='Number of products to generate')
    args = parser.parse_args()
    generate(args.n)
