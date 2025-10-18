#!/usr/bin/env python3
import streamlit as st
from encoders_helpers import encode_texts, encode_image_path
from search_utils import MultiModalSearch, parse_filters_from_text
from PIL import Image

st.set_page_config(layout='wide')
st.title('Multi-Modal Semantic Search (Text + Image)')

search = MultiModalSearch()

col1, col2 = st.columns([3,1])
with col1:
    q = st.text_input('Enter search query (e.g. "red running shoes under $100")')
    uploaded = st.file_uploader('Or upload an image to search', type=['jpg','jpeg','png'])
    run = st.button('Search')
with col2:
    st.markdown('### Filters (optional)')
    cat = st.selectbox('Category', options=[''] + sorted(search.df['category'].unique().tolist()))
    price_max = st.number_input('Max price', min_value=0.0, value=0.0)

if run:
    text_vec = None
    img_vec = None
    if q:
        text_vec = encode_texts([q])[0]
    if uploaded:
        img = Image.open(uploaded).convert('RGB')
        img.save('tmp_query.jpg')
        img_vec = encode_image_path('tmp_query.jpg')
    filters = parse_filters_from_text(q) if q else {}
    if cat:
        filters['category'] = cat
    if price_max > 0:
        filters['max_price'] = price_max

    idxs, scores = search.hybrid_search_vectors(text_vec=text_vec, image_vec=img_vec, weights=(0.6,0.4), topk=10, filters=filters)
    for idx, score in zip(idxs, scores):
        row = search.df.iloc[idx]
        st.write(f"**{row['name']}** — ${row['price']} — score: {score:.4f}")
        st.image(row['image_path'], width=150)
        st.write(row['description'])
        st.write('---')
