# PinisiAI — Sistem Rekomendasi Wisata Kapal Pinisi Labuan Bajo

Implementasi **Sentence-BERT** pada Sistem Rekomendasi Paket Wisata Kapal Pinisi Berbasis **Content-Based Filtering** di Labuan Bajo.

## 🚀 Cara Menjalankan

```bash
cd pinisi_app
pip install -r requirements.txt
python app.py
```

Buka browser ke: **http://localhost:5000**

## 📁 Struktur Proyek

```
pinisi_app/
├── app.py                  # Flask backend + simulasi SBERT
├── requirements.txt
├── static/
│   ├── css/main.css        # Stylesheet utama (ocean aesthetic)
│   └── js/main.js          # JavaScript interaktif
└── templates/
    ├── base.html           # Layout dasar dengan navbar & footer
    ├── index.html          # Halaman utama + mesin rekomendasi
    └── detail.html         # Halaman detail paket
```

## 🧠 Metodologi

1. **Sentence-BERT Encoding** — teks deskripsi paket diubah jadi vektor 384 dimensi
2. **Content-Based Filtering** — rekomendasi berdasarkan kemiripan konten, bukan perilaku user
3. **Cosine Similarity** — mengukur kemiripan antar vektor embedding
4. **Top-N Ranking** — menampilkan N paket paling relevan

## 🌊 Fitur

- **Mesin Rekomendasi SBERT** — input teks bebas, output paket paling cocok
- **Filter Kategori** — Adventure, Romantic, Diving, Family, Luxury, dll
- **8 Paket Wisata** dengan data lengkap (harga, rating, destinasi, highlights)
- **Visualisasi Embedding** — representasi vektor SBERT di halaman detail
- **Skor Kemiripan** — persentase cosine similarity ditampilkan per hasil
- **Desain Responsif** — tampilan optimal di desktop dan mobile

## 🔧 Integrasi SBERT Nyata

Untuk mengintegrasikan SBERT sesungguhnya, ganti fungsi `get_recommendations` di `app.py`:

```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# Pre-compute embeddings
pkg_embeddings = model.encode([p["description"] for p in PACKAGES])

def get_recommendations(query_text, top_n=4, category_filter=None):
    query_emb = model.encode([query_text])
    similarities = cosine_similarity(query_emb, pkg_embeddings)[0]
    # ... lanjutkan dengan ranking
```

## 📦 Dependencies untuk SBERT Nyata

```
flask>=3.0.0
sentence-transformers>=2.7.0
scikit-learn>=1.4.0
numpy>=1.26.0
```
