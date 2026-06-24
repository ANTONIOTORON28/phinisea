from flask import Flask, render_template, request, jsonify, send_from_directory
import random
import re
import numpy as np
import pandas as pd
import os
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

app = Flask(__name__)

# ─── Path ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset_kapal_preprocessing.csv")
IMAGE_DIR    = os.path.join(BASE_DIR, "images")

# ─── Category Styles ──────────────────────────────────────────────────────────
CATEGORY_STYLES = {
    "DELUXE":           {"color": "#1D9E75", "icon": "⚓"},
    "LUXURY":           {"color": "#534AB7", "icon": "✨"},
    "LUXURY_CHARTER":   {"color": "#D85A30", "icon": "🛥️"},
    "OPEN_TRIP":        {"color": "#378ADD", "icon": "🌊"},
    "PREMIUM_LUXURY":   {"color": "#BA7517", "icon": "👑"},
    "VIP":              {"color": "#639922", "icon": "🌿"},
    "VVIP":             {"color": "#D4537E", "icon": "💎"},
    "SUPERIOR_CHARTER": {"color": "#7B5EA7", "icon": "🚢"},
    "SHARED_TRIP":      {"color": "#2E86AB", "icon": "⛵"},
}
DEFAULT_STYLE = {"color": "#888780", "icon": "🚢"}

# ─── Inisialisasi SBERT ───────────────────────────────────────────────────────
print("[INFO] Memuat model SBERT...")
MODEL_NAME  = "paraphrase-multilingual-MiniLM-L12-v2"
USE_KEYWORD_BOOST = True  # Sesuaikan dengan Colab: keyword boost aktif untuk skor yang sama
sbert_model = SentenceTransformer(MODEL_NAME)
print(f"[INFO] Model {MODEL_NAME} berhasil dimuat!")
print(f"[INFO] Keyword boost enabled: {USE_KEYWORD_BOOST}")


# ─── Helpers ──────────────────────────────────────────────────────────────────
def resolve_image(row):
    INVALID = {"tidak ada", "none", "nan", "", "-"}

    url = str(row.get("image_url", "")).strip()
    if url.lower() not in INVALID and url.startswith("http"):
        return url

    local = str(row.get("image_local", "")).strip()
    if local.lower() not in INVALID:
        filename   = Path(local.replace("\\", "/")).name
        local_path = Path(IMAGE_DIR) / filename
        if local_path.exists():
            return f"/images/{filename}"

    return None


def parse_harga(harga_str):
    h      = str(harga_str)
    is_usd = "usd" in h.lower() or "$" in h
    nums   = re.findall(r"\d[\d.]*", h)
    for n in nums:
        try:
            v = int(n.replace(".", ""))
            if is_usd and 100 <= v <= 100000:
                return v * 16000
            if v >= 1_000_000:
                return v
        except Exception:
            pass
    return 0


def parse_kapasitas(guest_val):
    try:
        if guest_val is None:
            return 0
        s = str(guest_val).strip()
        # direct numeric like '25' or '25.0'
        if re.match(r'^\d+(?:\.\d+)?$', s):
            return int(float(s))
        # try to extract first integer from text
        m = re.search(r"(\d+)", s)
        if m:
            return int(m.group(1))
        return 0
    except Exception:
        return 0


COMMON_FACILITIES = {"ac", "air conditioner", "bathroom", "bar"}

def build_highlights(row):
    unique_fas = []
    for x in str(row.get("fasilitas", "")).split(","):
        x = x.strip().title()
        if x and x.lower() not in COMMON_FACILITIES:
            unique_fas.append(x)

    layanan  = [x.strip().title() for x in str(row.get("layanan", "")).split(",")
                if x.strip() and x.strip().lower() != "nan"]
    combined = unique_fas + [l for l in layanan if l not in unique_fas]
    result   = [x for x in combined if x][:3]
    return result if result else ["Snorkeling", "Trekking", "Island Hopping"]


def build_destinations_list(row):
    val = str(row.get("destinasi", ""))
    if val and val != "nan":
        return [d.strip() for d in val.split(",") if d.strip()]
    return []


STOPWORDS = {
    "dan", "untuk", "yang", "dengan", "pada", "dari", "ke", "ini",
    "adalah", "per", "hari", "mereka", "kamu", "saya", "sebuah",
    "adalah", "juga", "pilihan", "lain", "tersebut", "atau",
}

def extract_top_keywords(text, n=5):
    tokens = re.findall(r"\b[a-zA-Z]{3,}\b", str(text).lower())
    counts = {}
    for token in tokens:
        if token in STOPWORDS:
            continue
        counts[token] = counts.get(token, 0) + 1
    top = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:n]
    return [word.title() for word, _ in top]


def extract_durasi(harga_str):
    if harga_str is None:
        return "-"
    h = str(harga_str).strip()
    lower = h.lower()

    # Detect patterns like 2D1N or 3D2N
    m = re.search(r"(\d+\s*[dD]\s*\d+\s*[nN])", h)
    if m:
        return re.sub(r"\s+", "", m.group(1)).upper()

    # Detect patterns like 'per 7 malam' or 'per malam'
    m = re.search(r"per\s*(\d+)\s*malam", lower)
    if m:
        return f"{m.group(1)} Malam"
    if "per malam" in lower or "per night" in lower:
        return "Per Malam"

    # Detect explicit day/night descriptions
    m = re.search(r"(\d+)\s*hari", lower)
    if m:
        return f"{m.group(1)} Hari"
    m = re.search(r"(\d+)\s*malam", lower)
    if m:
        return f"{m.group(1)} Malam"

    return "-"


# ─── Load Dataset + Encode SBERT ──────────────────────────────────────────────
def load_packages():
    df = pd.read_csv(DATASET_PATH)

    # Gabungkan kolom teks — TANPA preprocessing
    # SBERT butuh kalimat utuh agar konteks terjaga dan embedding akurat
    cols_to_combine  = ["nama_kapal", "kategori", "fasilitas", "layanan", "destinasi", "deskripsi"]
    df["text_for_sbert"] = df[cols_to_combine].fillna("").agg(" ".join, axis=1)

    # Encode semua teks ke embedding SBERT 384 dimensi
    print(f"[INFO] Encoding {len(df)} kapal ke vektor SBERT...")
    embeddings = sbert_model.encode(
        df["text_for_sbert"].tolist(),
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True
    )
    print(f"[INFO] Embedding shape: {embeddings.shape}")

    packages = []
    for idx, row in df.iterrows():
        kategori = str(row.get("kategori", "")).strip()
        style    = CATEGORY_STYLES.get(kategori, DEFAULT_STYLE)
        seed_val = hash(str(row.get("nama_kapal", idx))) % 10000

        base_rating = {
            "VVIP": 4.9, "PREMIUM_LUXURY": 4.85, "LUXURY_CHARTER": 4.8,
            "LUXURY": 4.75, "VIP": 4.7, "DELUXE": 4.6, "OPEN_TRIP": 4.5,
        }.get(kategori, 4.5)
        rng2    = random.Random(seed_val + 1)
        rating  = round(min(5.0, base_rating + rng2.uniform(-0.15, 0.1)), 1)
        reviews = rng2.randint(30, 400)

        resolved_image = resolve_image(row)
        # Prefer numeric harga if available (some CSVs provide `harga_num`)
        harga_raw      = row.get("harga_num", row.get("harga", ""))

        rep_embedding = embeddings[idx][:5]
        rep_min, rep_max = float(rep_embedding.min()), float(rep_embedding.max())
        if rep_max > rep_min:
            rep_norm = ((rep_embedding - rep_min) / (rep_max - rep_min)).tolist()
        else:
            rep_norm = [0.0] * len(rep_embedding)

        top_keywords = extract_top_keywords(df["text_for_sbert"].iloc[idx], n=5)

        # Determine price: try to interpret numeric fields sensibly
        price_val = 0
        try:
            if harga_raw is not None and str(harga_raw).strip() != "":
                # try numeric interpretation first
                val = float(harga_raw)
                if val >= 1_000_000:
                    price_val = int(val)
                elif 0 < val < 1_000_000:
                    # small numeric values (e.g., 25.0) likely denote millions
                    if val < 10000:
                        price_val = int(val * 1_000_000)
                    else:
                        price_val = int(val)
                else:
                    price_val = parse_harga(harga_raw)
            else:
                price_val = parse_harga(harga_raw)
        except Exception:
            price_val = parse_harga(harga_raw)

        pkg = {
            "id":           idx + 1,
            "name":         str(row.get("nama_kapal", f"Kapal #{idx+1}")),
            "description":  str(row.get("deskripsi", "")),
            "category":     kategori,
            "duration":     extract_durasi(harga_raw),
            "price":        price_val,
            "rating":       rating,
            "reviews":      reviews,
            "destinations": build_destinations_list(row),
            "highlights":   build_highlights(row),
            "difficulty":   "Mudah"    if kategori in ("OPEN_TRIP",) else
                            "Menengah" if kategori in ("DELUXE", "VIP") else "Eksklusif",
            "image_color":  style["color"],
            "image_icon":   style["icon"],
            "image_url":    resolved_image,
            "has_image":    resolved_image is not None,
            "link":         str(row.get("link", "")),
            "max_pax":      parse_kapasitas(row.get("guest", 0)),
            "cabin":        str(row.get("cabin", "-")).strip(),
            "length":       str(row.get("length", "-")).strip(),
            "speed":        str(row.get("speed", "-")).strip(),
            "departure":    "Setiap Hari",
            "fasilitas":    str(row.get("fasilitas", "")),
            "layanan":      str(row.get("layanan", "")),
            "content":      str(row.get("content", "")),
            "text_sbert":   df["text_for_sbert"].iloc[idx],
            "top_keywords": top_keywords,
        }
        packages.append(pkg)

    print(f"[INFO] Loaded {len(packages)} packages")
    has_img = sum(1 for p in packages if p["has_image"])
    print(f"[INFO] Gambar tersedia: {has_img} / {len(packages)}")
    return packages, embeddings


PACKAGES, PKG_EMBEDDINGS = load_packages()


# ─── Recommendation Logic ─────────────────────────────────────────────────────
def get_recommendations(query_text, top_n=4, category_filter=None):
    # Query di-encode langsung TANPA preprocessing — konteks terjaga
    query_vec = sbert_model.encode([query_text], convert_to_numpy=True)

    # Cosine similarity query vs semua embedding kapal
    scores = sklearn_cosine(query_vec, PKG_EMBEDDINGS)[0]

    keywords = query_text.lower().split()
    results = []

    for i, pkg in enumerate(PACKAGES):
        if category_filter and category_filter != "Semua" and pkg["category"] != category_filter:
            continue

        sim = float(scores[i])
        searchable = pkg["text_sbert"].lower()
        boost = sum(0.06 for kw in keywords if kw in searchable) if USE_KEYWORD_BOOST else 0.0
        sim = min(1.0, sim + boost)

        results.append({**pkg, "similarity_score": round(sim, 4)})

    results.sort(key=lambda x: x["similarity_score"], reverse=True)
    return results[:top_n]


# ─── Evaluation Metrics ──────────────────────────────────────────────────────
EVAL_QUERIES = [
    {
        "query": "Paket mewah kapal pinisi VVIP dengan fasilitas eksklusif dan sunset cruise",
        "relevant_category": "VVIP",
    },
    {
        "query": "Liburan deluxe keluarga dengan kapal Pinisi nyaman dan fasilitas lengkap",
        "relevant_category": "DELUXE",
    },
    {
        "query": "Charter VIP grup dengan karaoke, bar, dan pengalaman laut seru",
        "relevant_category": "VIP",
    },
]
EVAL_TOP_N = 10


def precision_at_k(relevant_ids, predicted_ids, k):
    if k <= 0:
        return 0.0
    return len(set(predicted_ids[:k]) & set(relevant_ids)) / k


def recall_at_k(relevant_ids, predicted_ids, k):
    if not relevant_ids:
        return 0.0
    return len(set(predicted_ids[:k]) & set(relevant_ids)) / len(set(relevant_ids))


def average_precision(relevant_ids, predicted_ids, k=None):
    if k is None:
        k = len(predicted_ids)
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0

    hits = 0
    score = 0.0
    for idx, pkg_id in enumerate(predicted_ids[:k], start=1):
        if pkg_id in relevant_set:
            hits += 1
            score += hits / idx

    return score / len(relevant_set)


def get_relevant_ids_for_query(query_text, category_filter=None):
    if category_filter and category_filter != "Semua":
        return [p["id"] for p in PACKAGES if p["category"] == category_filter]

    tokens = [tok for tok in re.findall(r"\b[a-zA-Z]{3,}\b", query_text.lower())
              if tok not in STOPWORDS]
    if not tokens:
        return []

    relevant_ids = []
    for p in PACKAGES:
        searchable = p["text_sbert"].lower()
        if all(tok in searchable for tok in tokens):
            relevant_ids.append(p["id"])
    return relevant_ids


def evaluate_recommendation_system(top_n=EVAL_TOP_N):
    evaluations = []
    for item in EVAL_QUERIES:
        relevant_ids = [p["id"] for p in PACKAGES if p["category"] == item["relevant_category"]]
        results = get_recommendations(item["query"], top_n=top_n)
        predicted_ids = [r["id"] for r in results]
        evaluations.append({
            "query": item["query"],
            "relevant_category": item["relevant_category"],
            "precision": precision_at_k(relevant_ids, predicted_ids, top_n),
            "recall": recall_at_k(relevant_ids, predicted_ids, top_n),
            "average_precision": average_precision(relevant_ids, predicted_ids, top_n),
            "top_n": top_n,
            "predicted_ids": predicted_ids,
        })

    mean_precision = sum(item["precision"] for item in evaluations) / len(evaluations)
    mean_recall = sum(item["recall"] for item in evaluations) / len(evaluations)
    mean_ap = sum(item["average_precision"] for item in evaluations) / len(evaluations)

    return {
        "evaluations": evaluations,
        "mean_precision": mean_precision,
        "mean_recall": mean_recall,
        "mean_average_precision": mean_ap,
        "top_n": top_n,
    }


EVAL_METRICS = evaluate_recommendation_system()


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/images/<path:filename>")
def serve_image(filename):
    return send_from_directory(IMAGE_DIR, filename)


@app.route("/")
def index():
    categories = ["Semua"] + sorted(set(p["category"] for p in PACKAGES))
    stats = {
        "total_packages": len(PACKAGES),
        "avg_rating":     round(sum(p["rating"] for p in PACKAGES) / max(len(PACKAGES), 1), 1),
        "total_reviews":  sum(p["reviews"] for p in PACKAGES),
        "destinations":   12,
    }
    return render_template(
        "index.html",
        packages=PACKAGES,
        categories=categories,
        stats=stats,
    )


@app.route("/recommend", methods=["POST"])
def recommend():
    data     = request.get_json()
    query    = data.get("query", "")
    category = data.get("category", "Semua")
    top_n    = data.get("top_n", 5)

    if not query.strip():
        return jsonify({"error": "Query tidak boleh kosong"}), 400

    results = get_recommendations(query, top_n=top_n, category_filter=category)
    return jsonify({
        "query":    query,
        "category": category,
        "results":  results,
        "model":    MODEL_NAME,
        "method":   "Content-Based Filtering + Cosine Similarity (SBERT)",
    })


@app.route("/package/<int:pkg_id>")
def package_detail(pkg_id):
    pkg = next((p for p in PACKAGES if p["id"] == pkg_id), None)
    if not pkg:
        return "Kapal tidak ditemukan", 404
    similar = get_recommendations(pkg["description"], top_n=3)
    similar = [s for s in similar if s["id"] != pkg_id][:2]
    return render_template("detail.html", package=pkg, similar=similar)


@app.route("/api/packages")
def api_packages():
    return jsonify(PACKAGES)


@app.route("/debug/images")
def debug_images():
    rows = [{"id": p["id"], "name": p["name"], "has_image": p["has_image"], "image_url": p["image_url"]}
            for p in PACKAGES]
    html  = "<h2>Debug Image Status</h2><table border='1' cellpadding='6'>"
    html += "<tr><th>ID</th><th>Nama Kapal</th><th>Punya Gambar?</th><th>URL/Path</th></tr>"
    for r in rows:
        color = "green" if r["has_image"] else "red"
        html += (f"<tr><td>{r['id']}</td><td>{r['name']}</td>"
                 f"<td style='color:{color}'><b>{'✓ YA' if r['has_image'] else '✗ TIDAK'}</b></td>"
                 f"<td><small>{r['image_url'] or '-'}</small></td></tr>")
    html += "</table>"
    total = len(rows)
    ada   = sum(1 for r in rows if r["has_image"])
    html += f"<p><b>Total: {total} | Punya gambar: {ada} | Tidak ada gambar: {total-ada}</b></p>"
    return html


if __name__ == "__main__":
    app.run(debug=True)
