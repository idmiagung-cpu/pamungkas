import streamlit as st
import math
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# =====================================================
# SESSION STATE
# =====================================================
if "locked" not in st.session_state:
    st.session_state.locked = False
if "df" not in st.session_state:
    st.session_state.df = None
if "labels" not in st.session_state:
    st.session_state.labels = None
if "clusters" not in st.session_state:
    st.session_state.clusters = None
if "centroids" not in st.session_state:
    st.session_state.centroids = None
if "data_2d" not in st.session_state:
    st.session_state.data_2d = None
if "centroids_2d" not in st.session_state:
    st.session_state.centroids_2d = None

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prototipe Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Prototipe Segmentasi Anak Putus Sekolah")
st.markdown(
    "Aplikasi web interaktif untuk melakukan segmentasi anak putus sekolah "
    "menggunakan algoritma **K-Means Clustering**."
)
st.divider()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙️ Pengaturan")

uploaded_file = st.sidebar.file_uploader("Upload Dataset CSV", type=["csv"])

K = st.sidebar.slider(
    "Jumlah Cluster (K)",
    min_value=2,
    max_value=8,
    value=4,
    disabled=st.session_state.locked
)

MAX_ITER = 100

if st.session_state.locked:
    st.sidebar.warning("🔒 Hasil klaster sudah dikunci")

# =====================================================
# FUNGSI K-MEANS
# =====================================================
def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(min(len(a), len(b)))))

def init_centroids(data, k):
    return [data[i][:] for i in random.sample(range(len(data)), k)]

def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    labels = []
    for idx, point in enumerate(data):
        distances = [euclidean(point, c) for c in centroids]
        cidx = distances.index(min(distances))
        clusters[cidx].append((idx + 1, point))
        labels.append(cidx)
    return clusters, labels

def compute_centroids(clusters, dim):
    centroids = []
    for cluster in clusters:
        if not cluster:
            centroids.append([0] * dim)
        else:
            centroids.append([sum(p[1][i] for p in cluster)/len(cluster) for i in range(dim)])
    return centroids

# =====================================================
# KATEGORI & DESKRIPSI
# =====================================================
def kategori_kerentanan(skor):
    if skor >= 0.60:
        return "Sangat Tinggi (Sangat Rentan)"
    elif skor >= 0.40:
        return "Tinggi (Rentan)"
    elif skor >= 0.30:
        return "Rendah (Sedikit Lebih Baik)"
    else:
        return "Sangat Rendah (Lebih Baik)"

def deskripsi_cluster(skor):
    if skor >= 0.60:
        return {
            "Karakteristik": "• Pendidikan rendah\n• Penghasilan rendah\n• Tanggungan besar",
            "Tingkat Kerentanan": f"Skor {skor:.2f} → Sangat Tinggi",
            "Penyebab": "Tekanan ekonomi dan pendidikan orang tua rendah",
            "Solusi": "Bantuan sosial prioritas & pendampingan intensif"
        }
    elif skor >= 0.40:
        return {
            "Karakteristik": "• Ekonomi rentan\n• Pekerjaan tidak stabil",
            "Tingkat Kerentanan": f"Skor {skor:.2f} → Tinggi",
            "Penyebab": "Pendapatan tidak menentu",
            "Solusi": "Subsidi pendidikan & monitoring"
        }
    elif skor >= 0.30:
        return {
            "Karakteristik": "• Ekonomi cukup\n• Rumah layak",
            "Tingkat Kerentanan": f"Skor {skor:.2f} → Rendah",
            "Penyebab": "Motivasi belajar",
            "Solusi": "Bimbingan belajar & motivasi"
        }
    else:
        return {
            "Karakteristik": "• Ekonomi stabil",
            "Tingkat Kerentanan": f"Skor {skor:.2f} → Sangat Rendah",
            "Penyebab": "Faktor lingkungan",
            "Solusi": "Monitoring berkala"
        }

# =====================================================
# LOAD DATA & PROSES
# =====================================================
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file, header=None)
    dataset = df_raw.astype(float).values.tolist()
    df = pd.DataFrame(dataset)

    if not st.session_state.locked and st.button("🚀 Proses K-Means"):
        random.seed(42)
        centroids = init_centroids(dataset, K)
        for _ in range(MAX_ITER):
            clusters, labels = assign_clusters(dataset, centroids)
            new_centroids = compute_centroids(clusters, len(dataset[0]))
            if centroids == new_centroids:
                break
            centroids = new_centroids

        pca = PCA(n_components=2)
        st.session_state.df = df
        st.session_state.labels = labels
        st.session_state.data_2d = pca.fit_transform(dataset)
        st.session_state.centroids_2d = pca.transform(centroids)
        st.session_state.locked = True

# =====================================================
# HASIL
# =====================================================
if st.session_state.locked:
    hasil = st.session_state.df.copy()
    hasil["Cluster"] = [l + 1 for l in st.session_state.labels]

    cluster_idx = st.selectbox("Pilih Cluster", sorted(hasil["Cluster"].unique()))
    df_cluster = hasil[hasil["Cluster"] == cluster_idx]

    st.subheader("📋 Anggota Cluster (Lengkap)")
    st.dataframe(
        df_cluster.reset_index(drop=True),  # ❌ index / Data_ID hilang
        use_container_width=True,
        height=400                          # ✅ scroll aktif
    )
