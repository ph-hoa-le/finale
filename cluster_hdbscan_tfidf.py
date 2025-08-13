import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import hdbscan
import time
from scipy.sparse import csr_matrix
from joblib import Memory
import warnings
warnings.filterwarnings('ignore')

# Parameter
INPUT_FILE = "typen_normalisiert.csv"
OUTPUT_FILE = "typen_clusters_hdbscan_tfidf.csv"
NGRAM_RANGE = (2, 3)
MIN_CLUSTER_SIZE = 2
BATCH_SIZE = 2000

def memory_efficient_hdbscan_tfidf(X, min_cluster_size=2, batch_size=2000):
    """
    Memory-effiziente HDBSCAN-Implementierung für TF-IDF-Vektoren
    """
    print(f"🔍 Starte memory-effizientes HDBSCAN für TF-IDF...")
    print(f"📊 Datensätze: {X.shape[0]}")
    print(f"📦 Batch-Größe: {batch_size}")
    
    # Konvertiere zu CSR-Matrix für bessere Performance
    print("�� Konvertiere zu CSR-Matrix...")
    X_csr = X.tocsr()
    
    # Konvertiere zu dichtem Array für HDBSCAN (in Batches)
    print("🔄 Konvertiere zu dichtem Array...")
    n_samples = X_csr.shape[0]
    dense_vectors = []
    
    for i in range(0, n_samples, batch_size):
        end_idx = min(i + batch_size, n_samples)
        batch_dense = X_csr[i:end_idx].toarray()
        dense_vectors.append(batch_dense)
        
        if (i + batch_size) % 5000 == 0:
            print(f"  📈 Konvertiert: {end_idx}/{n_samples} ({end_idx/n_samples*100:.1f}%)")
    
    # Kombiniere alle Batches
    X_dense = np.vstack(dense_vectors)
    print(f"✅ Dichte Matrix erstellt: {X_dense.shape}")
    
    # Normalisiere Vektoren
    print("📐 Normalisiere Vektoren...")
    norms = np.linalg.norm(X_dense, axis=1)
    norms[norms == 0] = 1
    X_normalized = X_dense / norms.reshape(-1, 1)
    
    # HDBSCAN-Clustering
    print(f"🤖 Starte HDBSCAN-Clustering (min_cluster_size={min_cluster_size})...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size, 
        metric='euclidean',  # GEÄNDERT: euclidean statt cosine
        core_dist_n_jobs=-1,
        memory=Memory(location=None)  # Deaktiviere Caching für weniger Memory
    )
    
    labels = clusterer.fit_predict(X_normalized)
    
    return labels

if __name__ == "__main__":
    print("🔄 Lade Daten...")
    df = pd.read_csv(INPUT_FILE)
    if 'hersteller_normalisiert' not in df.columns:
        print("❌ Spalte 'hersteller_normalisiert' nicht gefunden!")
        exit(1)
    
    # Bereinige Daten
    df = df.dropna(subset=['typbezeichnung_normalisiert'])
    df = df[df['typbezeichnung_normalisiert'].str.strip() != '']
    
    kombi_liste = list(zip(df['typbezeichnung_normalisiert'].astype(str), df['hersteller_normalisiert'].astype(str)))
    print(f"Anzahl Typ+Hersteller-Kombinationen: {len(kombi_liste)}")

    strings = [f"{typ} {herst}" for typ, herst in kombi_liste]
    print(f"Anzahl Typen: {len(strings)}")

    print(f"🔬 Erzeuge TF-IDF-Vektoren (N-Gramme {NGRAM_RANGE})...")
    t0 = time.time()
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=NGRAM_RANGE)
    X = vectorizer.fit_transform(strings)
    print(f"✅ TF-IDF-Vektoren erstellt: {X.shape}")

    print(f"🤖 Starte memory-effizientes HDBSCAN-Clustering...")
    labels = memory_efficient_hdbscan_tfidf(X, min_cluster_size=MIN_CLUSTER_SIZE, batch_size=BATCH_SIZE)
    t1 = time.time()

    print(f"✅ Clustering abgeschlossen in {t1-t0:.2f} Sekunden.")
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"🔢 Anzahl Clustergruppen: {n_clusters}")
    n_noise = list(labels).count(-1)
    print(f"🚫 Anzahl Einzelgänger (Noise): {n_noise}")

    df_out = df.copy()
    df_out['cluster_id'] = labels
    df_out = df_out.sort_values(by=["cluster_id", "typbezeichnung_normalisiert", "hersteller_normalisiert"]).reset_index(drop=True)
    df_out.to_csv(OUTPUT_FILE, index=False)
    print(f"💾 Ergebnis gespeichert in: {OUTPUT_FILE}")
    
    # Zeige Top 5 größte Cluster
    print(f"\n🔍 Top 5 größte Cluster:")
    cluster_sizes = df_out.groupby('cluster_id').size().sort_values(ascending=False)
    for i, (cluster_id, size) in enumerate(cluster_sizes.head(5), 1):
        print(f"  {i}. Cluster {cluster_id}: {size} Typen")