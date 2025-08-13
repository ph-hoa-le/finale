import pandas as pd
import numpy as np
import fasttext
import fasttext.util
import hdbscan
import time
import os
from joblib import Memory
import warnings
warnings.filterwarnings('ignore')

# Parameter
INPUT_FILE = "typen_normalisiert.csv"
OUTPUT_FILE = "typen_clusters_hdbscan_fasttext.csv"
FASTTEXT_MODEL = "fasttext_typen.bin"
VECTOR_SIZE = 50
EPOCH = 50
MIN_CLUSTER_SIZE = 2
BATCH_SIZE = 2000

def memory_efficient_hdbscan_fasttext(vectors, min_cluster_size=2, batch_size=2000):
    """
    Memory-effiziente HDBSCAN-Implementierung für FastText-Vektoren
    """
    print(f"🔍 Starte memory-effizientes HDBSCAN für FastText...")
    print(f"📊 Datensätze: {vectors.shape[0]}")
    print(f"📦 Batch-Größe: {batch_size}")
    
    # Normalisiere Vektoren für Cosinus-Ähnlichkeit
    print("📐 Normalisiere Vektoren...")
    norms = np.linalg.norm(vectors, axis=1)
    norms[norms == 0] = 1
    vectors_normalized = vectors / norms.reshape(-1, 1)
    
    # HDBSCAN-Clustering mit 'euclidean' Metrik (funktioniert mit normalisierten Vektoren)
    print(f"🤖 Starte HDBSCAN-Clustering (min_cluster_size={min_cluster_size})...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size, 
        metric='euclidean',  # GEÄNDERT: euclidean statt cosine
        core_dist_n_jobs=-1,
        memory=Memory(location=None)  # Deaktiviere Caching für weniger Memory
    )
    
    labels = clusterer.fit_predict(vectors_normalized)
    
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
    
    # Schreibe Typen in eine temporäre Textdatei für FastText
    tmp_file = "_fasttext_train.txt"
    with open(tmp_file, "w", encoding="utf-8") as f:
        for s in strings:
            f.write(s + "\n")

    # Trainiere FastText-Modell, falls nicht vorhanden
    if not os.path.exists(FASTTEXT_MODEL):
        print(f"�� Trainiere FastText-Modell (vector_size={VECTOR_SIZE}, epoch={EPOCH})...")
        model = fasttext.train_unsupervised(tmp_file, model='skipgram', dim=VECTOR_SIZE, epoch=EPOCH, minn=1, maxn=4)
        model.save_model(FASTTEXT_MODEL)
        print(f"�� Modell gespeichert: {FASTTEXT_MODEL}")
    else:
        print(f"📦 Lade vorhandenes FastText-Modell: {FASTTEXT_MODEL}")
        model = fasttext.load_model(FASTTEXT_MODEL)

    # Erzeuge Vektoren für alle Typen (in Batches)
    print("🔢 Erzeuge Vektoren für Typenbezeichnungen...")
    t0 = time.time()
    
    n_samples = len(strings)
    vectors_list = []
    
    for i in range(0, n_samples, BATCH_SIZE):
        end_idx = min(i + BATCH_SIZE, n_samples)
        batch_strings = strings[i:end_idx]
        batch_vectors = np.vstack([model.get_word_vector(s) for s in batch_strings])
        vectors_list.append(batch_vectors)
        
        if (i + BATCH_SIZE) % 5000 == 0:
            print(f"  �� Vektoren erstellt: {end_idx}/{n_samples} ({end_idx/n_samples*100:.1f}%)")
    
    vectors = np.vstack(vectors_list)
    print(f"✅ Vektoren erstellt: {vectors.shape}")

    print(f"🤖 Starte memory-effizientes HDBSCAN-Clustering...")
    labels = memory_efficient_hdbscan_fasttext(vectors, min_cluster_size=MIN_CLUSTER_SIZE, batch_size=BATCH_SIZE)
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
    # KORRIGIERT: Verwende .items() um die Tupel korrekt zu entpacken
    for i, (cluster_id, size) in enumerate(cluster_sizes.head(5).items(), 1):
        print(f"  {i}. Cluster {cluster_id}: {size} Typen")

    # Aufräumen
    if os.path.exists(tmp_file):
        os.remove(tmp_file)