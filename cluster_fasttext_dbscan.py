import pandas as pd
import numpy as np
import fasttext
import fasttext.util
from sklearn.cluster import DBSCAN
import time
import os

# Parameter
INPUT_FILE = "typen_normalisiert.csv"
OUTPUT_FILE = "typen_clusters_fasttext.csv"
FASTTEXT_MODEL = "fasttext_typen.bin"
VECTOR_SIZE = 50
EPOCH = 50
EPS = 0.1
MIN_SAMPLES = 2

if __name__ == "__main__":
    print("🔄 Lade Daten...")
    df = pd.read_csv(INPUT_FILE)
    if 'hersteller_normalisiert' not in df.columns:
        print("❌ Spalte 'hersteller_normalisiert' nicht gefunden!")
        exit(1)
    kombi_liste = list(zip(df['typbezeichnung_normalisiert'].astype(str), df['hersteller_normalisiert'].astype(str)))
    print(f"Anzahl Typ+Hersteller-Kombinationen: {len(kombi_liste)}")

    strings = [f"{typ} {herst}" for typ, herst in kombi_liste]
    tmp_file = "_fasttext_train.txt"
    with open(tmp_file, "w", encoding="utf-8") as f:
        for s in strings:
            f.write(s + "\n")

    if not os.path.exists(FASTTEXT_MODEL):
        print(f"🧠 Trainiere FastText-Modell (vector_size={VECTOR_SIZE}, epoch={EPOCH})...")
        model = fasttext.train_unsupervised(tmp_file, model='skipgram', dim=VECTOR_SIZE, epoch=EPOCH, minn=1, maxn=4)
        model.save_model(FASTTEXT_MODEL)
        print(f"💾 Modell gespeichert: {FASTTEXT_MODEL}")
    else:
        print(f"📦 Lade vorhandenes FastText-Modell: {FASTTEXT_MODEL}")
        model = fasttext.load_model(FASTTEXT_MODEL)

    print("🔢 Erzeuge Vektoren für Typenbezeichnungen...")
    t0 = time.time()
    vectors = np.vstack([model.get_word_vector(s) for s in strings])

    # GELÖSCHT: Die manuelle Berechnung der riesigen Distanzmatrix wurde entfernt.
    # print("🔗 Berechne Cosinus-Ähnlichkeitsmatrix...")
    # similarity = cosine_similarity(vectors)
    # distance = 1 - similarity
    # distance[distance < 0] = 0

    print(f"🤖 Starte DBSCAN-Clustering (eps={EPS}, min_samples={MIN_SAMPLES})...")
    # GEÄNDERT: 'metric' ist jetzt 'cosine' und wir übergeben die 'vectors' direkt.
    db = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES, metric='cosine', n_jobs=-1)
    labels = db.fit_predict(vectors)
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

    if os.path.exists(tmp_file):
        os.remove(tmp_file)