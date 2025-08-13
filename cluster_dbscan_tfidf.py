import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN
import time

# Parameter
INPUT_FILE = "typen_normalisiert.csv"
OUTPUT_FILE = "typen_clusters_dbscan.csv"
NGRAM_RANGE = (2, 3)  # 2- und 3-Gramme
EPS = 0.1             # Epsilon für DBSCAN (Cosinus-Distanz)
MIN_SAMPLES = 2       # Mindestanzahl pro Cluster

if __name__ == "__main__":
    print("🔄 Lade Daten...")
    df = pd.read_csv(INPUT_FILE)
    if 'hersteller_normalisiert' not in df.columns:
        print("❌ Spalte 'hersteller_normalisiert' nicht gefunden!")
        exit(1)
    kombi_liste = list(zip(df['typbezeichnung_normalisiert'].astype(str), df['hersteller_normalisiert'].astype(str)))
    print(f"Anzahl Typ+Hersteller-Kombinationen: {len(kombi_liste)}")

    # Erzeuge Strings für Vektorisierung (Typ und Hersteller zusammen, aber getrennt in der Ausgabe)
    strings = [f"{typ} {herst}" for typ, herst in kombi_liste]
    print(f"Anzahl Typen: {len(strings)}")

    print(f"🔬 Erzeuge TF-IDF-Vektoren (N-Gramme {NGRAM_RANGE})...")
    t0 = time.time()
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=NGRAM_RANGE)
    X = vectorizer.fit_transform(strings)

    # GELÖSCHT: Die manuelle Berechnung der riesigen Distanzmatrix wurde entfernt.
    # print("🔗 Berechne Cosinus-Ähnlichkeitsmatrix...")
    # similarity = cosine_similarity(X)
    # distance = 1 - similarity
    # distance[distance < 0] = 0

    print(f"🤖 Starte DBSCAN-Clustering (eps={EPS}, min_samples={MIN_SAMPLES})...")
    # GEÄNDERT: 'metric' ist jetzt 'cosine' und wir übergeben die Vektoren 'X' direkt.
    db = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES, metric='cosine', n_jobs=-1)
    labels = db.fit_predict(X)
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