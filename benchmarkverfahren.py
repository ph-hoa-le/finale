# production_clustering_normalized.py - Für bereits normalisierte Daten
import pandas as pd
import numpy as np
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
from thefuzz import fuzz  # NEU: thefuzz für Levenshtein

def calculate_similarity_optimized(s1, s2, weights=None):
    """
    Optimierte Ähnlichkeitsberechnung für große Datenmengen
    """
    if weights is None:
        weights = {'cosine': 0.20, 'levenshtein': 0.35, 'jaccard': 0.25, 'substring': 0.20}
    
    if not s1 or not s2:
        return 0.0
    
    # Falls Tupel, zu String machen
    if isinstance(s1, tuple):
        s1 = f"{s1[0]}|{s1[1]}"
    if isinstance(s2, tuple):
        s2 = f"{s2[0]}|{s2[1]}"
    
    # Kosinus-Ähnlichkeit (optimiert)
    chars1 = {}
    chars2 = {}
    all_chars = set(s1 + s2)
    
    for char in all_chars:
        chars1[char] = s1.count(char)
        chars2[char] = s2.count(char)
    
    dot_product = sum(chars1[char] * chars2[char] for char in all_chars)
    norm1 = sum(chars1[char] ** 2 for char in all_chars) ** 0.5
    norm2 = sum(chars2[char] ** 2 for char in all_chars) ** 0.5
    
    cos_sim = dot_product / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0
    
    # Levenshtein-Ähnlichkeit mit thefuzz
    lev_sim = fuzz.ratio(s1, s2) / 100.0
    
    # Jaccard-Ähnlichkeit
    set1 = set(s1.lower())
    set2 = set(s2.lower())
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    jac_sim = intersection / union if union > 0 else 0.0
    
    # Substring-Ähnlichkeit
    s1_lower = s1.lower()
    s2_lower = s2.lower()
    sub_sim = 1.0 if s1_lower in s2_lower or s2_lower in s1_lower else 0.0
    
    # Kombinierte Ähnlichkeit
    combined = (weights['cosine'] * cos_sim + 
                weights['levenshtein'] * lev_sim +
                weights['jaccard'] * jac_sim + 
                weights['substring'] * sub_sim)
    
    return combined

def memory_efficient_clustering(strings, threshold=0.85, batch_size=2000, weights=None):
    """
    Memory-effizientes Clustering für große Datenmengen
    """
    print(f"🔍 Starte memory-effizientes Clustering...")
    print(f"📊 Anzahl Strings: {len(strings)}")
    print(f"🎯 Schwellwert: {threshold}")
    print(f"📦 Batch-Größe: {batch_size}")
    
    n = len(strings)
    clusters = []
    processed = set()
    
    start_time = time.time()
    
    for i in range(n):
        if i in processed:
            continue
        
        if (i + 1) % 500 == 0:
            elapsed = time.time() - start_time
            progress = (i + 1) / n * 100
            estimated_total = elapsed / ((i + 1) / n)
            remaining = estimated_total - elapsed
            print(f"  📈 Fortschritt: {i+1}/{n} ({progress:.1f}%) - "
                  f"⏱️ {elapsed:.0f}s vergangen, ~{remaining:.0f}s verbleibend")
        
        # Starte neuen Cluster mit aktuellem String
        current_cluster = [i]
        processed.add(i)
        
        # Suche ähnliche Strings in Batches
        for batch_start in range(i + 1, n, batch_size):
            batch_end = min(batch_start + batch_size, n)
            
            for j in range(batch_start, batch_end):
                if j in processed:
                    continue
                
                # Berechne Ähnlichkeit zwischen String i und String j
                similarity = calculate_similarity_optimized(strings[i], strings[j], weights)
                
                if similarity > threshold:
                    current_cluster.append(j)
                    processed.add(j)
        
        # Erweitere Cluster durch transitive Ähnlichkeiten
        cluster_changed = True
        while cluster_changed:
            cluster_changed = False
            original_size = len(current_cluster)
            
            # Für jeden String im aktuellen Cluster
            for cluster_member in current_cluster[:original_size]:
                # Suche weitere ähnliche Strings
                for k in range(n):
                    if k in processed:
                        continue
                    
                    similarity = calculate_similarity_optimized(strings[cluster_member], strings[k], weights)
                    
                    if similarity > threshold:
                        current_cluster.append(k)
                        processed.add(k)
                        cluster_changed = True
        
        clusters.append(current_cluster)
    
    total_time = time.time() - start_time
    print(f"✅ Clustering abgeschlossen in {total_time:.1f}s")
    
    return clusters

def clustering_from_normalized(csv_file="typen_normalisiert.csv", threshold=0.95, output_file=None, 
                              batch_size=2000, test_mode=False, test_sample_size=1000, 
                              test_random_sample=False):
    """
    Clustering direkt aus bereits normalisierten Typenbezeichnungen
    
    Parameters:
    -----------
    csv_file : str
        Normalisierte CSV-Datei (mit Spalte 'typbezeichnung_normalisiert')
    threshold : float
        Ähnlichkeits-Schwellwert (0-1)
    output_file : str
        Name der Ausgabe-Excel-Datei
    batch_size : int
        Batch-Größe für Memory-Management
    test_mode : bool
        True = nur Stichprobe verarbeiten
    test_sample_size : int
        Anzahl Zeilen für Test-Stichprobe
    test_random_sample : bool
        True = zufällige Stichprobe, False = erste N Zeilen
    """
    
    print("🚀 CLUSTERING AUS NORMALISIERTEN DATEN")
    print("=" * 60)
    print(f"📁 Eingabedatei: {csv_file}")
    print(f"🎯 Schwellwert: {threshold}")
    print(f"📦 Batch-Größe: {batch_size}")
    
    if test_mode:
        print(f"🧪 TEST-MODUS aktiviert!")
        print(f"📊 Stichprobengröße: {test_sample_size}")
        print(f"🎲 Zufällige Auswahl: {'Ja' if test_random_sample else 'Nein (erste N Zeilen)'}")
    
    overall_start = time.time()
    
    # 1. LADE NORMALISIERTE DATEN
    print(f"\n📁 SCHRITT 1: Lade normalisierte Daten")
    print("-" * 40)
    
    try:
        df = pd.read_csv(csv_file)
        print(f"✅ {len(df)} Zeilen aus {csv_file} geladen")
        print(f"📊 Spalten: {list(df.columns)}")
        if 'typbezeichnung_normalisiert' not in df.columns:
            print(f"❌ Spalte 'typbezeichnung_normalisiert' nicht gefunden!")
            print(f"📋 Verfügbare Spalten: {list(df.columns)}")
            return None
        if 'hersteller_normalisiert' not in df.columns:
            print(f"❌ Spalte 'hersteller_normalisiert' nicht gefunden!")
            return None
        if test_mode:
            print(f"\n🧪 Erstelle Test-Stichprobe...")
            original_size = len(df)
            if test_random_sample:
                df = df.sample(n=min(test_sample_size, len(df)), random_state=42)
                print(f"📊 Zufällige Stichprobe: {len(df)} von {original_size} Zeilen")
            else:
                df = df.head(test_sample_size)
                print(f"📊 Erste {len(df)} von {original_size} Zeilen")
        df = df.dropna(subset=['typbezeichnung_normalisiert'])
        df = df[df['typbezeichnung_normalisiert'].str.strip() != '']
        print(f"📋 Nach Bereinigung: {len(df)} Zeilen")
        # Kombiniere Typbezeichnung und Hersteller für das Clustering
        kombi_liste = list(zip(df['typbezeichnung_normalisiert'].astype(str), df['hersteller_normalisiert'].astype(str)))
        print(f"📊 Anzahl Typ+Hersteller-Kombinationen für Clustering: {len(kombi_liste)}")
        if test_mode:
            print(f"\n🔍 Beispiele Typ+Hersteller-Kombinationen:")
            for i, (typ, herst) in enumerate(kombi_liste[:10], 1):
                print(f"  {i:2d}. '{typ}' | '{herst}'")
            if len(kombi_liste) > 10:
                print(f"  ... und {len(kombi_liste) - 10} weitere")
    except Exception as e:
        print(f"❌ Fehler beim Laden der Daten: {e}")
        return None
    
    # 2. CLUSTERING
    print(f"\n🎯 SCHRITT 2: Clustering")
    print("-" * 30)
    weights = {
        'cosine': 0.20,
        'levenshtein': 0.35,
        'jaccard': 0.25,
        'substring': 0.20
    }
    try:
        clusters = memory_efficient_clustering(
            kombi_liste, 
            threshold=threshold, 
            batch_size=batch_size,
            weights=weights
        )
    except Exception as e:
        print(f"❌ Fehler beim Clustering: {e}")
        return None
    
    # 3. ERGEBNISSE AUFBEREITEN
    print(f"\n📊 SCHRITT 3: Ergebnisse aufbereiten")
    print("-" * 40)
    # Mapping von Index zu Cluster-ID (nach Clustergröße sortiert)
    cluster_sizes = [(i, len(cluster)) for i, cluster in enumerate(clusters)]
    # Sortiere Cluster nach Größe (absteigend)
    sorted_clusters = sorted(enumerate(clusters), key=lambda x: len(x[1]), reverse=True)
    # Neues Mapping: altes cluster_id -> neues cluster_id (nach Größe)
    old_to_new_cluster_id = {old_idx: new_idx+1 for new_idx, (old_idx, _) in enumerate(sorted_clusters)}
    # Index zu neuer Cluster-ID
    index_to_cluster = {}
    for old_idx, cluster in enumerate(clusters):
        # Finde neue cluster_id
        new_cluster_id = old_to_new_cluster_id[old_idx]
        for idx in cluster:
            index_to_cluster[idx] = new_cluster_id
    # Cluster-ID für jede Zeile im DataFrame
    df['cluster_id'] = [index_to_cluster.get(i, -1) for i in range(len(df))]
    result_df = df.copy()
    
    # 4. STATISTIKEN
    cluster_sizes = [len(cluster) for cluster in clusters]
    total_time = time.time() - overall_start
    
    print(f"\n📈 CLUSTERING-ERGEBNISSE:")
    print("=" * 40)
    print(f"⏱️  Gesamtzeit: {total_time:.1f}s ({total_time/60:.1f} Minuten)")
    print(f"📊 Typenbezeichnungen: {len(result_df):,}")
    print(f"🎯 Anzahl Cluster: {len(clusters):,}")
    print(f"📏 Größtes Cluster: {max(cluster_sizes)} Typen")
    print(f"📏 Durchschnittliche Cluster-Größe: {np.mean(cluster_sizes):.1f}")
    print(f"🔄 Einzelne Typen (Singleton): {sum(1 for size in cluster_sizes if size == 1):,}")
    
    # 5. EXCEL-EXPORT
    print(f"\n💾 SCHRITT 4: Excel-Export")
    print("-" * 30)
    
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "test_normalized_" if test_mode else "clustering_normalized_"
        output_file = f"{prefix}{timestamp}.xlsx"
    
    print(f"📝 Erstelle Excel-Datei: {output_file}")
    
    try:
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # Sheet 1: Hauptergebnis (alle Spalten + cluster_id)
            result_df.to_excel(writer, sheet_name='Clustering_Ergebnis', index=False)
            
            # Sheet 2: Cluster-Zusammenfassung (nach cluster_id gruppieren)
            cluster_summary = result_df.groupby('cluster_id').agg({
                'typbezeichnung_normalisiert': lambda x: list(x),
                'hersteller_normalisiert': lambda x: list(x) if 'hersteller_normalisiert' in result_df.columns else None,
                'eqart': lambda x: list(x) if 'eqart' in result_df.columns else None,
                'anzahl_equi': lambda x: list(x) if 'anzahl_equi' in result_df.columns else None,
            }).reset_index()
            cluster_summary['cluster_size'] = cluster_summary['typbezeichnung_normalisiert'].apply(len)
            cluster_summary = cluster_summary.sort_values('cluster_size', ascending=False)
            cluster_summary.to_excel(writer, sheet_name='Cluster_Zusammenfassung', index=False)
            
            # Sheet 3: Statistiken
            mode_info = f"TEST ({test_sample_size} Einträge)" if test_mode else "VOLLSTÄNDIG"
            stats_data = {
                'Metrik': [
                    'Modus',
                    'Eingabedatei',
                    'Verarbeitungszeit (Minuten)',
                    'Typenbezeichnungen',
                    'Anzahl Cluster',
                    'Größtes Cluster',
                    'Durchschnittliche Cluster-Größe',
                    'Einzelne Typen (Singleton)',
                    'Schwellwert',
                    'Batch-Größe',
                    'Gewichte',
                    'Datum/Zeit'
                ],
                'Wert': [
                    mode_info,
                    csv_file,
                    f"{total_time/60:.1f}",
                    f"{len(result_df):,}",
                    f"{len(clusters):,}",
                    max(cluster_sizes),
                    f"{np.mean(cluster_sizes):.1f}",
                    f"{sum(1 for size in cluster_sizes if size == 1):,}",
                    threshold,
                    batch_size,
                    str(weights),
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ]
            }
            stats_df = pd.DataFrame(stats_data)
            stats_df.to_excel(writer, sheet_name='Statistiken', index=False)
        
        print(f"✅ Excel-Datei erstellt: {output_file}")
        
    except Exception as e:
        print(f"❌ Fehler beim Excel-Export: {e}")
        return None
    
    # 6. VORSCHAU
    print(f"\n🔍 VORSCHAU - Top 5 größte Cluster:")
    print("-" * 40)
    
    top_clusters = sorted(enumerate(clusters, 1), key=lambda x: len(x[1]), reverse=True)[:5]
    
    for rank, (cluster_id, cluster) in enumerate(top_clusters, 1):
        print(f"\n{rank}. Cluster {cluster_id} ({len(cluster)} Typen):")
        
        for i, idx in enumerate(cluster[:5]):  # Zeige ersten 5
            if idx < len(kombi_liste):
                typ, herst = kombi_liste[idx]
                print(f"  • {typ} | {herst}")
        
        if len(cluster) > 5:
            print(f"  ... und {len(cluster) - 5} weitere")
    
    print(f"\n🎉 CLUSTERING ERFOLGREICH ABGESCHLOSSEN!")
    print(f"📄 Öffne {output_file} für die vollständigen Ergebnisse")
    print("=" * 60)
    
    return result_df

def main():
    """Hauptfunktion für Clustering aus normalisierten Daten"""
    
    # KONFIGURATION - Hier kannst du Parameter anpassen
    CONFIG = {
        'csv_file': 'typen_normalisiert.csv',  # ← Normalisierte Eingabedatei
        'threshold': 0.85,                     # Ähnlichkeits-Schwellwert (0.8-0.9 für technische Typen)
        'batch_size': 2000,                    # Batch-Größe für Memory-Management
        'output_file': None,                   # None = automatischer Dateiname
        
        # 🧪 TEST-MODUS (für Experimente)
        'test_mode': False,                    # True = nur Stichprobe, False = alle Daten
        'test_sample_size': 1000,              # Anzahl Zeilen für Test
        'test_random_sample': False            # True = zufällig, False = erste N Zeilen
    }
    
    print("⚙️ KONFIGURATION:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print()
    
    # Starte Clustering
    result = clustering_from_normalized(
        csv_file=CONFIG['csv_file'],
        threshold=CONFIG['threshold'],
        batch_size=CONFIG['batch_size'],
        output_file=CONFIG['output_file'],
        test_mode=CONFIG.get('test_mode', False),
        test_sample_size=CONFIG.get('test_sample_size', 1000),
        test_random_sample=CONFIG.get('test_random_sample', False)
    )
    

if __name__ == "__main__":
    main()