import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# SOM (Mapa Auto-Organizado)
from minisom import MiniSom

def load_data(path='creditcard.csv'):
    # Verifica se o arquivo existe e o carrega
    if not os.path.exists(path):
        raise FileNotFoundError("Arquivo creditcard.csv não encontrado.")
    df = pd.read_csv(path)
    return df

def compute_metrics(X, labels):
    # Calcula o número de clusters (excluindo o ruído -1 do DBSCAN, se presente)
    unique_labels = set(labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)

    metrics = {"clusters": n_clusters}

    # As métricas precisam de pelo menos 2 clusters (não-ruído)
    if n_clusters >= 2:
        metrics["silhouette"] = silhouette_score(X, labels)
        metrics["davies_bouldin"] = davies_bouldin_score(X, labels)
        metrics["calinski_harabasz"] = calinski_harabasz_score(X, labels)
    else:
        # Define como None se não houver clusters suficientes
        metrics["silhouette"] = None
        metrics["davies_bouldin"] = None
        metrics["calinski_harabasz"] = None

    return metrics

def main(path='creditcard.csv'):
    df = load_data(path)

    # Remove a coluna 'Class' (rótulo) para o agrupamento
    if "Class" in df.columns:
        df_features = df.drop(columns=["Class"])
    else:
        df_features = df.copy()

    # Padroniza os dados (StandardScaler)
    scaler = StandardScaler()
    X = scaler.fit_transform(df_features)

    results = []

    # --- KMEANS ---
    print("\n== KMEANS ==")
    # Aplica K-Means com 2 clusters
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    km_labels = kmeans.fit_predict(X)
    km_metrics = compute_metrics(X, km_labels)
    km_metrics["method"] = "KMeans"
    print(km_metrics)
    results.append(km_metrics)

    # --- DBSCAN ---
    print("\n== DBSCAN ==")
    # Aplica DBSCAN
    dbscan = DBSCAN(eps=2.0, min_samples=10, n_jobs=-1)
    db_labels = dbscan.fit_predict(X)
    db_metrics = compute_metrics(X, db_labels)
    db_metrics["method"] = "DBSCAN"
    print(db_metrics)
    results.append(db_metrics)

    # --- SOM ---
    print("\n== SOM ==")
    # Inicializa SOM (3x3)
    som = MiniSom(x=3, y=3, input_len=X.shape[1], sigma=1.0, learning_rate=0.5)
    som.random_weights_init(X)
    # Treina o SOM
    som.train_random(X, 500)

    som_labels = []
    # Associa cada amostra ao seu neurônio vencedor (Best Matching Unit - BMU)
    for sample in X:
        win = som.winner(sample)
        # Cria um rótulo sequencial baseado na posição do BMU (0 a 8 para 3x3)
        som_labels.append(win[0] * 3 + win[1])

    som_labels = np.array(som_labels)
    som_metrics = compute_metrics(X, som_labels)
    som_metrics["method"] = "SOM"
    print(som_metrics)
    results.append(som_metrics)

    # Salva os resultados em um CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv("clustering_results.csv", index=False)
    print("\nResultados salvos em clustering_results.csv")

if __name__ == "__main__":
    main()