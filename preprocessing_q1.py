import os
import sys
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
# Para lidar com desbalanceamento
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

# Para o VIF (Variance Inflation Factor)
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Para detecção de outliers
from scipy import stats

# ------------- Funções Auxiliares -------------
def load_data(path='creditcard.csv'):
    # Carrega o dataset
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"Dataset carregado de: {path}")
        return df
    else:
        # Lança erro se o arquivo não for encontrado
        raise FileNotFoundError(f"Arquivo {path} não encontrado. Faça upload do creditcard.csv no mesmo diretório ou no Colab use a API do Kaggle.")

def eda(df, show_plots=True):
    # Análise Exploratória de Dados
    print("---- HEAD ----")
    print(df.head())
    print("\n---- SHAPE ----")
    print(df.shape)
    print("\n---- DTYPE ----")
    print(df.dtypes)
    print("\n---- DESCRIBE ----")
    print(df.describe())
    print("\n---- DISTRIBUIÇÃO DAS CLASSES ----")
    print(df['Class'].value_counts())
    if show_plots:
        # Plota a distribuição da classe (Fraude vs. Normal)
        plt.figure(figsize=(6,4))
        sns.countplot(x='Class', data=df)
        plt.title('Distribuição das classes (0 = normal, 1 = fraude)')
        plt.show()

def check_missing_and_duplicates(df):
    # Verifica e trata valores ausentes e duplicatas
    print("\nValores ausentes por coluna:")
    print(df.isnull().sum())
    n_dup = df.duplicated().sum()
    print(f"\nNúmero de duplicatas: {n_dup}")
    if n_dup > 0:
        print("Removendo duplicatas...")
        # Remove duplicatas e reseta o índice
        df = df.drop_duplicates().reset_index(drop=True)
    return df

def detect_outliers_iqr(df, cols):
    # Detecção de Outliers pelo método IQR
    outlier_index = set()
    for col in cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        # Encontra índices que estão fora dos limites
        idx = df[(df[col] < lower) | (df[col] > upper)].index
        outlier_index.update(idx.tolist())
    return sorted(list(outlier_index))

def detect_outliers_zscore(df, cols, thresh=3):
    # Detecção de Outliers pelo método Z-score
    z_scores = np.abs(stats.zscore(df[cols]))
    # Encontra linhas onde o Z-score é maior que o threshold (padrão 3)
    outlier_rows = np.where(z_scores > thresh)[0]
    return sorted(list(set(outlier_rows.tolist())))

def scale_and_save(X_train, X_test, method='standard'):
    # Aplica Padronização (StandardScaler) ou Normalização (MinMaxScaler)
    if method == 'standard':
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()
    # Ajusta (fit) somente no treino e transforma (transform) em treino e teste
    scaler.fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler

def compute_vif(X_df):
    # Calcula o Variance Inflation Factor (VIF) para verificar multicolinearidade
    X = X_df.copy()
    X['intercept'] = 1 # Adiciona constante para o cálculo
    vif_data = pd.DataFrame()
    vif_data['feature'] = X_df.columns
    # Calcula VIF para cada feature
    vif_data['VIF'] = [variance_inflation_factor(X.values, i) for i in range(X_df.shape[1])]
    return vif_data

def quick_classification_report(y_true, y_pred):
    # Calcula métricas principais de classificação (Precision, Recall, F1, ROC-AUC)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    auc_score = roc_auc_score(y_true, y_pred)
    return {'precision': prec, 'recall': rec, 'f1': f1, 'roc_auc': auc_score}

# ------------- Fluxo Principal -------------
def main(path='creditcard.csv', save_outputs=True):
    df = load_data(path)

    # 1) Visualização/EDA
    eda(df, show_plots=False)

    # 2) Missing & duplicates
    df = check_missing_and_duplicates(df)

    # Nota rápida: o dataset tem as colunas: 'Time','V1'..'V28','Amount','Class'
    features = [c for c in df.columns if c not in ['Class']]
    numeric_feats = df[features].select_dtypes(include=[np.number]).columns.tolist()

    # 3) Redundância / inconsistência
    # Verifica colunas constantes ou quase constantes
    nunique = df[features].nunique()
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        print("Colunas constantes:", const_cols)
        df = df.drop(columns=const_cols)
        features = [c for c in df.columns if c not in ['Class']]

    # 4) Outlier detection (IQR & Z-score) - iremos apenas sinalizar (perigoso remover todos em detecção de fraude)
    iqr_outliers = detect_outliers_iqr(df, numeric_feats)
    z_outliers = detect_outliers_zscore(df, numeric_feats, thresh=3)
    print(f"Outliers (IQR) encontrados: {len(iqr_outliers)} linhas")
    print(f"Outliers (Z-score) encontrados: {len(z_outliers)} linhas")

    # Manteremos os outliers, mas aplicaremos o StandardScaler robusto.
    # 5) Normalização / Padronização
    # Divide antes da padronização para evitar vazamento de dados
    X = df[features]
    y = df['Class']
    # Divisão estratificada (mantém proporção das classes)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print("Split estratificado concluído. Distribuições (train/test):")
    print(y_train.value_counts(normalize=True))
    print(y_test.value_counts(normalize=True))

    X_train_s, X_test_s, scaler = scale_and_save(X_train, X_test, method='standard')

    # 6) Correlação / multicolinearidade
    corr = pd.DataFrame(X_train).corr()
    # Calcula VIF nas features numéricas padronizadas
    vif_df = compute_vif(pd.DataFrame(X_train_s, columns=X_train.columns))
    print("\nTop 10 correlações (abs):")
    # Exibe as 10 maiores correlações (em módulo)
    corr_vals = corr.abs().unstack().dropna().sort_values(ascending=False)
    corr_vals = corr_vals[corr_vals < 1].drop_duplicates().head(10)
    print(corr_vals)

    print("\nVIF (top features):")
    # Exibe as features com maior VIF
    print(vif_df.sort_values('VIF', ascending=False).head(10))

    # 7) Codificação - não é necessário, pois o dataset é numérico
    # Se houvesse variáveis categóricas, usaria pd.get_dummies ou LabelEncoder

    # 8) Balanceamento
    print("\nBalanceamento - antes (train):")
    print(y_train.value_counts())

    # Exemplo de Undersampling (cuidado: pode perder informação importante)
    rus = RandomUnderSampler(random_state=42)
    X_rus, y_rus = rus.fit_resample(X_train_s, y_train)
    print("Após undersampling:", np.bincount(y_rus))

    # Exemplo de SMOTE (Oversampling da minoria)
    sm = SMOTE(random_state=42)
    X_sm, y_sm = sm.fit_resample(X_train_s, y_train)
    print("Após SMOTE:", np.bincount(y_sm))

    # 9) Divisão treino-teste já feita (estratificada). Treinaremos baselines simples:
    results = []

    # Baseline 1: Regressão Logística em dados desbalanceados (com ajuste de peso de classe)
    lr = LogisticRegression(max_iter=1000, class_weight='balanced')
    lr.fit(X_train_s, y_train)
    y_pred_lr = lr.predict(X_test_s)
    metrics_lr = quick_classification_report(y_test, y_pred_lr)
    metrics_lr['model'] = 'Logistic_imbalanced'
    results.append(metrics_lr)
    print("\nLogistic Regression (class_weight='balanced') metrics:")
    print(metrics_lr)

    # Baseline 2: Random Forest em dados desbalanceados (com ajuste de peso de classe)
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    y_pred_rf = rf.predict(X_test_s)
    metrics_rf = quick_classification_report(y_test, y_pred_rf)
    metrics_rf['model'] = 'RandomForest_imbalanced'
    results.append(metrics_rf)
    print("\nRandom Forest metrics:")
    print(metrics_rf)

    # Baseline 3: Regressão Logística treinada em dados balanceados por SMOTE
    lr_sm = LogisticRegression(max_iter=1000)
    lr_sm.fit(X_sm, y_sm)
    y_pred_lr_sm = lr_sm.predict(X_test_s)
    metrics_lr_sm = quick_classification_report(y_test, y_pred_lr_sm)
    metrics_lr_sm['model'] = 'Logistic_SMOTE_trained'
    results.append(metrics_lr_sm)
    print("\nLogistic Regression (trained on SMOTE) metrics:")
    print(metrics_lr_sm)

    # Baseline 4: Random Forest treinada em dados balanceados por undersampling
    rf_rus = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_rus.fit(X_rus, y_rus)
    y_pred_rf_rus = rf_rus.predict(X_test_s)
    metrics_rf_rus = quick_classification_report(y_test, y_pred_rf_rus)
    metrics_rf_rus['model'] = 'RandomForest_undersampled_trained'
    results.append(metrics_rf_rus)
    print("\nRandom Forest (trained on undersampled) metrics:")
    print(metrics_rf_rus)

    # Salva os resultados e artefatos
    results_df = pd.DataFrame(results)
    if save_outputs:
        results_df.to_csv('model_results_before_after.csv', index=False)
        import pickle
        # Salva o scaler e modelos para uso futuro
        artifacts = {'scaler': scaler, 'lr': lr, 'rf': rf}
        with open('preprocessing_artifacts.pkl', 'wb') as f:
            pickle.dump(artifacts, f)
        print("\nArquivos gerados: model_results_before_after.csv, preprocessing_artifacts.pkl")

    # Exibe um resumo final
    print("\nResumo final (primeiras linhas do results):")
    print(results_df.head())

if __name__ == '__main__':
    main()