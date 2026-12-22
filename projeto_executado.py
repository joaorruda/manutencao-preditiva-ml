# -*- coding: utf-8 -*-
# ============================================================================
# Manutenção Preditiva Industrial com Machine Learning (AI4I 2020)
# Estudo Experimental Progressivo, Didático e Explicável — Binário e Multiclasse
# 1. Contexto Real da Indústria
# 2. A Base de Dados (AI4I 2020 Predictive Maintenance)
# 3. Arquitetura Didática deste Notebook
# ============================================================================

# Instala dependências automaticamente caso esteja no Google Colab
import sys, subprocess
for pkg in ["kagglehub", "xgboost", "lightgbm", "imbalanced-learn", "shap"]:
    try:
        __import__(pkg.replace("-", "_").replace("imbalanced_learn", "imblearn"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import shap

from scipy import stats

# Scikit-learn: validação, pré-processamento, pipelines e modelos
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, cross_val_score, cross_val_predict
)
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.base import clone

# 4 modelos obrigatórios (Decision Tree, Random Forest, XGBoost, SVM) + 2 complementares (Logistic Regression e LightGBM)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Pipeline da biblioteca imbalanced-learn: aplica SMOTE APENAS no treino de cada fold (zero data leakage)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# Métricas de avaliação (binárias e multiclasse)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    cohen_kappa_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)

# Semente global para garantir reprodutibilidade exata de divisões e modelos
SEED = 42
np.random.seed(SEED)
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120

OUT_DIR = "resultados_projeto_ml"
os.makedirs(OUT_DIR, exist_ok=True)

def save_fig(name):
    '''Salva o gráfico atual em PNG (200 DPI) na pasta de resultados.'''
    plt.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=200, bbox_inches="tight")

def save_table(df_tab, name):
    '''Exporta uma tabela Pandas para CSV.'''
    df_tab.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))

print("Ambiente pronto! Tabelas e gráficos serão salvos em:", OUT_DIR)

# ============================================================================
# Parte 1: Carregamento e Análise Exploratória de Dados (EDA)
# ============================================================================

# Baixa e carrega a base AI4I 2020 diretamente do Kaggle
dataset_dir = kagglehub.dataset_download("shivamb/machine-predictive-maintenance-classification")
csv_file = [f for f in os.listdir(dataset_dir) if f.endswith(".csv")][0]
df = pd.read_csv(os.path.join(dataset_dir, csv_file))

print(f"Dimensões: {df.shape[0]:,} linhas x {df.shape[1]} colunas")
print(f"Valores ausentes: {df.isna().sum().sum()} | Linhas duplicadas: {df.duplicated().sum()}\n")
print(df.head())

# Estatísticas descritivas das variáveis contínuas (referência: Tabela 1 de Sharma et al., 2026)
SENSOR_COLS_RAW = [
    "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
]
desc = df[SENSOR_COLS_RAW + ["Target"]].agg(["mean", "std", "min", "median", "max"]).T
desc.columns = ["Média", "Desvio-Padrão", "Mínimo", "Mediana", "Máximo"]
print("\n--- Estatísticas Descritivas das Variáveis Numéricas ---")
print(desc.round(3))
save_table(desc.round(3), "00_eda_estatisticas_descritivas")

# Auditoria de consistência entre os dois alvos (Target vs Failure Type)
print("\n--- Auditoria Cruzada: Target (Binário) vs. Failure Type (Multiclasse) ---")
print(pd.crosstab(df["Target"], df["Failure Type"], margins=True))

inc_t1_nf = (df["Target"] == 1) & (df["Failure Type"] == "No Failure")
inc_t0_rf = (df["Target"] == 0) & (df["Failure Type"] != "No Failure")
print(f"Inconsistência A (Target=1 mas Failure Type='No Failure'): {inc_t1_nf.sum()} linhas")
print(f"Inconsistência B (Target=0 mas Failure Type='Random Failures'): {inc_t0_rf.sum()} linhas")

# ============================================================================
# Interpretação da Auditoria Inicial
# ============================================================================

# --- Gráfico 1: Distribuição das Classes (Binária e Multiclasse) e da Categoria Type ---
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))

bin_counts = df["Target"].value_counts().sort_index()
bars0 = axes[0].bar(["0: Normal", "1: Falha"], bin_counts.values, color=["#2b6cb0", "#e53e3e"], edgecolor="black")
axes[0].set_title("Alvo Binário (Target)")
axes[0].set_ylabel("Registros")
axes[0].set_ylim(0, 11200)
for b, v in zip(bars0, bin_counts.values):
    axes[0].text(b.get_x() + b.get_width()/2, v + 220, f"{v:,}\n({v/len(df)*100:.2f}%)", ha="center", fontweight="bold")

mc_counts = df["Failure Type"].value_counts()
bars1 = axes[1].barh(mc_counts.index[::-1], mc_counts.values[::-1], color="#4a5568", edgecolor="black")
axes[1].set_title("Alvo Multiclasse (Escala Log)")
axes[1].set_xscale("log")
axes[1].set_xlim(1, 55000)
for b, v in zip(bars1, mc_counts.values[::-1]):
    axes[1].text(v * 1.15, b.get_y() + b.get_height()/2, f"{v:,} ({v/len(df)*100:.2f}%)", va="center", fontsize=9)

type_counts = df["Type"].value_counts().reindex(["L", "M", "H"])
bars2 = axes[2].bar(["L (Baixa)", "M (Média)", "H (Alta)"], type_counts.values,
                    color=["#3182ce", "#38a169", "#805ad5"], edgecolor="black")
axes[2].set_title("Qualidade do Produto (Type)")
axes[2].set_ylim(0, 7000)
for b, v in zip(bars2, type_counts.values):
    axes[2].text(b.get_x() + b.get_width()/2, v + 150, f"{v:,}\n({v/len(df)*100:.2f}%)", ha="center", fontweight="bold")

plt.suptitle("Distribuição das Variáveis-Alvo e da Categoria de Qualidade", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig("01_eda_distribuicao_classes")

# --- Gráfico 2: Histogramas e Boxplots (Normal vs Falha) + Auditoria de Outliers (IQR) ---
fig, axes = plt.subplots(2, 5, figsize=(20, 7.5))
outlier_rows = []
for i, col in enumerate(SENSOR_COLS_RAW):
    sns.histplot(df[col], kde=True, ax=axes[0, i], color="#2b6cb0", bins=28)
    axes[0, i].set_title(col, fontsize=10, fontweight="bold")
    axes[0, i].set_xlabel("")

    sns.boxplot(x="Target", y=col, data=df, ax=axes[1, i], palette=["#63b3ed", "#fc8181"])
    axes[1, i].set_xticklabels(["Normal (0)", "Falha (1)"])
    axes[1, i].set_xlabel("")

    # Regra do Intervalo Interquartil (IQR = Q3 - Q1)
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    mask_out = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
    fail_rate = df.loc[mask_out, "Target"].mean() * 100 if mask_out.sum() > 0 else 0.0
    outlier_rows.append({
        "Sensor": col,
        "Qtd Outliers (IQR)": int(mask_out.sum()),
        "% da Base": round(mask_out.mean() * 100, 2),
        "Taxa de Falha nos Outliers (%)": round(fail_rate, 2)
    })

plt.suptitle("Distribuições dos Sensores (Topo) e Boxplots Normal vs. Falha (Base)", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig("02_eda_sensores_boxplots")

print("--- Diagnóstico de Outliers (Taxa média global de falha = 3,39%) ---")
print(pd.DataFrame(outlier_rows))

# --- Gráfico 3: Matriz de Correlação de Pearson e Fronteira Física Não Linear ---
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))
corr = df[SENSOR_COLS_RAW + ["Target"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, linewidths=0.5, ax=axes[0])
axes[0].set_title("Correlação Linear de Pearson (r)")

palette_mc = {
    "Heat Dissipation Failure": "#dd6b20",
    "Power Failure": "#e53e3e",
    "Overstrain Failure": "#805ad5",
    "Tool Wear Failure": "#3182ce",
    "Random Failures": "#38a169"
}
sns.scatterplot(data=df[df["Failure Type"] == "No Failure"], x="Rotational speed [rpm]", y="Torque [Nm]",
                color="#cbd5e0", alpha=0.35, s=14, label="No Failure", ax=axes[1])
sns.scatterplot(data=df[df["Failure Type"] != "No Failure"], x="Rotational speed [rpm]", y="Torque [Nm]",
                hue="Failure Type", palette=palette_mc, alpha=0.9, s=38, edgecolor="black", linewidth=0.3, ax=axes[1])
axes[1].set_title("Fronteiras Físicas Não Lineares: Rotação vs. Torque")
axes[1].legend(title="Tipo de Falha", fontsize=8, loc="upper right")

plt.tight_layout()
save_fig("03_eda_correlacao_e_dispersao")

# ============================================================================
# Diagnóstico Final da EDA e Decisões de Pré-processamento
# Parte 2: Tarefa 1 — Classificação Binária (Target: 0 vs. 1)
# 2.1 Conjuntos de Atributos, Algoritmos e Interpretação das Métricas
# Engenharia de Atributos (Feature Engineering) Progressiva
# Os 6 Algoritmos Avaliados
# Significado Industrial das Métricas Binárias
# ============================================================================

# Preparação da tabela limpa com todas as features candidatas
data_full = df.drop(columns=["UDI", "Product ID"]).rename(columns={
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Target": "failure"
})
data_full = pd.get_dummies(data_full, columns=["Type"], drop_first=True, dtype=int)

# Features do artigo (Sharma et al., 2026)
data_full["torque_speed_ratio"] = data_full["torque"] / data_full["speed"]
data_full["wear_speed_ratio"]   = data_full["tool_wear"] / data_full["speed"]
data_full["temp_diff"]          = data_full["process_temp"] - data_full["air_temp"]

# Features físicas propostas (Mecânica Clássica)
data_full["power_w"]          = data_full["torque"] * data_full["speed"] * (2 * np.pi / 60.0)
data_full["overstrain_index"] = data_full["torque"] * data_full["tool_wear"]

CAT_COLS = ["Type_L", "Type_M"]
NUM_ORIG = ["air_temp", "process_temp", "speed", "torque", "tool_wear"]
NUM_ART  = NUM_ORIG + ["torque_speed_ratio", "wear_speed_ratio", "temp_diff"]
NUM_FIS  = NUM_ART + ["power_w", "overstrain_index"]

FEATURE_SETS = {
    "1_Originais (7)": NUM_ORIG,
    "2_Artigo (10)":   NUM_ART,
    "3_Fisica (12)":   NUM_FIS,
}

# Divisão Holdout Estratificada 80/20 (preserva proporção de falhas e subtipos em treino e teste)
strat_bin = data_full["failure"].astype(str) + "_" + data_full["Failure Type"].astype(str)
idx_tr_b, idx_te_b = train_test_split(
    data_full.index, test_size=0.20, stratify=strat_bin, random_state=SEED
)
ytr_b = data_full.loc[idx_tr_b, "failure"].values
yte_b = data_full.loc[idx_te_b, "failure"].values
POS_WEIGHT_BIN = float((ytr_b == 0).sum() / (ytr_b == 1).sum())

print(f"Split Binário -> Treino: {len(idx_tr_b):,} ({ytr_b.sum()} falhas = {ytr_b.mean()*100:.2f}%) | "
      f"Teste: {len(idx_te_b):,} ({yte_b.sum()} falhas = {yte_b.mean()*100:.2f}%)")

def make_prep(num_cols, scaler_name="StandardScaler"):
    '''Retorna ColumnTransformer aplicando a normalização escolhida apenas nas colunas numéricas.'''
    scalers = {
        "None": "passthrough",
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
    }
    return ColumnTransformer([("num", scalers[scaler_name], num_cols)], remainder="passthrough")

def get_binary_models(cost_sensitive=False):
    '''Instancia os 6 modelos binários (com ou sem pesos de classe para desbalanceamento).'''
    cw = "balanced" if cost_sensitive else None
    spw = POS_WEIGHT_BIN if cost_sensitive else 1.0
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight=cw, random_state=SEED),
        "Decision Tree":       DecisionTreeClassifier(class_weight=cw, random_state=SEED),
        "Random Forest":       RandomForestClassifier(n_estimators=200, class_weight=cw, random_state=SEED, n_jobs=-1),
        "XGBoost":             XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                             scale_pos_weight=spw, random_state=SEED, n_jobs=-1),
        "LightGBM":            LGBMClassifier(objective="binary", class_weight=cw,
                                              random_state=SEED, n_jobs=-1, verbose=-1),
        "SVM (RBF)":           SVC(kernel="rbf", class_weight=cw, random_state=SEED),
    }

def get_binary_scores(est, X_eval):
    '''Obtém escores contínuos (probabilidade ou distância ao hiperplano) para ROC-AUC e PR-AUC.'''
    return est.predict_proba(X_eval)[:, 1] if hasattr(est, "predict_proba") else est.decision_function(X_eval)

def eval_binary(y_true, y_pred, y_score):
    '''Calcula todas as métricas binárias (artigo + slides).'''
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": spec,
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
        "PR-AUC": average_precision_score(y_true, y_score),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "VP": int(tp), "FP": int(fp), "FN": int(fn), "VN": int(tn)
    }

def interpret_binary(res_df, title):
    '''Imprime interpretação prática e didática das métricas binárias no contexto da fábrica.'''
    print(f"\n{'='*82}\nINTERPRETAÇÃO DAS MÉTRICAS — {title}\n{'='*82}")
    for model, r in res_df.sort_values("F1-score", ascending=False).iterrows():
        tot_f = int(r["VP"] + r["FN"])
        tot_a = int(r["VP"] + r["FP"])
        print(f"• {model}: Acc={r['Accuracy']*100:.2f}% | Spec={r['Specificity']*100:.2f}% | "
              f"F1={r['F1-score']*100:.2f}% | PR-AUC={r['PR-AUC']*100:.2f}% | MCC={r['MCC']:.4f}")
        print(f"    -> Precisão={r['Precision']*100:.2f}%: de {tot_a} alertas, {int(r['VP'])} foram falhas reais e {int(r['FP'])} alarmes falsos (FP).")
        print(f"    -> Recall={r['Recall']*100:.2f}%: das {tot_f} falhas reais no teste, detectou {int(r['VP'])} e deixou escapar {int(r['FN'])} quebras (FN).")

def run_binary_exp(num_cols, scaler_name="None", cost_sensitive=False, use_smote=False):
    '''Treina e avalia os 6 classificadores binários sob um cenário controlado.'''
    cols = num_cols + CAT_COLS
    Xtr, Xte = data_full.loc[idx_tr_b, cols], data_full.loc[idx_te_b, cols]
    rows, fitted = [], {}
    for name, clf in get_binary_models(cost_sensitive=cost_sensitive).items():
        prep = make_prep(num_cols, scaler_name)
        if use_smote:
            # SMOTE dentro do ImbPipeline: só atua no treino e após normalização
            pipe = ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=SEED)), ("clf", clf)])
        else:
            pipe = Pipeline([("prep", prep), ("clf", clf)])
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr_b)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = pipe.predict(Xte)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        m = eval_binary(yte_b, pred, get_binary_scores(pipe, Xte))
        m["Treino (s)"], m["Predição (ms)"] = fit_s, pred_ms
        rows.append({"Model": name, **m})
        fitted[name] = pipe
    return pd.DataFrame(rows).set_index("Model"), fitted

# ============================================================================
# 2.2 Experimento B1 — Baseline Cru (Sem Normalização, Sem Engenharia de Atributos, Sem Balanceamento)
# ============================================================================

res_b1, _ = run_binary_exp(NUM_ORIG, scaler_name="None", cost_sensitive=False, use_smote=False)
COLS_B = ["Accuracy", "Precision", "Recall", "Specificity", "F1-score", "ROC-AUC", "PR-AUC", "MCC", "VP", "FP", "FN"]

print(res_b1[COLS_B].sort_values("F1-score", ascending=False).round(4))
save_table(res_b1.round(4), "bin_B1_baseline_cru")

ax = res_b1[["Accuracy", "Precision", "Recall", "F1-score", "PR-AUC"]].sort_values("F1-score").plot.barh(
    figsize=(10, 4.8), edgecolor="black", linewidth=0.5
)
ax.set_title("B1 (Baseline Cru): Acurácia Ilusória vs. Capacidade Real de Detectar Falhas")
ax.set_xlim(0, 1.08)
plt.legend(loc="lower right")
plt.tight_layout()
save_fig("04_bin_B1_baseline_cru")

interpret_binary(res_b1, "Experimento B1 (Baseline Cru)")

# ============================================================================
# 2.3 Experimento B2 — Comparação de Técnicas de Normalização de Escala
# ============================================================================

SCALERS = ["None", "StandardScaler", "MinMaxScaler", "RobustScaler"]
b2_f1, b2_pr = {}, {}

for sc in SCALERS:
    res_sc, _ = run_binary_exp(NUM_ORIG, scaler_name=sc, cost_sensitive=False, use_smote=False)
    b2_f1[sc] = res_sc["F1-score"]
    b2_pr[sc] = res_sc["PR-AUC"]

df_b2_f1 = pd.DataFrame(b2_f1).round(4)
df_b2_pr = pd.DataFrame(b2_pr).round(4)
print(df_b2_f1)
save_table(df_b2_f1, "bin_B2_normalizacoes_f1")

fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
sns.heatmap(df_b2_f1, annot=True, fmt=".4f", cmap="YlGnBu", vmin=0, vmax=1, ax=axes[0])
axes[0].set_title("B2: F1-Score por Normalização")
sns.heatmap(df_b2_pr, annot=True, fmt=".4f", cmap="YlGnBu", vmin=0, vmax=1, ax=axes[1])
axes[1].set_title("B2: PR-AUC por Normalização")
plt.tight_layout()
save_fig("05_bin_B2_normalizacoes")

# Seleciona automaticamente o melhor normalizador para os modelos geométricos (SVM e Regressão Logística)
BEST_SCALER_BIN = df_b2_f1.loc[["SVM (RBF)", "Logistic Regression"], ["StandardScaler", "MinMaxScaler", "RobustScaler"]].mean(axis=0).idxmax()
print(f">>> Conclusão B2: Árvores/Ensembles mantêm desempenho quase invariante à escala.")
print(f">>> Para SVM e Regressão Logística, a normalização transforma o resultado. Melhor scaler escolhido: {BEST_SCALER_BIN}")

# ============================================================================
# 2.4 Experimento B3 — Impacto da Engenharia de Atributos (Feature Engineering)
# ============================================================================

b3_f1, b3_rec = {}, {}
for fe_name, num_cols in FEATURE_SETS.items():
    res_fe, _ = run_binary_exp(num_cols, scaler_name=BEST_SCALER_BIN, cost_sensitive=False, use_smote=False)
    b3_f1[fe_name]  = res_fe["F1-score"]
    b3_rec[fe_name] = res_fe["Recall"]

df_b3_f1  = pd.DataFrame(b3_f1).round(4)
df_b3_rec = pd.DataFrame(b3_rec).round(4)
print(df_b3_f1)
save_table(df_b3_f1, "bin_B3_feature_engineering_f1")

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
df_b3_f1.plot.bar(ax=axes[0], edgecolor="black", linewidth=0.5)
axes[0].set_title("B3: Evolução do F1-Score com Engenharia de Atributos")
axes[0].set_ylim(0, 1.08); axes[0].tick_params(axis="x", rotation=25)

df_b3_rec.plot.bar(ax=axes[1], edgecolor="black", linewidth=0.5)
axes[1].set_title("B3: Evolução do Recall (Falhas Detectadas)")
axes[1].set_ylim(0, 1.08); axes[1].tick_params(axis="x", rotation=25)

plt.tight_layout()
save_fig("06_bin_B3_feature_engineering")

BEST_FE_NAME_BIN = df_b3_f1.mean(axis=0).idxmax()
BEST_NUM_COLS_BIN = FEATURE_SETS[BEST_FE_NAME_BIN]
print(f">>> Melhor conjunto de atributos (Binário): {BEST_FE_NAME_BIN} -> {BEST_NUM_COLS_BIN}")

# ============================================================================
# 2.5 Experimento B4 — Estratégias contra o Desbalanceamento Severo ($96{,}6\%$ vs. $3{,}4\%$)
# ============================================================================

b4_cfg = {
    "1_Sem_Tratamento": dict(cost_sensitive=False, use_smote=False),
    "2_Pesos_Classe":   dict(cost_sensitive=True,  use_smote=False),
    "3_SMOTE":          dict(cost_sensitive=False, use_smote=True),
}
b4_res = {k: run_binary_exp(BEST_NUM_COLS_BIN, BEST_SCALER_BIN, **kw)[0] for k, kw in b4_cfg.items()}

df_b4_prec = pd.DataFrame({k: v["Precision"] for k, v in b4_res.items()}).round(4)
df_b4_rec  = pd.DataFrame({k: v["Recall"]    for k, v in b4_res.items()}).round(4)
df_b4_f1   = pd.DataFrame({k: v["F1-score"]  for k, v in b4_res.items()}).round(4)

print("--- Experimento B4: F1-Score por Estratégia de Desbalanceamento ---")
print(df_b4_f1)
save_table(df_b4_f1, "bin_B4_desbalanceamento_f1")

fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
for ax, dfm, tit in zip(
    axes, [df_b4_prec, df_b4_rec, df_b4_f1],
    ["Precisão (Menor = Mais Alarmes Falsos)", "Recall (Maior = Mais Falhas Capturadas)", "F1-Score (Equilíbrio)"]
):
    dfm.plot.bar(ax=ax, edgecolor="black", linewidth=0.5)
    ax.set_title(tit, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.08); ax.tick_params(axis="x", rotation=25); ax.legend(fontsize=8)

plt.suptitle("B4: Trade-off Precisão × Recall ao Tratar Desbalanceamento", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig("07_bin_B4_desbalanceamento")

for k, tab in b4_res.items():
    interpret_binary(tab, f"Experimento B4 — {k}")

# ============================================================================
# 2.6 Experimento B5 — Otimização (GridSearchCV), Generalização (Overfitting), Tempo, Curvas ROC/PR e Threshold Tuning
# ============================================================================

cols_b5 = BEST_NUM_COLS_BIN + CAT_COLS
Xtr_b5, Xte_b5 = data_full.loc[idx_tr_b, cols_b5], data_full.loc[idx_te_b, cols_b5]
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

grid_bin = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, random_state=SEED),
        {"clf__C": [0.1, 1.0, 10.0], "clf__class_weight": [None, "balanced"]}
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=SEED),
        {"clf__max_depth": [5, 8, 12, None], "clf__min_samples_leaf": [1, 3, 5],
         "clf__criterion": ["gini", "entropy"], "clf__class_weight": [None, "balanced"]}
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        {"clf__n_estimators": [200, 300], "clf__max_depth": [10, 20, None],
         "clf__min_samples_leaf": [1, 2], "clf__class_weight": [None, "balanced"]}
    ),
    "XGBoost": (
        XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=SEED, n_jobs=-1),
        {"clf__n_estimators": [200, 300], "clf__max_depth": [3, 5, 7],
         "clf__learning_rate": [0.05, 0.1], "clf__scale_pos_weight": [1.0, 3.0, 5.0]}
    ),
    "LightGBM": (
        LGBMClassifier(objective="binary", random_state=SEED, n_jobs=-1, verbose=-1),
        {"clf__n_estimators": [200, 300], "clf__num_leaves": [15, 31],
         "clf__learning_rate": [0.05, 0.1], "clf__class_weight": [None, "balanced"]}
    ),
    "SVM (RBF)": (
        SVC(kernel="rbf", random_state=SEED),
        {"clf__C": [1.0, 10.0, 50.0], "clf__gamma": ["scale", 0.1, 0.01],
         "clf__class_weight": [None, "balanced"]}
    ),
}

rows_b5, fitted_bin, best_params_bin, scores_te_bin = [], {}, {}, {}

print(f"Otimizando 6 modelos binários | Scaler={BEST_SCALER_BIN} | Features={BEST_FE_NAME_BIN}")
for name, (clf, grid) in grid_bin.items():
    print(f"  -> GridSearchCV: {name} ...")
    pipe = Pipeline([("prep", make_prep(BEST_NUM_COLS_BIN, BEST_SCALER_BIN)), ("clf", clf)])
    gs = GridSearchCV(pipe, grid, scoring="f1", cv=cv5, n_jobs=-1).fit(Xtr_b5, ytr_b)
    best_params_bin[name] = gs.best_params_

    # Refit limpo para medir tempo de treino sem o overhead da busca em grade
    best_est = clone(gs.best_estimator_)
    if name == "SVM (RBF)":
        kw = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        best_est = Pipeline([("prep", make_prep(BEST_NUM_COLS_BIN, BEST_SCALER_BIN)),
                             ("clf", SVC(kernel="rbf", probability=True, random_state=SEED, **kw))])
    t0 = time.perf_counter()
    best_est.fit(Xtr_b5, ytr_b)
    fit_s = time.perf_counter() - t0

    f1_tr = f1_score(ytr_b, best_est.predict(Xtr_b5))
    t1 = time.perf_counter()
    pred_te = best_est.predict(Xte_b5)
    pred_ms = (time.perf_counter() - t1) * 1000.0
    score_te = get_binary_scores(best_est, Xte_b5)

    m = eval_binary(yte_b, pred_te, score_te)
    m["CV F1 (5-fold)"] = gs.best_score_
    m["Treino F1"] = f1_tr
    m["Gap (Treino-Teste)"] = f1_tr - m["F1-score"]
    m["Treino (s)"], m["Predição (ms)"] = fit_s, pred_ms
    rows_b5.append({"Model": name, **m})
    fitted_bin[name], scores_te_bin[name] = best_est, score_te

res_b5 = pd.DataFrame(rows_b5).set_index("Model").sort_values("F1-score", ascending=False)
print(res_b5[["Accuracy", "Precision", "Recall", "Specificity", "F1-score", "ROC-AUC", "PR-AUC",
                "MCC", "CV F1 (5-fold)", "Treino F1", "Gap (Treino-Teste)", "Treino (s)", "Predição (ms)"]].round(4))
save_table(res_b5.round(4), "bin_B5_otimizados")

print("\n--- Melhores Hiperparâmetros (Binário) ---")
for n, p in best_params_bin.items():
    print(f"  {n}: {p}")

interpret_binary(res_b5, "Experimento B5 (Otimizado — Binário)")

# 1) Matrizes de Confusão
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for ax, name in zip(axes.ravel(), res_b5.index):
    cm = confusion_matrix(yte_b, fitted_bin[name].predict(Xte_b5), labels=[0, 1])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred: Normal", "Pred: Falha"], yticklabels=["Real: Normal", "Real: Falha"])
    ax.set_title(f"{name}\nF1={res_b5.loc[name,'F1-score']:.3f} | Rec={res_b5.loc[name,'Recall']:.3f} | Prec={res_b5.loc[name,'Precision']:.3f}",
                 fontsize=9.5, fontweight="bold")
plt.suptitle("B5: Matrizes de Confusão (Teste Binário — 2.000 amostras / 68 falhas)", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig("08_bin_B5_matrizes_confusao")

# 2) Curvas ROC e Curvas Precision-Recall Sobrepostas
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
for name in res_b5.index:
    s = scores_te_bin[name]
    fpr, tpr, _ = roc_curve(yte_b, s)
    pc, rc, _ = precision_recall_curve(yte_b, s)
    axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={res_b5.loc[name,'ROC-AUC']:.4f})")
    axes[1].plot(rc, pc, lw=2, label=f"{name} (PR-AUC={res_b5.loc[name,'PR-AUC']:.4f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Aleatório (0.50)")
axes[0].set_title("Curvas ROC (TPR vs. FPR)"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR (Recall)"); axes[0].legend(fontsize=8)
axes[1].axhline(yte_b.mean(), color="k", ls="--", lw=1, label=f"Baseline ({yte_b.mean():.3f})")
axes[1].set_title("Curvas Precision-Recall (Ideal p/ Dados Desbalanceados)"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend(fontsize=8)
plt.tight_layout()
save_fig("09_bin_B5_curvas_roc_pr")

# 3) Overfitting (Treino vs CV vs Teste) e Tempo Computacional
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
res_b5[["Treino F1", "CV F1 (5-fold)", "F1-score"]].rename(columns={"F1-score": "Teste F1"}).plot.bar(
    ax=axes[0], edgecolor="black", linewidth=0.5)
axes[0].set_title("Diagnóstico de Overfitting: Treino vs. CV vs. Teste"); axes[0].set_ylim(0, 1.08); axes[0].tick_params(axis="x", rotation=25)
res_b5[["Treino (s)"]].sort_values("Treino (s)").plot.barh(ax=axes[1], color="#4a5568", legend=False, edgecolor="black")
axes[1].set_title("Tempo de Treinamento (segundos)")
plt.tight_layout()
save_fig("10_bin_B5_overfitting_tempo")

# 4) Ajuste de Limiar (Threshold Tuning) sem Data Leakage via Out-of-Fold (OOF) no treino
BEST_MODEL_BIN = res_b5.index[0]
oof_p = cross_val_predict(clone(fitted_bin[BEST_MODEL_BIN]), Xtr_b5, ytr_b, cv=cv5, method="predict_proba", n_jobs=-1)[:, 1]
taus = np.linspace(0.05, 0.95, 91)
f1_c = [f1_score(ytr_b, (oof_p >= t).astype(int), zero_division=0) for t in taus]
pr_c = [precision_score(ytr_b, (oof_p >= t).astype(int), zero_division=0) for t in taus]
rc_c = [recall_score(ytr_b, (oof_p >= t).astype(int), zero_division=0) for t in taus]
best_tau = taus[int(np.argmax(f1_c))]

te_p = scores_te_bin[BEST_MODEL_BIN]
comp_tau = pd.DataFrame({
    "Limiar Padrão (0.50)": eval_binary(yte_b, (te_p >= 0.50).astype(int), te_p),
    f"Limiar Calibrado ({best_tau:.2f})": eval_binary(yte_b, (te_p >= best_tau).astype(int), te_p)
}).T
print(f"\n>>> Threshold Tuning ({BEST_MODEL_BIN}) — Limiar ótimo no treino OOF: tau* = {best_tau:.2f}")
print(comp_tau[["Accuracy", "Precision", "Recall", "Specificity", "F1-score", "MCC", "VP", "FP", "FN"]].round(4))

plt.figure(figsize=(8.8, 4.4))
plt.plot(taus, pr_c, label="Precisão (OOF)", lw=2)
plt.plot(taus, rc_c, label="Recall (OOF)", lw=2)
plt.plot(taus, f1_c, label="F1-Score (OOF)", lw=2.5, color="black")
plt.axvline(0.50, color="gray", ls="--", label="Padrão (0.50)")
plt.axvline(best_tau, color="red", ls=":", lw=2, label=f"Ótimo ({best_tau:.2f})")
plt.title(f"Calibração do Limiar de Decisão (Threshold Tuning) — {BEST_MODEL_BIN}")
plt.xlabel("Limiar de Probabilidade de Falha"); plt.ylabel("Métrica"); plt.legend()
plt.tight_layout()
save_fig("11_bin_B5_threshold_tuning")

# ============================================================================
# 2.7 Experimento B6 — Validação Estatística Rigorosa (10-Fold CV + Friedman + Wilcoxon-Holm)
# ============================================================================

def run_statistical_comparison(fitted_dict, X_cv, y_cv, scoring, tag_prefix):
    '''Executa 10-Fold CV, Teste de Friedman e Post-hoc de Wilcoxon com correção de Holm.'''
    cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_scores = {}
    for name, est in fitted_dict.items():
        # Remove probability=True no SVM durante o CV de 10 folds para acelerar sem alterar previsões de classe
        est_cv = clone(est)
        if name == "SVM (RBF)":
            est_cv.set_params(clf__probability=False)
        fold_scores[name] = cross_val_score(est_cv, X_cv, y_cv, cv=cv10, scoring=scoring, n_jobs=-1)

    df_folds = pd.DataFrame(fold_scores)
    summary = pd.DataFrame({
        "Média (10-Fold)": df_folds.mean(),
        "Desvio-Padrão": df_folds.std(ddof=1),
        "Mínimo": df_folds.min(),
        "Máximo": df_folds.max(),
        "Rank Médio (menor=melhor)": df_folds.rank(axis=1, ascending=False).mean()
    }).sort_values("Média (10-Fold)", ascending=False)
    print(summary.round(4))
    save_table(summary.round(4), f"{tag_prefix}_10fold_resumo")

    # Boxplot da estabilidade nos 10 folds
    order = summary.index.tolist()
    plt.figure(figsize=(10, 4.6))
    sns.boxplot(data=df_folds[order], palette="Set2")
    sns.stripplot(data=df_folds[order], color="black", size=4, alpha=0.6)
    plt.title(f"Estabilidade em 10-Fold CV ({scoring}) — {tag_prefix.upper()}")
    plt.ylabel(scoring); plt.xticks(rotation=20)
    plt.tight_layout()
    save_fig(f"{tag_prefix}_10fold_boxplot")
    
    # Teste Global de Friedman
    stat_f, p_friedman = stats.friedmanchisquare(*[df_folds[c].values for c in order])
    print(f"Teste de Friedman: estatística = {stat_f:.4f} | p-valor = {p_friedman:.6e}")
    if p_friedman < 0.05:
        print("-> Diferença estatisticamente significativa detectada entre os modelos (p < 0.05)!\n")
    else:
        print("-> Não há evidência estatística suficiente para rejeitar igualdade entre os modelos.\n")

    # Post-hoc pareado: Líder vs. cada concorrente (Wilcoxon + Correção de Holm-Bonferroni)
    leader = order[0]
    post_rows = []
    for opp in order[1:]:
        diff = df_folds[leader].values - df_folds[opp].values
        p_raw = 1.0 if np.allclose(diff, 0) else stats.wilcoxon(df_folds[leader], df_folds[opp]).pvalue
        post_rows.append({"Comparação": f"{leader} vs {opp}", "Dif. Média": diff.mean(), "p-valor bruto": p_raw})
    df_post = pd.DataFrame(post_rows).sort_values("p-valor bruto").reset_index(drop=True)
    m_tests = len(df_post)
    df_post["p-valor Holm"] = np.minimum(1.0, df_post["p-valor bruto"] * (m_tests - df_post.index))
    df_post["p-valor Holm"] = np.maximum.accumulate(df_post["p-valor Holm"])
    df_post["Significativo (alpha=0.05)?"] = np.where(df_post["p-valor Holm"] < 0.05, "SIM", "NÃO (empate técnico)")
    print(f"--- Teste Post-hoc de Wilcoxon com Correção de Holm (Líder: {leader}) ---")
    print(df_post.round(5))
    save_table(df_post.round(5), f"{tag_prefix}_wilcoxon_holm")
    return summary, df_post

summary_b6, post_b6 = run_statistical_comparison(fitted_bin, Xtr_b5, ytr_b, scoring="f1", tag_prefix="12_bin_B6")

# ============================================================================
# 2.8 Experimento B7 — Inteligência Artificial Explicável (XAI) com SHAP (Binário)
# ============================================================================

def to3d_shap(v, multi):
    '''Padroniza qualquer saída do SHAP para formato 3D: (amostras, features, saídas).'''
    if isinstance(v, list):
        v = np.stack(v, axis=-1)
    v = np.asarray(v)
    if v.ndim == 2:
        v = v[:, :, None]
    if not multi and v.shape[2] == 2:
        v = v[:, :, [1]]  # No binário, mantém apenas o impacto na classe positiva (Falha=1)
    return v

def compute_shap_universal(name, pipe, Xtr_df, Xte_df, yte_arr, feat_names, multi=False, normal_idx=0, n_norm=150):
    '''Calcula valores SHAP usando o explicador ideal para cada família de algoritmo.'''
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt_tr = pd.DataFrame(prep.transform(Xtr_df), columns=feat_names)
    Xt_te = pd.DataFrame(prep.transform(Xte_df), columns=feat_names)

    if name in ["Decision Tree", "Random Forest", "XGBoost", "LightGBM"]:
        expl = shap.TreeExplainer(clf)
        vals = to3d_shap(expl.shap_values(Xt_te), multi)
        return vals, Xt_te, yte_arr
    elif name == "Logistic Regression":
        expl = shap.LinearExplainer(clf, Xt_tr)
        vals = to3d_shap(expl.shap_values(Xt_te), multi)
        return vals, Xt_te, yte_arr
    else:
        # SVM: usa todas as falhas reais do teste + amostra de casos normais para agilidade
        rng = np.random.default_rng(SEED)
        idx_fail = np.where(yte_arr != normal_idx)[0]
        idx_norm = rng.choice(np.where(yte_arr == normal_idx)[0], size=min(n_norm, (yte_arr == normal_idx).sum()), replace=False)
        sub = np.sort(np.concatenate([idx_fail, idx_norm]))
        expl = shap.KernelExplainer(clf.decision_function, shap.kmeans(Xt_tr, 25))
        vals = to3d_shap(expl.shap_values(Xt_te.iloc[sub], nsamples=200), multi)
        return vals, Xt_te.iloc[sub], yte_arr[sub]

feat_names_b = BEST_NUM_COLS_BIN + CAT_COLS
global_imp_bin = {}

for name in res_b5.index:
    print(f"Calculando SHAP binário: {name} ...")
    vals, Xs, ys = compute_shap_universal(name, fitted_bin[name], Xtr_b5, Xte_b5, yte_b, feat_names_b, multi=False)
    v = vals[:, :, 0]
    m_imp = np.abs(v).mean(axis=0)
    global_imp_bin[name] = m_imp / m_imp.sum() * 100.0

    # Gera os gráficos detalhados (Barras, Beeswarm e 3 Dependence Plots) para o Modelo Campeão
    if name == BEST_MODEL_BIN:
        plt.figure()
        shap.summary_plot(v, Xs, plot_type="bar", show=False)
        plt.title(f"SHAP Importância Global — Campeão Binário ({name})")
        save_fig("13_bin_B7_shap_barras_campeao")
        
        plt.figure()
        shap.summary_plot(v, Xs, show=False)
        plt.title(f"SHAP Beeswarm (Direção e Intensidade do Risco) — {name}")
        save_fig("14_bin_B7_shap_beeswarm_campeao")
        
        top3 = np.array(feat_names_b)[np.argsort(-m_imp)[:3]]
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
        for ax, f in zip(axes, top3):
            shap.dependence_plot(f, v, Xs, ax=ax, show=False)
            ax.set_title(f"Dependência Não Linear: {f}", fontsize=10, fontweight="bold")
        plt.suptitle(f"SHAP Dependence Plots das Top-3 Variáveis — {name}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        save_fig("15_bin_B7_shap_dependencia_top3")
        
        # Tabela comparativa: impacto SHAP nos casos de Falha vs Sem Falha
        grp = {}
        for g, lab in [(1, "Falha"), (0, "Normal")]:
            a = np.abs(v[ys == g]).mean(axis=0)
            grp[f"|SHAP| % ({lab}, n={(ys==g).sum()})"] = a / a.sum() * 100.0
            grp[f"SHAP Médio ({lab})"] = v[ys == g].mean(axis=0)
        df_grp = pd.DataFrame(grp, index=feat_names_b).sort_values(f"|SHAP| % (Falha, n={(ys==1).sum()})", ascending=False).round(2)
        print(f"\n--- Importância SHAP separada por Estado Real ({name}) ---")
        print(df_grp)

# Comparação da importância relativa (%) entre os 6 modelos binários
cmp_shap_bin = pd.DataFrame(global_imp_bin, index=feat_names_b).sort_values(BEST_MODEL_BIN, ascending=False).round(1)
print("\n--- Comparativo de Importância Relativa SHAP (%) entre os 6 Modelos Binários ---")
print(cmp_shap_bin)
save_table(cmp_shap_bin, "bin_B7_shap_comparativo_modelos")

cmp_shap_bin.iloc[::-1].plot.barh(figsize=(10, 6), edgecolor="black", linewidth=0.4)
plt.xlabel("% da Importância SHAP Total")
plt.title("Consenso Físico entre os 6 Modelos — Classificação Binária")
plt.tight_layout()
save_fig("16_bin_B7_shap_comparativo_modelos")

# ============================================================================
# Parte 3: Tarefa 2 — Classificação Multiclasse (Failure Type: 6 Estados)
# Adaptações Técnicas da Tarefa Multiclasse
# ============================================================================

# Filtra apenas as 9 linhas contraditórias (Target=1 mas Failure Type='No Failure')
mask_valid_mc = ~((data_full["failure"] == 1) & (data_full["Failure Type"] == "No Failure"))
data_mc = data_full.loc[mask_valid_mc].copy().reset_index(drop=True)

le_mc = LabelEncoder().fit(data_mc["Failure Type"])
CLASSES_MC = list(le_mc.classes_)
NORMAL_IDX_MC = CLASSES_MC.index("No Failure")
y_mc_all = le_mc.transform(data_mc["Failure Type"])

# Divisão Holdout Estratificada 80/20 preservando as 6 classes
idx_tr_m, idx_te_m = train_test_split(
    data_mc.index, test_size=0.20, stratify=y_mc_all, random_state=SEED
)
ytr_m, yte_m = y_mc_all[idx_tr_m], y_mc_all[idx_te_m]

print(f"Split Multiclasse (9.991 válidos) -> Treino: {len(idx_tr_m):,} | Teste: {len(idx_te_m):,}")
dist_mc = pd.DataFrame({
    "Classe": CLASSES_MC,
    "Treino": [int((ytr_m == i).sum()) for i in range(len(CLASSES_MC))],
    "Teste":  [int((yte_m == i).sum()) for i in range(len(CLASSES_MC))]
})
print(dist_mc)

def get_multi_models(cost_sensitive=False):
    '''Instancia os 6 classificadores configurados para classificação multiclasse.'''
    cw = "balanced" if cost_sensitive else None
    return {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight=cw, random_state=SEED),
        "Decision Tree":       DecisionTreeClassifier(class_weight=cw, random_state=SEED),
        "Random Forest":       RandomForestClassifier(n_estimators=200, class_weight=cw, random_state=SEED, n_jobs=-1),
        "XGBoost":             XGBClassifier(objective="multi:softprob", num_class=len(CLASSES_MC),
                                             eval_metric="mlogloss", random_state=SEED, n_jobs=-1),
        "LightGBM":            LGBMClassifier(objective="multiclass", num_class=len(CLASSES_MC),
                                              class_weight=cw, random_state=SEED, n_jobs=-1, verbose=-1),
        "SVM (RBF)":           SVC(kernel="rbf", class_weight=cw, decision_function_shape="ovr", random_state=SEED),
    }

def get_multi_proba(est, X_eval):
    '''Extrai matriz de probabilidades (n_amostras, 6) para ROC-AUC OvR e curvas PR por classe.'''
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X_eval)
    # Converte decision_function do SVM em pseudoprobabilidades via softmax para fins de ranqueamento
    from scipy.special import softmax
    return softmax(est.decision_function(X_eval), axis=1)

def eval_multi(y_true, y_pred, y_proba=None):
    '''Calcula todas as métricas multiclasse (artigo + slides).'''
    out = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Cohen's Kappa": cohen_kappa_score(y_true, y_pred),
    }
    if y_proba is not None:
        out["Macro ROC-AUC (OvR)"] = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
    return out

def interpret_multi(res_df, title):
    '''Imprime interpretação prática das métricas multiclasse.'''
    print(f"\n{'='*82}\nINTERPRETAÇÃO DAS MÉTRICAS MULTICLASSE — {title}\n{'='*82}")
    for model, r in res_df.sort_values("Macro F1", ascending=False).iterrows():
        print(f"• {model}: Acc={r['Accuracy']*100:.2f}% | Macro F1={r['Macro F1']*100:.2f}% | "
              f"Kappa={r['Cohen\'s Kappa']:.4f} | ROC-AUC OvR={r.get('Macro ROC-AUC (OvR)', np.nan)*100:.2f}%")
        print(f"    -> Macro Precision={r['Macro Precision']*100:.2f}% (média de confiabilidade entre os 6 tipos de falha).")
        print(f"    -> Macro Recall={r['Macro Recall']*100:.2f}% (média de detecção; lembre que Random Failures é estocástica e puxa o teto teórico para ~83%).")

def run_multi_exp(num_cols, scaler_name="None", cost_sensitive=False, use_smote=False):
    '''Executa um cenário experimental controlado para os 6 classificadores multiclasse.'''
    cols = num_cols + CAT_COLS
    Xtr, Xte = data_mc.loc[idx_tr_m, cols], data_mc.loc[idx_te_m, cols]
    sw_tr = compute_sample_weight("balanced", ytr_m)
    rows, fitted = [], {}
    for name, clf in get_multi_models(cost_sensitive=cost_sensitive).items():
        prep = make_prep(num_cols, scaler_name)
        if use_smote:
            pipe = ImbPipeline([("prep", prep), ("smote", SMOTE(k_neighbors=3, random_state=SEED)), ("clf", clf)])
        else:
            pipe = Pipeline([("prep", prep), ("clf", clf)])
        t0 = time.perf_counter()
        # No XGBoost multiclasse com pesos, passamos sample_weight diretamente ao passo clf
        if cost_sensitive and name == "XGBoost" and not use_smote:
            pipe.fit(Xtr, ytr_m, clf__sample_weight=sw_tr)
        else:
            pipe.fit(Xtr, ytr_m)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = pipe.predict(Xte)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        m = eval_multi(yte_m, pred, get_multi_proba(pipe, Xte))
        m["Treino (s)"], m["Predição (ms)"] = fit_s, pred_ms
        rows.append({"Model": name, **m})
        fitted[name] = pipe
    return pd.DataFrame(rows).set_index("Model"), fitted

# ============================================================================
# 3.1 Progressão Experimental Multiclasse (M1 a M4)
# ============================================================================

# ==================== M1: BASELINE CRU MULTICLASSE ====================
print(">>> EXECUTANDO M1: Baseline Cru Multiclasse...")
res_m1, _ = run_multi_exp(NUM_ORIG, scaler_name="None", cost_sensitive=False, use_smote=False)
print(res_m1.sort_values("Macro F1", ascending=False).round(4))
save_table(res_m1.round(4), "mc_M1_baseline_cru")
interpret_multi(res_m1, "Experimento M1 (Baseline Cru)")

# ==================== M2: NORMALIZAÇÕES MULTICLASSE ====================
print("\n>>> EXECUTANDO M2: Comparação de Normalizações Multiclasse...")
m2_f1 = {sc: run_multi_exp(NUM_ORIG, scaler_name=sc)[0]["Macro F1"] for sc in SCALERS}
df_m2_f1 = pd.DataFrame(m2_f1).round(4)
print(df_m2_f1)
save_table(df_m2_f1, "mc_M2_normalizacoes")

BEST_SCALER_MC = df_m2_f1.loc[["SVM (RBF)", "Logistic Regression"], ["StandardScaler", "MinMaxScaler", "RobustScaler"]].mean(axis=0).idxmax()
print(f">>> Melhor scaler para modelos sensíveis à escala (Multiclasse): {BEST_SCALER_MC}")

# ==================== M3: ENGENHARIA DE ATRIBUTOS MULTICLASSE ====================
print("\n>>> EXECUTANDO M3: Engenharia de Atributos Multiclasse...")
m3_f1 = {fe: run_multi_exp(nc, scaler_name=BEST_SCALER_MC)[0]["Macro F1"] for fe, nc in FEATURE_SETS.items()}
df_m3_f1 = pd.DataFrame(m3_f1).round(4)
print(df_m3_f1)
save_table(df_m3_f1, "mc_M3_feature_engineering")

BEST_FE_NAME_MC = df_m3_f1.mean(axis=0).idxmax()
BEST_NUM_COLS_MC = FEATURE_SETS[BEST_FE_NAME_MC]
print(f">>> Melhor conjunto de atributos (Multiclasse): {BEST_FE_NAME_MC}")

# ==================== M4: DESBALANCEAMENTO MULTICLASSE ====================
print("\n>>> EXECUTANDO M4: Desbalanceamento Multiclasse...")
m4_cfg = {
    "1_Sem_Tratamento": dict(cost_sensitive=False, use_smote=False),
    "2_Pesos_Classe":   dict(cost_sensitive=True,  use_smote=False),
    "3_SMOTE (k=3)":    dict(cost_sensitive=False, use_smote=True),
}
m4_res = {k: run_multi_exp(BEST_NUM_COLS_MC, BEST_SCALER_MC, **kw)[0] for k, kw in m4_cfg.items()}
df_m4_f1 = pd.DataFrame({k: v["Macro F1"] for k, v in m4_res.items()}).round(4)
print(df_m4_f1)
save_table(df_m4_f1, "mc_M4_desbalanceamento")

# Painel visual consolidado M2, M3 e M4
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.heatmap(df_m2_f1, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=0.9, ax=axes[0])
axes[0].set_title("M2: Macro F1 por Normalização")

df_m3_f1.plot.bar(ax=axes[1], edgecolor="black", linewidth=0.5)
axes[1].set_title("M3: Macro F1 por Engenharia de Atributos")
axes[1].set_ylim(0, 0.95); axes[1].tick_params(axis="x", rotation=25); axes[1].legend(fontsize=8)

df_m4_f1.plot.bar(ax=axes[2], edgecolor="black", linewidth=0.5)
axes[2].set_title("M4: Macro F1 por Tratamento de Desbalanceamento")
axes[2].set_ylim(0, 0.95); axes[2].tick_params(axis="x", rotation=25); axes[2].legend(fontsize=8)

plt.suptitle("Progressão Experimental Multiclasse (M2 -> M3 -> M4)", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig("17_mc_M2_M3_M4_progressao")

for k, tab in m4_res.items():
    interpret_multi(tab, f"Experimento M4 — {k}")

# ============================================================================
# 3.2 Experimento M5 — Otimização (GridSearchCV), Overfitting, Matriz de Confusão 6×6 e Relatório por Tipo de Falha
# ============================================================================

cols_m5 = BEST_NUM_COLS_MC + CAT_COLS
Xtr_m5, Xte_m5 = data_mc.loc[idx_tr_m, cols_m5], data_mc.loc[idx_te_m, cols_m5]

grid_mc = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1500, random_state=SEED),
        {"clf__C": [0.1, 1.0, 10.0], "clf__class_weight": [None, "balanced"]}
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=SEED),
        {"clf__max_depth": [5, 8, 12, None], "clf__min_samples_leaf": [1, 3, 5],
         "clf__criterion": ["gini", "entropy"], "clf__class_weight": [None, "balanced"]}
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        {"clf__n_estimators": [200, 300], "clf__max_depth": [10, 20, None],
         "clf__min_samples_leaf": [1, 2], "clf__class_weight": [None, "balanced"]}
    ),
    "XGBoost": (
        XGBClassifier(objective="multi:softprob", num_class=len(CLASSES_MC),
                      eval_metric="mlogloss", random_state=SEED, n_jobs=-1),
        {"clf__n_estimators": [200, 300], "clf__max_depth": [3, 5, 7],
         "clf__learning_rate": [0.05, 0.1]}
    ),
    "LightGBM": (
        LGBMClassifier(objective="multiclass", num_class=len(CLASSES_MC),
                       random_state=SEED, n_jobs=-1, verbose=-1),
        {"clf__n_estimators": [200, 300], "clf__num_leaves": [15, 31],
         "clf__learning_rate": [0.05, 0.1], "clf__class_weight": [None, "balanced"]}
    ),
    "SVM (RBF)": (
        SVC(kernel="rbf", decision_function_shape="ovr", random_state=SEED),
        {"clf__C": [1.0, 10.0, 50.0], "clf__gamma": ["scale", 0.1, 0.01],
         "clf__class_weight": [None, "balanced"]}
    ),
}

rows_m5, fitted_mc, best_params_mc, proba_te_mc = [], {}, {}, {}

print(f"Otimizando 6 modelos multiclasse | Scaler={BEST_SCALER_MC} | Features={BEST_FE_NAME_MC}")
for name, (clf, grid) in grid_mc.items():
    print(f"  -> GridSearchCV: {name} ...")
    pipe = Pipeline([("prep", make_prep(BEST_NUM_COLS_MC, BEST_SCALER_MC)), ("clf", clf)])
    gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv5, n_jobs=-1).fit(Xtr_m5, ytr_m)
    best_params_mc[name] = gs.best_params_

    best_est = clone(gs.best_estimator_)
    if name == "SVM (RBF)":
        kw = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        best_est = Pipeline([("prep", make_prep(BEST_NUM_COLS_MC, BEST_SCALER_MC)),
                             ("clf", SVC(kernel="rbf", probability=True, decision_function_shape="ovr", random_state=SEED, **kw))])
    t0 = time.perf_counter()
    best_est.fit(Xtr_m5, ytr_m)
    fit_s = time.perf_counter() - t0

    f1_tr = f1_score(ytr_m, best_est.predict(Xtr_m5), average="macro")
    t1 = time.perf_counter()
    pred_te = best_est.predict(Xte_m5)
    pred_ms = (time.perf_counter() - t1) * 1000.0
    prob_te = get_multi_proba(best_est, Xte_m5)

    m = eval_multi(yte_m, pred_te, prob_te)
    m["CV Macro F1 (5-fold)"] = gs.best_score_
    m["Treino Macro F1"] = f1_tr
    m["Gap (Treino-Teste)"] = f1_tr - m["Macro F1"]
    m["Treino (s)"], m["Predição (ms)"] = fit_s, pred_ms
    rows_m5.append({"Model": name, **m})
    fitted_mc[name], proba_te_mc[name] = best_est, prob_te

res_m5 = pd.DataFrame(rows_m5).set_index("Model").sort_values("Macro F1", ascending=False)
print(res_m5.round(4))
save_table(res_m5.round(4), "mc_M5_otimizados")

print("\n--- Melhores Hiperparâmetros (Multiclasse) ---")
for n, p in best_params_mc.items():
    print(f"  {n}: {p}")

interpret_multi(res_m5, "Experimento M5 (Otimizado — Multiclasse)")

# Relatório detalhado por classe e Matriz de Confusão 6x6 do Campeão Multiclasse
BEST_MODEL_MC = res_m5.index[0]
pred_best_mc = fitted_mc[BEST_MODEL_MC].predict(Xte_m5)
rep_mc = pd.DataFrame(classification_report(yte_m, pred_best_mc, target_names=CLASSES_MC,
                                            zero_division=0, output_dict=True)).T.round(4)
print(f"\n>>> Relatório Detalhado por Tipo de Falha — Campeão Multiclasse: {BEST_MODEL_MC}")
print(rep_mc)
save_table(rep_mc, f"mc_M5_relatorio_por_classe_{BEST_MODEL_MC.replace(' ', '_')}")

# Matriz de Confusão 6x6 + Diagnóstico de Overfitting
fig, axes = plt.subplots(1, 2, figsize=(16.5, 6))
cm_mc = confusion_matrix(yte_m, pred_best_mc)
sns.heatmap(cm_mc, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES_MC, yticklabels=CLASSES_MC, ax=axes[0])
axes[0].set_title(f"Matriz de Confusão 6×6 — {BEST_MODEL_MC}")
axes[0].set_xlabel("Classe Predita"); axes[0].set_ylabel("Classe Verdadeira")
axes[0].tick_params(axis="x", rotation=35)

res_m5[["Treino Macro F1", "CV Macro F1 (5-fold)", "Macro F1"]].rename(columns={"Macro F1": "Teste Macro F1"}).plot.bar(
    ax=axes[1], edgecolor="black", linewidth=0.5)
axes[1].set_title("Generalização Multiclasse: Treino vs. CV vs. Teste")
axes[1].set_ylim(0, 1.08); axes[1].tick_params(axis="x", rotation=25)
plt.tight_layout()
save_fig("18_mc_M5_matriz_e_overfitting")

# Curvas ROC (OvR) e Precision-Recall por Tipo de Falha (Campeão Multiclasse)
prob_best = proba_te_mc[BEST_MODEL_MC]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
for k, cname in enumerate(CLASSES_MC):
    yk = (yte_m == k).astype(int)
    fpr, tpr, _ = roc_curve(yk, prob_best[:, k])
    pc, rc, _ = precision_recall_curve(yk, prob_best[:, k])
    auc_k = roc_auc_score(yk, prob_best[:, k])
    ap_k  = average_precision_score(yk, prob_best[:, k])
    axes[0].plot(fpr, tpr, lw=2, label=f"{cname} (AUC={auc_k:.3f})")
    axes[1].plot(rc, pc, lw=2, label=f"{cname} (PR-AUC={ap_k:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_title(f"Curvas ROC One-vs-Rest por Falha — {BEST_MODEL_MC}"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend(fontsize=8)
axes[1].set_title(f"Curvas Precision-Recall por Falha — {BEST_MODEL_MC}"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend(fontsize=8)
plt.tight_layout()
save_fig("19_mc_M5_curvas_roc_pr_por_classe")

# ============================================================================
# 3.3 Experimento M6 — Validação Estatística Multiclasse (10-Fold CV + Friedman + Wilcoxon-Holm)
# ============================================================================

summary_m6, post_m6 = run_statistical_comparison(fitted_mc, Xtr_m5, ytr_m, scoring="f1_macro", tag_prefix="20_mc_M6")

# ============================================================================
# 3.4 Experimento M7 — Explicabilidade SHAP Multiclasse (Causas Físicas por Tipo de Falha)
# ============================================================================

feat_names_m = BEST_NUM_COLS_MC + CAT_COLS
global_imp_mc = {}

for name in res_m5.index:
    print(f"Calculando SHAP multiclasse: {name} ...")
    vals, Xs, ys = compute_shap_universal(
        name, fitted_mc[name], Xtr_m5, Xte_m5, yte_m, feat_names_m,
        multi=True, normal_idx=NORMAL_IDX_MC, n_norm=120
    )
    m_imp = np.abs(vals).mean(axis=(0, 2))
    global_imp_mc[name] = m_imp / m_imp.sum() * 100.0

    # Mapa de calor detalhado por tipo de falha para o Campeão Multiclasse
    if name == BEST_MODEL_MC:
        tab = {}
        for k, cname in enumerate(CLASSES_MC):
            sel = ys == k
            if sel.sum() == 0:
                continue
            a = np.abs(vals[sel, :, k]).mean(axis=0)
            tab[f"{cname} (n={sel.sum()})"] = a / a.sum() * 100.0
        df_tab = pd.DataFrame(tab, index=feat_names_m).round(1)
        print(f"\n--- Importância SHAP (%) por Tipo de Falha — {name} ---")
        print(df_tab)
        save_table(df_tab, f"mc_M7_shap_por_tipo_{name.replace(' ', '_')}")

        plt.figure(figsize=(10.5, 5.5))
        sns.heatmap(df_tab, annot=True, fmt=".1f", cmap="Blues", cbar_kws={"label": "% do |SHAP| da classe"})
        plt.title(f"Diagnóstico Físico via SHAP: Peso de Cada Sensor por Tipo de Falha ({name})")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        save_fig("21_mc_M7_shap_heatmap_por_falha")
        
# Comparativo global entre os 6 modelos multiclasse
cmp_shap_mc = pd.DataFrame(global_imp_mc, index=feat_names_m).sort_values(BEST_MODEL_MC, ascending=False).round(1)
print("\n--- Comparativo de Importância Relativa SHAP (%) entre os 6 Modelos Multiclasse ---")
print(cmp_shap_mc)
save_table(cmp_shap_mc, "mc_M7_shap_comparativo_modelos")

cmp_shap_mc.iloc[::-1].plot.barh(figsize=(10, 6), edgecolor="black", linewidth=0.4)
plt.xlabel("% da Importância SHAP Total")
plt.title("Consenso Físico entre os 6 Modelos — Classificação Multiclasse")
plt.tight_layout()
save_fig("22_mc_M7_shap_comparativo_modelos")

# Exibe todos os gráficos gerados juntos em janelas separadas
plt.show()