# -*- coding: utf-8 -*-
"""Funções utilitárias compartilhadas entre as pipelines."""

import os
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    cohen_kappa_score, confusion_matrix
)
from config import OUT_DIR


def save_fig(name):
    """Salva o gráfico atual em PNG (200 DPI) na pasta de resultados."""
    plt.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=200, bbox_inches="tight")


def save_table(df_tab, name):
    """Exporta uma tabela Pandas para CSV."""
    df_tab.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))


def make_prep(num_cols, scaler_name="StandardScaler"):
    """Retorna ColumnTransformer aplicando a normalização apenas nas colunas numéricas."""
    scalers = {
        "None": "passthrough",
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
    }
    return ColumnTransformer([("num", scalers[scaler_name], num_cols)], remainder="passthrough")


def eval_binary(y_true, y_pred, y_score):
    """Calcula métricas binárias completas."""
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
        "VP": int(tp), "FP": int(fp), "FN": int(fn), "VN": int(tn),
    }


def interpret_binary(res_df, title):
    """Imprime interpretação prática das métricas binárias."""
    print(f"\n{'='*82}\nINTERPRETAÇÃO DAS MÉTRICAS — {title}\n{'='*82}")
    for model, r in res_df.sort_values("F1-score", ascending=False).iterrows():
        tot_f = int(r["VP"] + r["FN"])
        tot_a = int(r["VP"] + r["FP"])
        print(f"• {model}: Acc={r['Accuracy']*100:.2f}% | Spec={r['Specificity']*100:.2f}% | "
              f"F1={r['F1-score']*100:.2f}% | PR-AUC={r['PR-AUC']*100:.2f}% | MCC={r['MCC']:.4f}")
        print(f"    -> Precisão={r['Precision']*100:.2f}%: de {tot_a} alertas, {int(r['VP'])} foram falhas reais e {int(r['FP'])} alarmes falsos (FP).")
        print(f"    -> Recall={r['Recall']*100:.2f}%: das {tot_f} falhas reais no teste, detectou {int(r['VP'])} e deixou escapar {int(r['FN'])} quebras (FN).")


def eval_multi(y_true, y_pred, y_proba=None):
    """Calcula métricas multiclasse completas."""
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
    """Imprime interpretação prática das métricas multiclasse."""
    print(f"\n{'='*82}\nINTERPRETAÇÃO DAS MÉTRICAS MULTICLASSE — {title}\n{'='*82}")
    for model, r in res_df.sort_values("Macro F1", ascending=False).iterrows():
        print(f"• {model}: Acc={r['Accuracy']*100:.2f}% | Macro F1={r['Macro F1']*100:.2f}% | "
              f"Kappa={r['Cohen\'s Kappa']:.4f} | ROC-AUC OvR={r.get('Macro ROC-AUC (OvR)', float('nan'))*100:.2f}%")
        print(f"    -> Macro Precision={r['Macro Precision']*100:.2f}% (média de confiabilidade entre os 6 tipos de falha).")
        print(f"    -> Macro Recall={r['Macro Recall']*100:.2f}% (média de detecção; Random Failures puxa o teto teórico para ~83%).")
