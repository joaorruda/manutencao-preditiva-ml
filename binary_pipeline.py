# -*- coding: utf-8 -*-
"""Parte 2: Experimentos Binários B1 a B5."""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    f1_score, precision_score, recall_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from config import SEED, CAT_COLS, NUM_ORIG, FEATURE_SETS, SCALERS
from utils import save_fig, save_table, make_prep, eval_binary, interpret_binary


def get_binary_models(pos_weight, cost_sensitive=False):
    cw = "balanced" if cost_sensitive else None
    spw = pos_weight if cost_sensitive else 1.0
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight=cw, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(class_weight=cw, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight=cw, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                 scale_pos_weight=spw, random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMClassifier(objective="binary", class_weight=cw,
                                   random_state=SEED, n_jobs=-1, verbose=-1),
        "SVM (RBF)": SVC(kernel="rbf", class_weight=cw, random_state=SEED),
    }


def get_binary_scores(est, X_eval):
    return est.predict_proba(X_eval)[:, 1] if hasattr(est, "predict_proba") else est.decision_function(X_eval)


def run_binary_exp(data_full, idx_tr, idx_te, ytr, yte, pos_weight,
                   num_cols, scaler_name="None", cost_sensitive=False, use_smote=False):
    cols = num_cols + CAT_COLS
    Xtr, Xte = data_full.loc[idx_tr, cols], data_full.loc[idx_te, cols]
    rows, fitted = [], {}
    for name, clf in get_binary_models(pos_weight, cost_sensitive=cost_sensitive).items():
        prep = make_prep(num_cols, scaler_name)
        if use_smote:
            pipe = ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=SEED)), ("clf", clf)])
        else:
            pipe = Pipeline([("prep", prep), ("clf", clf)])
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = pipe.predict(Xte)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        m = eval_binary(yte, pred, get_binary_scores(pipe, Xte))
        m["Treino (s)"], m["Predição (ms)"] = fit_s, pred_ms
        rows.append({"Model": name, **m})
        fitted[name] = pipe
    return pd.DataFrame(rows).set_index("Model"), fitted


def run_binary_pipeline(data_full, idx_tr, idx_te, ytr, yte, pos_weight):
    # B1: Baseline Cru
    res_b1, _ = run_binary_exp(data_full, idx_tr, idx_te, ytr, yte, pos_weight, NUM_ORIG, scaler_name="None")
    cols_b = ["Accuracy", "Precision", "Recall", "Specificity", "F1-score", "ROC-AUC", "PR-AUC", "MCC", "VP", "FP", "FN"]
    print(res_b1[cols_b].sort_values("F1-score", ascending=False).round(4))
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

    # B2: Normalizações
    b2_f1, b2_pr = {}, {}
    for sc in SCALERS:
        res_sc, _ = run_binary_exp(data_full, idx_tr, idx_te, ytr, yte, pos_weight, NUM_ORIG, scaler_name=sc)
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

    best_scaler = df_b2_f1.loc[["SVM (RBF)", "Logistic Regression"], ["StandardScaler", "MinMaxScaler", "RobustScaler"]].mean(axis=0).idxmax()
    print(f">>> Melhor scaler escolhido (Binário): {best_scaler}")

    # B3: Engenharia de Atributos
    b3_f1, b3_rec = {}, {}
    for fe_name, num_cols in FEATURE_SETS.items():
        res_fe, _ = run_binary_exp(data_full, idx_tr, idx_te, ytr, yte, pos_weight, num_cols, scaler_name=best_scaler)
        b3_f1[fe_name] = res_fe["F1-score"]
        b3_rec[fe_name] = res_fe["Recall"]
    df_b3_f1 = pd.DataFrame(b3_f1).round(4)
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

    best_fe_name = df_b3_f1.mean(axis=0).idxmax()
    best_num_cols = FEATURE_SETS[best_fe_name]
    print(f">>> Melhor conjunto de atributos (Binário): {best_fe_name}")

    # B4: Desbalanceamento
    b4_cfg = {
        "1_Sem_Tratamento": dict(cost_sensitive=False, use_smote=False),
        "2_Pesos_Classe": dict(cost_sensitive=True, use_smote=False),
        "3_SMOTE": dict(cost_sensitive=False, use_smote=True),
    }
    b4_res = {k: run_binary_exp(data_full, idx_tr, idx_te, ytr, yte, pos_weight, best_num_cols, best_scaler, **kw)[0]
              for k, kw in b4_cfg.items()}
    df_b4_prec = pd.DataFrame({k: v["Precision"] for k, v in b4_res.items()}).round(4)
    df_b4_rec = pd.DataFrame({k: v["Recall"] for k, v in b4_res.items()}).round(4)
    df_b4_f1 = pd.DataFrame({k: v["F1-score"] for k, v in b4_res.items()}).round(4)
    print("\n--- Experimento B4: F1-Score por Estratégia de Desbalanceamento ---")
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

    # B5: Otimização com GridSearchCV
    cols_b5 = best_num_cols + CAT_COLS
    Xtr_b5, Xte_b5 = data_full.loc[idx_tr, cols_b5], data_full.loc[idx_te, cols_b5]
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    grid_bin = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=SEED),
            {"clf__C": [0.1, 1.0, 10.0], "clf__class_weight": [None, "balanced"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"clf__max_depth": [5, 8, 12, None], "clf__min_samples_leaf": [1, 3, 5],
             "clf__criterion": ["gini", "entropy"], "clf__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"clf__n_estimators": [200, 300], "clf__max_depth": [10, 20, None],
             "clf__min_samples_leaf": [1, 2], "clf__class_weight": [None, "balanced"]},
        ),
        "XGBoost": (
            XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=SEED, n_jobs=-1),
            {"clf__n_estimators": [200, 300], "clf__max_depth": [3, 5, 7],
             "clf__learning_rate": [0.05, 0.1], "clf__scale_pos_weight": [1.0, 3.0, 5.0]},
        ),
        "LightGBM": (
            LGBMClassifier(objective="binary", random_state=SEED, n_jobs=-1, verbose=-1),
            {"clf__n_estimators": [200, 300], "clf__num_leaves": [15, 31],
             "clf__learning_rate": [0.05, 0.1], "clf__class_weight": [None, "balanced"]},
        ),
        "SVM (RBF)": (
            SVC(kernel="rbf", random_state=SEED),
            {"clf__C": [1.0, 10.0, 50.0], "clf__gamma": ["scale", 0.1, 0.01],
             "clf__class_weight": [None, "balanced"]},
        ),
    }

    rows_b5, fitted_bin, best_params_bin, scores_te_bin = [], {}, {}, {}
    print(f"Otimizando 6 modelos binários | Scaler={best_scaler} | Features={best_fe_name}")
    for name, (clf, grid) in grid_bin.items():
        print(f"  -> GridSearchCV: {name} ...")
        pipe = Pipeline([("prep", make_prep(best_num_cols, best_scaler)), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, scoring="f1", cv=cv5, n_jobs=-1).fit(Xtr_b5, ytr)
        best_params_bin[name] = gs.best_params_

        best_est = clone(gs.best_estimator_)
        if name == "SVM (RBF)":
            kw = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
            best_est = Pipeline([("prep", make_prep(best_num_cols, best_scaler)),
                                 ("clf", SVC(kernel="rbf", probability=True, random_state=SEED, **kw))])
        t0 = time.perf_counter()
        best_est.fit(Xtr_b5, ytr)
        fit_s = time.perf_counter() - t0

        f1_tr = f1_score(ytr, best_est.predict(Xtr_b5))
        t1 = time.perf_counter()
        pred_te = best_est.predict(Xte_b5)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        score_te = get_binary_scores(best_est, Xte_b5)

        m = eval_binary(yte, pred_te, score_te)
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
    interpret_binary(res_b5, "Experimento B5 (Otimizado — Binário)")

    # Matrizes de Confusão
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, name in zip(axes.ravel(), res_b5.index):
        cm = confusion_matrix(yte, fitted_bin[name].predict(Xte_b5), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred: Normal", "Pred: Falha"], yticklabels=["Real: Normal", "Real: Falha"])
        ax.set_title(f"{name}\nF1={res_b5.loc[name,'F1-score']:.3f} | Rec={res_b5.loc[name,'Recall']:.3f} | Prec={res_b5.loc[name,'Precision']:.3f}",
                     fontsize=9.5, fontweight="bold")
    plt.suptitle("B5: Matrizes de Confusão (Teste Binário)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig("08_bin_B5_matrizes_confusao")

    # Curvas ROC e PR
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for name in res_b5.index:
        s = scores_te_bin[name]
        fpr, tpr, _ = roc_curve(yte, s)
        pc, rc, _ = precision_recall_curve(yte, s)
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={res_b5.loc[name,'ROC-AUC']:.4f})")
        axes[1].plot(rc, pc, lw=2, label=f"{name} (PR-AUC={res_b5.loc[name,'PR-AUC']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Aleatório (0.50)")
    axes[0].set_title("Curvas ROC (TPR vs. FPR)"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR (Recall)"); axes[0].legend(fontsize=8)
    axes[1].axhline(yte.mean(), color="k", ls="--", lw=1, label=f"Baseline ({yte.mean():.3f})")
    axes[1].set_title("Curvas Precision-Recall"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend(fontsize=8)
    plt.tight_layout()
    save_fig("09_bin_B5_curvas_roc_pr")

    # Overfitting e Tempo
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
    res_b5[["Treino F1", "CV F1 (5-fold)", "F1-score"]].rename(columns={"F1-score": "Teste F1"}).plot.bar(
        ax=axes[0], edgecolor="black", linewidth=0.5)
    axes[0].set_title("Diagnóstico de Overfitting: Treino vs. CV vs. Teste"); axes[0].set_ylim(0, 1.08); axes[0].tick_params(axis="x", rotation=25)
    res_b5[["Treino (s)"]].sort_values("Treino (s)").plot.barh(ax=axes[1], color="#4a5568", legend=False, edgecolor="black")
    axes[1].set_title("Tempo de Treinamento (segundos)")
    plt.tight_layout()
    save_fig("10_bin_B5_overfitting_tempo")

    # Threshold Tuning (OOF no treino)
    best_model_name = res_b5.index[0]
    oof_p = cross_val_predict(clone(fitted_bin[best_model_name]), Xtr_b5, ytr, cv=cv5, method="predict_proba", n_jobs=-1)[:, 1]
    taus = np.linspace(0.05, 0.95, 91)
    f1_c = [f1_score(ytr, (oof_p >= t).astype(int), zero_division=0) for t in taus]
    pr_c = [precision_score(ytr, (oof_p >= t).astype(int), zero_division=0) for t in taus]
    rc_c = [recall_score(ytr, (oof_p >= t).astype(int), zero_division=0) for t in taus]
    best_tau = taus[int(np.argmax(f1_c))]

    te_p = scores_te_bin[best_model_name]
    comp_tau = pd.DataFrame({
        "Limiar Padrão (0.50)": eval_binary(yte, (te_p >= 0.50).astype(int), te_p),
        f"Limiar Calibrado ({best_tau:.2f})": eval_binary(yte, (te_p >= best_tau).astype(int), te_p),
    }).T
    print(f"\n>>> Threshold Tuning ({best_model_name}) — tau* = {best_tau:.2f}")
    print(comp_tau[["Accuracy", "Precision", "Recall", "Specificity", "F1-score", "MCC", "VP", "FP", "FN"]].round(4))

    plt.figure(figsize=(8.8, 4.4))
    plt.plot(taus, pr_c, label="Precisão (OOF)", lw=2)
    plt.plot(taus, rc_c, label="Recall (OOF)", lw=2)
    plt.plot(taus, f1_c, label="F1-Score (OOF)", lw=2.5, color="black")
    plt.axvline(0.50, color="gray", ls="--", label="Padrão (0.50)")
    plt.axvline(best_tau, color="red", ls=":", lw=2, label=f"Ótimo ({best_tau:.2f})")
    plt.title(f"Calibração do Limiar de Decisão — {best_model_name}")
    plt.xlabel("Limiar de Probabilidade de Falha"); plt.ylabel("Métrica"); plt.legend()
    plt.tight_layout()
    save_fig("11_bin_B5_threshold_tuning")

    return {
        "res_b5": res_b5,
        "fitted_bin": fitted_bin,
        "Xtr": Xtr_b5,
        "Xte": Xte_b5,
        "best_model": best_model_name,
        "feat_names": cols_b5,
    }
