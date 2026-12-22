# -*- coding: utf-8 -*-
"""Parte 3: Experimentos Multiclasse M1 a M5."""

import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import softmax
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    f1_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from config import SEED, CAT_COLS, NUM_ORIG, FEATURE_SETS, SCALERS
from utils import save_fig, save_table, make_prep, eval_multi, interpret_multi


def get_multi_models(n_classes, cost_sensitive=False):
    cw = "balanced" if cost_sensitive else None
    return {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight=cw, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(class_weight=cw, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight=cw, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(objective="multi:softprob", num_class=n_classes,
                                 eval_metric="mlogloss", random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMClassifier(objective="multiclass", num_class=n_classes,
                                   class_weight=cw, random_state=SEED, n_jobs=-1, verbose=-1),
        "SVM (RBF)": SVC(kernel="rbf", class_weight=cw, decision_function_shape="ovr", random_state=SEED),
    }


def get_multi_proba(est, X_eval):
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X_eval)
    return softmax(est.decision_function(X_eval), axis=1)


def run_multi_exp(data_mc, idx_tr, idx_te, ytr, yte, n_classes,
                  num_cols, scaler_name="None", cost_sensitive=False, use_smote=False):
    cols = num_cols + CAT_COLS
    Xtr, Xte = data_mc.loc[idx_tr, cols], data_mc.loc[idx_te, cols]
    sw_tr = compute_sample_weight("balanced", ytr)
    rows, fitted = [], {}
    for name, clf in get_multi_models(n_classes, cost_sensitive=cost_sensitive).items():
        prep = make_prep(num_cols, scaler_name)
        if use_smote:
            pipe = ImbPipeline([("prep", prep), ("smote", SMOTE(k_neighbors=3, random_state=SEED)), ("clf", clf)])
        else:
            pipe = Pipeline([("prep", prep), ("clf", clf)])
        t0 = time.perf_counter()
        if cost_sensitive and name == "XGBoost" and not use_smote:
            pipe.fit(Xtr, ytr, clf__sample_weight=sw_tr)
        else:
            pipe.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = pipe.predict(Xte)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        m = eval_multi(yte, pred, get_multi_proba(pipe, Xte))
        m["Treino (s)"], m["Predição (ms)"] = fit_s, pred_ms
        rows.append({"Model": name, **m})
        fitted[name] = pipe
    return pd.DataFrame(rows).set_index("Model"), fitted


def run_multiclass_pipeline(data_mc, idx_tr, idx_te, ytr, yte, classes_mc):
    n_classes = len(classes_mc)

    # M1: Baseline Cru
    print(">>> EXECUTANDO M1: Baseline Cru Multiclasse...")
    res_m1, _ = run_multi_exp(data_mc, idx_tr, idx_te, ytr, yte, n_classes, NUM_ORIG, scaler_name="None")
    print(res_m1.sort_values("Macro F1", ascending=False).round(4))
    save_table(res_m1.round(4), "mc_M1_baseline_cru")
    interpret_multi(res_m1, "Experimento M1 (Baseline Cru)")

    # M2: Normalizações
    print("\n>>> EXECUTANDO M2: Comparação de Normalizações Multiclasse...")
    m2_f1 = {sc: run_multi_exp(data_mc, idx_tr, idx_te, ytr, yte, n_classes, NUM_ORIG, scaler_name=sc)[0]["Macro F1"]
             for sc in SCALERS}
    df_m2_f1 = pd.DataFrame(m2_f1).round(4)
    print(df_m2_f1)
    save_table(df_m2_f1, "mc_M2_normalizacoes")

    best_scaler = df_m2_f1.loc[["SVM (RBF)", "Logistic Regression"], ["StandardScaler", "MinMaxScaler", "RobustScaler"]].mean(axis=0).idxmax()
    print(f">>> Melhor scaler (Multiclasse): {best_scaler}")

    # M3: Engenharia de Atributos
    print("\n>>> EXECUTANDO M3: Engenharia de Atributos Multiclasse...")
    m3_f1 = {fe: run_multi_exp(data_mc, idx_tr, idx_te, ytr, yte, n_classes, nc, scaler_name=best_scaler)[0]["Macro F1"]
             for fe, nc in FEATURE_SETS.items()}
    df_m3_f1 = pd.DataFrame(m3_f1).round(4)
    print(df_m3_f1)
    save_table(df_m3_f1, "mc_M3_feature_engineering")

    best_fe_name = df_m3_f1.mean(axis=0).idxmax()
    best_num_cols = FEATURE_SETS[best_fe_name]
    print(f">>> Melhor conjunto de atributos (Multiclasse): {best_fe_name}")

    # M4: Desbalanceamento
    print("\n>>> EXECUTANDO M4: Desbalanceamento Multiclasse...")
    m4_cfg = {
        "1_Sem_Tratamento": dict(cost_sensitive=False, use_smote=False),
        "2_Pesos_Classe": dict(cost_sensitive=True, use_smote=False),
        "3_SMOTE (k=3)": dict(cost_sensitive=False, use_smote=True),
    }
    m4_res = {k: run_multi_exp(data_mc, idx_tr, idx_te, ytr, yte, n_classes, best_num_cols, best_scaler, **kw)[0]
              for k, kw in m4_cfg.items()}
    df_m4_f1 = pd.DataFrame({k: v["Macro F1"] for k, v in m4_res.items()}).round(4)
    print(df_m4_f1)
    save_table(df_m4_f1, "mc_M4_desbalanceamento")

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

    # M5: Otimização com GridSearchCV
    cols_m5 = best_num_cols + CAT_COLS
    Xtr_m5, Xte_m5 = data_mc.loc[idx_tr, cols_m5], data_mc.loc[idx_te, cols_m5]
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    grid_mc = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1500, random_state=SEED),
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
            XGBClassifier(objective="multi:softprob", num_class=n_classes,
                          eval_metric="mlogloss", random_state=SEED, n_jobs=-1),
            {"clf__n_estimators": [200, 300], "clf__max_depth": [3, 5, 7],
             "clf__learning_rate": [0.05, 0.1]},
        ),
        "LightGBM": (
            LGBMClassifier(objective="multiclass", num_class=n_classes,
                           random_state=SEED, n_jobs=-1, verbose=-1),
            {"clf__n_estimators": [200, 300], "clf__num_leaves": [15, 31],
             "clf__learning_rate": [0.05, 0.1], "clf__class_weight": [None, "balanced"]},
        ),
        "SVM (RBF)": (
            SVC(kernel="rbf", decision_function_shape="ovr", random_state=SEED),
            {"clf__C": [1.0, 10.0, 50.0], "clf__gamma": ["scale", 0.1, 0.01],
             "clf__class_weight": [None, "balanced"]},
        ),
    }

    rows_m5, fitted_mc, proba_te_mc = [], {}, {}
    print(f"Otimizando 6 modelos multiclasse | Scaler={best_scaler} | Features={best_fe_name}")
    for name, (clf, grid) in grid_mc.items():
        print(f"  -> GridSearchCV: {name} ...")
        pipe = Pipeline([("prep", make_prep(best_num_cols, best_scaler)), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv5, n_jobs=-1).fit(Xtr_m5, ytr)

        best_est = clone(gs.best_estimator_)
        if name == "SVM (RBF)":
            kw = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
            best_est = Pipeline([("prep", make_prep(best_num_cols, best_scaler)),
                                 ("clf", SVC(kernel="rbf", probability=True, decision_function_shape="ovr", random_state=SEED, **kw))])
        t0 = time.perf_counter()
        best_est.fit(Xtr_m5, ytr)
        fit_s = time.perf_counter() - t0

        f1_tr = f1_score(ytr, best_est.predict(Xtr_m5), average="macro")
        t1 = time.perf_counter()
        pred_te = best_est.predict(Xte_m5)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        prob_te = get_multi_proba(best_est, Xte_m5)

        m = eval_multi(yte, pred_te, prob_te)
        m["CV Macro F1 (5-fold)"] = gs.best_score_
        m["Treino Macro F1"] = f1_tr
        m["Gap (Treino-Teste)"] = f1_tr - m["Macro F1"]
        m["Treino (s)"], m["Predição (ms)"] = fit_s, pred_ms
        rows_m5.append({"Model": name, **m})
        fitted_mc[name], proba_te_mc[name] = best_est, prob_te

    res_m5 = pd.DataFrame(rows_m5).set_index("Model").sort_values("Macro F1", ascending=False)
    print(res_m5.round(4))
    save_table(res_m5.round(4), "mc_M5_otimizados")
    interpret_multi(res_m5, "Experimento M5 (Otimizado — Multiclasse)")

    best_model_name = res_m5.index[0]
    pred_best_mc = fitted_mc[best_model_name].predict(Xte_m5)
    rep_mc = pd.DataFrame(classification_report(yte, pred_best_mc, target_names=classes_mc,
                                                zero_division=0, output_dict=True)).T.round(4)
    print(f"\n>>> Relatório por Tipo de Falha — Campeão Multiclasse: {best_model_name}")
    print(rep_mc)
    save_table(rep_mc, f"mc_M5_relatorio_por_classe_{best_model_name.replace(' ', '_')}")

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6))
    cm_mc = confusion_matrix(yte, pred_best_mc)
    sns.heatmap(cm_mc, annot=True, fmt="d", cmap="Blues", xticklabels=classes_mc, yticklabels=classes_mc, ax=axes[0])
    axes[0].set_title(f"Matriz de Confusão 6×6 — {best_model_name}")
    axes[0].set_xlabel("Classe Predita"); axes[0].set_ylabel("Classe Verdadeira")
    axes[0].tick_params(axis="x", rotation=35)
    res_m5[["Treino Macro F1", "CV Macro F1 (5-fold)", "Macro F1"]].rename(columns={"Macro F1": "Teste Macro F1"}).plot.bar(
        ax=axes[1], edgecolor="black", linewidth=0.5)
    axes[1].set_title("Generalização Multiclasse: Treino vs. CV vs. Teste")
    axes[1].set_ylim(0, 1.08); axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    save_fig("18_mc_M5_matriz_e_overfitting")

    prob_best = proba_te_mc[best_model_name]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for k, cname in enumerate(classes_mc):
        yk = (yte == k).astype(int)
        fpr, tpr, _ = roc_curve(yk, prob_best[:, k])
        pc, rc, _ = precision_recall_curve(yk, prob_best[:, k])
        auc_k = roc_auc_score(yk, prob_best[:, k])
        ap_k = average_precision_score(yk, prob_best[:, k])
        axes[0].plot(fpr, tpr, lw=2, label=f"{cname} (AUC={auc_k:.3f})")
        axes[1].plot(rc, pc, lw=2, label=f"{cname} (PR-AUC={ap_k:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title(f"Curvas ROC OvR — {best_model_name}"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend(fontsize=8)
    axes[1].set_title(f"Curvas Precision-Recall — {best_model_name}"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend(fontsize=8)
    plt.tight_layout()
    save_fig("19_mc_M5_curvas_roc_pr_por_classe")

    return {
        "res_m5": res_m5,
        "fitted_mc": fitted_mc,
        "Xtr": Xtr_m5,
        "Xte": Xte_m5,
        "best_model": best_model_name,
        "feat_names": cols_m5,
    }
