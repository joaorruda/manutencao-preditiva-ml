# -*- coding: utf-8 -*-
"""Testes estatísticos (10-Fold CV, Friedman, Wilcoxon-Holm) e explicabilidade SHAP."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score

from config import SEED
from utils import save_fig, save_table


def run_statistical_comparison(fitted_dict, X_cv, y_cv, scoring, tag_prefix):
    """Executa 10-Fold CV, Teste de Friedman e Post-hoc de Wilcoxon com correção de Holm."""
    cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_scores = {}
    for name, est in fitted_dict.items():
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
        "Rank Médio (menor=melhor)": df_folds.rank(axis=1, ascending=False).mean(),
    }).sort_values("Média (10-Fold)", ascending=False)
    print(summary.round(4))
    save_table(summary.round(4), f"{tag_prefix}_10fold_resumo")

    order = summary.index.tolist()
    plt.figure(figsize=(10, 4.6))
    sns.boxplot(data=df_folds[order], palette="Set2")
    sns.stripplot(data=df_folds[order], color="black", size=4, alpha=0.6)
    plt.title(f"Estabilidade em 10-Fold CV ({scoring}) — {tag_prefix.upper()}")
    plt.ylabel(scoring); plt.xticks(rotation=20)
    plt.tight_layout()
    save_fig(f"{tag_prefix}_10fold_boxplot")

    stat_f, p_friedman = stats.friedmanchisquare(*[df_folds[c].values for c in order])
    print(f"Teste de Friedman: estatística = {stat_f:.4f} | p-valor = {p_friedman:.6e}")
    if p_friedman < 0.05:
        print("-> Diferença estatisticamente significativa detectada entre os modelos (p < 0.05)!\n")
    else:
        print("-> Não há evidência estatística suficiente para rejeitar igualdade entre os modelos.\n")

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


def to3d_shap(v, multi):
    if isinstance(v, list):
        v = np.stack(v, axis=-1)
    v = np.asarray(v)
    if v.ndim == 2:
        v = v[:, :, None]
    if not multi and v.shape[2] == 2:
        v = v[:, :, [1]]
    return v


def compute_shap_universal(name, pipe, Xtr_df, Xte_df, yte_arr, feat_names, multi=False, normal_idx=0, n_norm=150):
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt_tr = pd.DataFrame(prep.transform(Xtr_df), columns=feat_names)
    Xt_te = pd.DataFrame(prep.transform(Xte_df), columns=feat_names)

    if name in ["Decision Tree", "Random Forest", "XGBoost", "LightGBM"]:
        expl = shap.TreeExplainer(clf)
        vals = to3d_shap(expl.shap_values(Xt_te), multi)
        return vals, Xt_te, yte_arr
    if name == "Logistic Regression":
        expl = shap.LinearExplainer(clf, Xt_tr)
        vals = to3d_shap(expl.shap_values(Xt_te), multi)
        return vals, Xt_te, yte_arr

    rng = np.random.default_rng(SEED)
    idx_fail = np.where(yte_arr != normal_idx)[0]
    idx_norm = rng.choice(np.where(yte_arr == normal_idx)[0], size=min(n_norm, (yte_arr == normal_idx).sum()), replace=False)
    sub = np.sort(np.concatenate([idx_fail, idx_norm]))
    expl = shap.KernelExplainer(clf.decision_function, shap.kmeans(Xt_tr, 25))
    vals = to3d_shap(expl.shap_values(Xt_te.iloc[sub], nsamples=200), multi)
    return vals, Xt_te.iloc[sub], yte_arr[sub]


def run_shap_binary(res_b5, fitted_bin, Xtr_b5, Xte_b5, yte_b, feat_names_b, best_model_bin):
    global_imp = {}
    for name in res_b5.index:
        print(f"Calculando SHAP binário: {name} ...")
        vals, Xs, ys = compute_shap_universal(name, fitted_bin[name], Xtr_b5, Xte_b5, yte_b, feat_names_b, multi=False)
        v = vals[:, :, 0]
        m_imp = np.abs(v).mean(axis=0)
        global_imp[name] = m_imp / m_imp.sum() * 100.0

        if name == best_model_bin:
            plt.figure()
            shap.summary_plot(v, Xs, plot_type="bar", show=False)
            plt.title(f"SHAP Importância Global — Campeão Binário ({name})")
            save_fig("13_bin_B7_shap_barras_campeao")

            plt.figure()
            shap.summary_plot(v, Xs, show=False)
            plt.title(f"SHAP Beeswarm — {name}")
            save_fig("14_bin_B7_shap_beeswarm_campeao")

            top3 = np.array(feat_names_b)[np.argsort(-m_imp)[:3]]
            fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
            for ax, f in zip(axes, top3):
                shap.dependence_plot(f, v, Xs, ax=ax, show=False)
                ax.set_title(f"Dependência Não Linear: {f}", fontsize=10, fontweight="bold")
            plt.suptitle(f"SHAP Dependence Plots (Top-3) — {name}", fontsize=13, fontweight="bold")
            plt.tight_layout()
            save_fig("15_bin_B7_shap_dependencia_top3")

    cmp_shap = pd.DataFrame(global_imp, index=feat_names_b).sort_values(best_model_bin, ascending=False).round(1)
    print("\n--- Comparativo de Importância Relativa SHAP (%) — Binário ---")
    print(cmp_shap)
    save_table(cmp_shap, "bin_B7_shap_comparativo_modelos")
    cmp_shap.iloc[::-1].plot.barh(figsize=(10, 6), edgecolor="black", linewidth=0.4)
    plt.xlabel("% da Importância SHAP Total")
    plt.title("Consenso Físico entre os 6 Modelos — Classificação Binária")
    plt.tight_layout()
    save_fig("16_bin_B7_shap_comparativo_modelos")


def run_shap_multiclass(res_m5, fitted_mc, Xtr_m5, Xte_m5, yte_m, feat_names_m, best_model_mc, classes_mc, normal_idx):
    global_imp = {}
    for name in res_m5.index:
        print(f"Calculando SHAP multiclasse: {name} ...")
        vals, Xs, ys = compute_shap_universal(
            name, fitted_mc[name], Xtr_m5, Xte_m5, yte_m, feat_names_m,
            multi=True, normal_idx=normal_idx, n_norm=120
        )
        m_imp = np.abs(vals).mean(axis=(0, 2))
        global_imp[name] = m_imp / m_imp.sum() * 100.0

        if name == best_model_mc:
            tab = {}
            for k, cname in enumerate(classes_mc):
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
            plt.title(f"Diagnóstico Físico via SHAP por Tipo de Falha ({name})")
            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()
            save_fig("21_mc_M7_shap_heatmap_por_falha")

    cmp_shap = pd.DataFrame(global_imp, index=feat_names_m).sort_values(best_model_mc, ascending=False).round(1)
    print("\n--- Comparativo de Importância Relativa SHAP (%) — Multiclasse ---")
    print(cmp_shap)
    save_table(cmp_shap, "mc_M7_shap_comparativo_modelos")
    cmp_shap.iloc[::-1].plot.barh(figsize=(10, 6), edgecolor="black", linewidth=0.4)
    plt.xlabel("% da Importância SHAP Total")
    plt.title("Consenso Físico entre os 6 Modelos — Classificação Multiclasse")
    plt.tight_layout()
    save_fig("22_mc_M7_shap_comparativo_modelos")
