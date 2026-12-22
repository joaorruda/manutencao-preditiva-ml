# -*- coding: utf-8 -*-
"""Orquestrador principal do projeto de Manutenção Preditiva (AI4I 2020)."""

import matplotlib.pyplot as plt
from config import setup_environment
from data_loader import load_raw_data, build_feature_table, get_binary_split, get_multiclass_split
from eda import run_eda
from binary_pipeline import run_binary_pipeline
from multiclass_pipeline import run_multiclass_pipeline
from stats_and_xai import run_statistical_comparison, run_shap_binary, run_shap_multiclass


def main():
    setup_environment()

    # 1. Dados e EDA
    df = load_raw_data()
    run_eda(df)
    data_full = build_feature_table(df)

    # 2. Tarefa Binária (B1-B7)
    idx_tr_b, idx_te_b, ytr_b, yte_b, pos_w = get_binary_split(data_full)
    bin_out = run_binary_pipeline(data_full, idx_tr_b, idx_te_b, ytr_b, yte_b, pos_w)
    run_statistical_comparison(bin_out["fitted_bin"], bin_out["Xtr"], ytr_b, scoring="f1", tag_prefix="12_bin_B6")
    run_shap_binary(bin_out["res_b5"], bin_out["fitted_bin"], bin_out["Xtr"], bin_out["Xte"],
                    yte_b, bin_out["feat_names"], bin_out["best_model"])

    # 3. Tarefa Multiclasse (M1-M7)
    data_mc, idx_tr_m, idx_te_m, ytr_m, yte_m, classes_mc, normal_idx = get_multiclass_split(data_full)
    mc_out = run_multiclass_pipeline(data_mc, idx_tr_m, idx_te_m, ytr_m, yte_m, classes_mc)
    run_statistical_comparison(mc_out["fitted_mc"], mc_out["Xtr"], ytr_m, scoring="f1_macro", tag_prefix="20_mc_M6")
    run_shap_multiclass(mc_out["res_m5"], mc_out["fitted_mc"], mc_out["Xtr"], mc_out["Xte"],
                        yte_m, mc_out["feat_names"], mc_out["best_model"], classes_mc, normal_idx)

    # Exibe todos os gráficos gerados juntos ao final
    plt.show()


if __name__ == "__main__":
    main()
