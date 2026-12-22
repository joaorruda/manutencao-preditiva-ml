# -*- coding: utf-8 -*-
"""Parte 1: Análise Exploratória de Dados (EDA) unificada (inclui checagens de Exp_Dados.py e Exp_P2.py)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import SENSOR_COLS_RAW
from utils import save_fig, save_table


def run_eda(df):
    """Executa auditoria estrutural, valores ausentes, cardinalidade, outliers e gráficos da EDA."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", 100)

    print("\n--- Informações Gerais (info) ---")
    print(df.info())
    print("\n--- Amostra Aleatória (5 linhas) ---")
    print(df.sample(5, random_state=42))

    # Valores ausentes (de Exp_Dados.py)
    missing = df.isnull().sum().sort_values(ascending=False)
    missing_percent = (df.isnull().mean() * 100).sort_values(ascending=False)
    missing_table = pd.DataFrame({
        "valores_ausentes": missing,
        "percentual_%": missing_percent.round(2),
    })
    missing_nonzero = missing_table[missing_table["valores_ausentes"] > 0]
    if len(missing_nonzero) > 0:
        print("\n--- Valores Ausentes ---")
        print(missing_nonzero)
        missing_nonzero["percentual_%"].plot(kind="bar", figsize=(12, 5))
        plt.title("Percentual de valores ausentes por coluna")
        plt.ylabel("Percentual (%)")
        plt.xlabel("Colunas")
        plt.xticks(rotation=45, ha="right")
        save_fig("00_eda_valores_ausentes")
    else:
        print("\nNão foram encontrados valores ausentes na base.")

    # Cardinalidade e duplicatas (de Exp_P2.py)
    print(f"Quantidade de linhas duplicadas: {df.duplicated().sum()}")
    print("\n--- Cardinalidade (valores únicos por coluna) ---")
    print(df.nunique(dropna=False).sort_values(ascending=False))

    # Estatísticas descritivas das variáveis contínuas
    desc = df[SENSOR_COLS_RAW + ["Target"]].agg(["mean", "std", "min", "median", "max"]).T
    desc.columns = ["Média", "Desvio-Padrão", "Mínimo", "Mediana", "Máximo"]
    print("\n--- Estatísticas Descritivas das Variáveis Numéricas ---")
    print(desc.round(3))
    save_table(desc.round(3), "00_eda_estatisticas_descritivas")

    # Médias por classe (de Exp_P2.py)
    for tg in ["Target", "Failure Type"]:
        print(f"\n--- Médias das variáveis numéricas por {tg} ---")
        print(df.groupby(tg)[SENSOR_COLS_RAW].mean(numeric_only=True).T.round(3))

    # Auditoria de consistência entre os dois alvos
    print("\n--- Auditoria Cruzada: Target (Binário) vs. Failure Type (Multiclasse) ---")
    print(pd.crosstab(df["Target"], df["Failure Type"], margins=True))
    inc_t1_nf = (df["Target"] == 1) & (df["Failure Type"] == "No Failure")
    inc_t0_rf = (df["Target"] == 0) & (df["Failure Type"] != "No Failure")
    print(f"Inconsistência A (Target=1 mas Failure Type='No Failure'): {inc_t1_nf.sum()} linhas")
    print(f"Inconsistência B (Target=0 mas Failure Type='Random Failures'): {inc_t0_rf.sum()} linhas")

    # Gráfico 1: Distribuição das Classes (Binária e Multiclasse) e da Categoria Type
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    bin_counts = df["Target"].value_counts().sort_index()
    bars0 = axes[0].bar(["0: Normal", "1: Falha"], bin_counts.values, color=["#2b6cb0", "#e53e3e"], edgecolor="black")
    axes[0].set_title("Alvo Binário (Target)")
    axes[0].set_ylabel("Registros")
    axes[0].set_ylim(0, 11200)
    for b, v in zip(bars0, bin_counts.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 220, f"{v:,}\n({v/len(df)*100:.2f}%)", ha="center", fontweight="bold")

    mc_counts = df["Failure Type"].value_counts()
    bars1 = axes[1].barh(mc_counts.index[::-1], mc_counts.values[::-1], color="#4a5568", edgecolor="black")
    axes[1].set_title("Alvo Multiclasse (Escala Log)")
    axes[1].set_xscale("log")
    axes[1].set_xlim(1, 55000)
    for b, v in zip(bars1, mc_counts.values[::-1]):
        axes[1].text(v * 1.15, b.get_y() + b.get_height() / 2, f"{v:,} ({v/len(df)*100:.2f}%)", va="center", fontsize=9)

    type_counts = df["Type"].value_counts().reindex(["L", "M", "H"])
    bars2 = axes[2].bar(["L (Baixa)", "M (Média)", "H (Alta)"], type_counts.values,
                        color=["#3182ce", "#38a169", "#805ad5"], edgecolor="black")
    axes[2].set_title("Qualidade do Produto (Type)")
    axes[2].set_ylim(0, 7000)
    for b, v in zip(bars2, type_counts.values):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 150, f"{v:,}\n({v/len(df)*100:.2f}%)", ha="center", fontweight="bold")

    plt.suptitle("Distribuição das Variáveis-Alvo e da Categoria de Qualidade", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig("01_eda_distribuicao_classes")

    # Gráfico 2: Histogramas e Boxplots (Normal vs Falha) + Auditoria de Outliers (IQR)
    fig, axes = plt.subplots(2, 5, figsize=(20, 7.5))
    outlier_rows = []
    for i, col in enumerate(SENSOR_COLS_RAW):
        sns.histplot(df[col], kde=True, ax=axes[0, i], color="#2b6cb0", bins=28)
        axes[0, i].set_title(col, fontsize=10, fontweight="bold")
        axes[0, i].set_xlabel("")

        sns.boxplot(x="Target", y=col, data=df, ax=axes[1, i], palette=["#63b3ed", "#fc8181"])
        axes[1, i].set_xticklabels(["Normal (0)", "Falha (1)"])
        axes[1, i].set_xlabel("")

        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        mask_out = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        fail_rate = df.loc[mask_out, "Target"].mean() * 100 if mask_out.sum() > 0 else 0.0
        outlier_rows.append({
            "Sensor": col,
            "Qtd Outliers (IQR)": int(mask_out.sum()),
            "% da Base": round(mask_out.mean() * 100, 2),
            "Taxa de Falha nos Outliers (%)": round(fail_rate, 2),
        })

    plt.suptitle("Distribuições dos Sensores (Topo) e Boxplots Normal vs. Falha (Base)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig("02_eda_sensores_boxplots")

    print("\n--- Diagnóstico de Outliers (Taxa média global de falha = 3,39%) ---")
    print(pd.DataFrame(outlier_rows))

    # Gráfico 3: Matriz de Correlação de Pearson e Fronteira Física Não Linear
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
        "Random Failures": "#38a169",
    }
    sns.scatterplot(data=df[df["Failure Type"] == "No Failure"], x="Rotational speed [rpm]", y="Torque [Nm]",
                    color="#cbd5e0", alpha=0.35, s=14, label="No Failure", ax=axes[1])
    sns.scatterplot(data=df[df["Failure Type"] != "No Failure"], x="Rotational speed [rpm]", y="Torque [Nm]",
                    hue="Failure Type", palette=palette_mc, alpha=0.9, s=38, edgecolor="black", linewidth=0.3, ax=axes[1])
    axes[1].set_title("Fronteiras Físicas Não Lineares: Rotação vs. Torque")
    axes[1].legend(title="Tipo de Falha", fontsize=8, loc="upper right")

    plt.tight_layout()
    save_fig("03_eda_correlacao_e_dispersao")
