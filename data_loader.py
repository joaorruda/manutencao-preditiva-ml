# -*- coding: utf-8 -*-
"""Download da base AI4I 2020, engenharia de atributos e splits estratificados."""

import os
import numpy as np
import pandas as pd
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from config import SEED


def load_raw_data():
    """Baixa e carrega a base AI4I 2020 diretamente do Kaggle."""
    dataset_dir = kagglehub.dataset_download("shivamb/machine-predictive-maintenance-classification")
    csv_file = [f for f in os.listdir(dataset_dir) if f.endswith(".csv")][0]
    df = pd.read_csv(os.path.join(dataset_dir, csv_file))
    print(f"Dimensões: {df.shape[0]:,} linhas x {df.shape[1]} colunas")
    print(f"Valores ausentes: {df.isna().sum().sum()} | Linhas duplicadas: {df.duplicated().sum()}\n")
    return df


def build_feature_table(df):
    """Cria tabela limpa com as features originais, do artigo e físicas."""
    data_full = df.drop(columns=["UDI", "Product ID"]).rename(columns={
        "Air temperature [K]": "air_temp",
        "Process temperature [K]": "process_temp",
        "Rotational speed [rpm]": "speed",
        "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear",
        "Target": "failure",
    })
    data_full = pd.get_dummies(data_full, columns=["Type"], drop_first=True, dtype=int)

    # Features do artigo (Sharma et al., 2026)
    data_full["torque_speed_ratio"] = data_full["torque"] / data_full["speed"]
    data_full["wear_speed_ratio"] = data_full["tool_wear"] / data_full["speed"]
    data_full["temp_diff"] = data_full["process_temp"] - data_full["air_temp"]

    # Features físicas propostas (Mecânica Clássica)
    data_full["power_w"] = data_full["torque"] * data_full["speed"] * (2 * np.pi / 60.0)
    data_full["overstrain_index"] = data_full["torque"] * data_full["tool_wear"]
    return data_full


def get_binary_split(data_full):
    """Split Holdout Estratificado 80/20 para a tarefa binária."""
    strat_bin = data_full["failure"].astype(str) + "_" + data_full["Failure Type"].astype(str)
    idx_tr, idx_te = train_test_split(
        data_full.index, test_size=0.20, stratify=strat_bin, random_state=SEED
    )
    ytr = data_full.loc[idx_tr, "failure"].values
    yte = data_full.loc[idx_te, "failure"].values
    pos_weight = float((ytr == 0).sum() / (ytr == 1).sum())
    print(f"Split Binário -> Treino: {len(idx_tr):,} ({ytr.sum()} falhas = {ytr.mean()*100:.2f}%) | "
          f"Teste: {len(idx_te):,} ({yte.sum()} falhas = {yte.mean()*100:.2f}%)")
    return idx_tr, idx_te, ytr, yte, pos_weight


def get_multiclass_split(data_full):
    """Remove as 9 linhas contraditórias e gera split estratificado 80/20."""
    mask_valid = ~((data_full["failure"] == 1) & (data_full["Failure Type"] == "No Failure"))
    data_mc = data_full.loc[mask_valid].copy().reset_index(drop=True)

    le_mc = LabelEncoder().fit(data_mc["Failure Type"])
    classes_mc = list(le_mc.classes_)
    normal_idx = classes_mc.index("No Failure")
    y_all = le_mc.transform(data_mc["Failure Type"])

    idx_tr, idx_te = train_test_split(
        data_mc.index, test_size=0.20, stratify=y_all, random_state=SEED
    )
    ytr, yte = y_all[idx_tr], y_all[idx_te]
    print(f"Split Multiclasse ({len(data_mc):,} válidos) -> Treino: {len(idx_tr):,} | Teste: {len(idx_te):,}")
    dist_mc = pd.DataFrame({
        "Classe": classes_mc,
        "Treino": [int((ytr == i).sum()) for i in range(len(classes_mc))],
        "Teste": [int((yte == i).sum()) for i in range(len(classes_mc))],
    })
    print(dist_mc)
    return data_mc, idx_tr, idx_te, ytr, yte, classes_mc, normal_idx
