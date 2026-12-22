# -*- coding: utf-8 -*-
"""Configurações globais, colunas, scalers e grids de hiperparâmetros."""

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
OUT_DIR = "resultados_projeto_ml"

SENSOR_COLS_RAW = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

CAT_COLS = ["Type_L", "Type_M"]
NUM_ORIG = ["air_temp", "process_temp", "speed", "torque", "tool_wear"]
NUM_ART = NUM_ORIG + ["torque_speed_ratio", "wear_speed_ratio", "temp_diff"]
NUM_FIS = NUM_ART + ["power_w", "overstrain_index"]

FEATURE_SETS = {
    "1_Originais (7)": NUM_ORIG,
    "2_Artigo (10)": NUM_ART,
    "3_Fisica (12)": NUM_FIS,
}

SCALERS = ["None", "StandardScaler", "MinMaxScaler", "RobustScaler"]


def setup_environment():
    """Configura seed, warnings, estilo dos gráficos e pasta de saída."""
    np.random.seed(SEED)
    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Ambiente pronto! Tabelas e gráficos serão salvos em:", OUT_DIR)
