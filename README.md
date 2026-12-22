# Manutenção Preditiva Industrial com Machine Learning (AI4I 2020)

Estudo experimental modular em Python para **manutenção preditiva industrial** utilizando a base **AI4I 2020 Predictive Maintenance** (10.000 registros de sensores IIoT). O projeto compara dois problemas independentes:
1. **Classificação Binária (`Target`):** prever se a máquina vai falhar (`0` = Normal vs. `1` = Falha).
2. **Classificação Multiclasse (`Failure Type`):** diagnosticar a causa raiz entre 6 estados operacionais (`No Failure`, `Heat Dissipation Failure`, `Power Failure`, `Overstrain Failure`, `Tool Wear Failure` e `Random Failures`).

---

## Estrutura do Projeto

O código foi reorganizado em módulos independentes por responsabilidade:

```text
projeto_ml_ai4i/
├── config.py                  # Constantes globais (SEED, OUT_DIR, colunas, scalers e grids)
├── utils.py                   # Funções auxiliares (métricas, interpretação, pré-processamento, I/O)
├── data_loader.py             # Download via KaggleHub, feature engineering e splits estratificados
├── eda.py                     # Parte 1: Análise Exploratória de Dados (unificada)
├── binary_pipeline.py         # Parte 2: Experimentos binários B1 a B5
├── multiclass_pipeline.py     # Parte 3: Experimentos multiclasse M1 a M5
├── stats_and_xai.py           # Testes estatísticos (10-Fold, Friedman, Wilcoxon-Holm) e SHAP (B6/B7, M6/M7)
├── main.py                    # Orquestrador principal que executa todo o fluxo e exibe os gráficos
├── requirements.txt           # Dependências do projeto
├── legacy_eda/                # Scripts originais preservados como referência histórica
│   ├── Exp_Dados.py
│   └── Exp_P2.py
└── resultados_projeto_ml/     # Criada automaticamente com os CSVs e gráficos PNG gerados
```

### Descrição dos Módulos

* **`config.py`**: centraliza a semente de reprodutibilidade (`SEED = 42`), o diretório de saída (`resultados_projeto_ml/`), as listas de atributos (`NUM_ORIG`, `NUM_ART`, `NUM_FIS`, `CAT_COLS`), os conjuntos de *Feature Engineering* e os *scalers*.
* **`utils.py`**: reúne funções compartilhadas pelas pipelines (`save_fig`, `save_table`, `make_prep`, `eval_binary`, `eval_multi`, `interpret_binary`, `interpret_multi`).
* **`data_loader.py`**: baixa o dataset automaticamente via `kagglehub`, cria as features do artigo (*Sharma et al.*, 2026) e as features físicas (`power_w`, `overstrain_index`), e entrega os splits estratificados 80/20 (10.000 linhas no binário; 9.991 linhas válidas no multiclasse após remover as 9 contradições `Target=1` e `No Failure`).
* **`eda.py`**: unifica a análise exploratória principal com as checagens adicionais de `Exp_Dados.py` (`info()`, amostra aleatória, valores ausentes) e `Exp_P2.py` (duplicatas, cardinalidade e médias por classe).
* **`binary_pipeline.py`** e **`multiclass_pipeline.py`**: executam a progressão controlada (`B1`–`B5` e `M1`–`M5`):
  * **B1 / M1:** *baseline* cru (sem normalização, sem *feature engineering*, sem balanceamento).
  * **B2 / M2:** comparação de normalizadores (`None`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`).
  * **B3 / M3:** ablação de engenharia de atributos (`1_Originais (7)`, `2_Artigo (10)`, `3_Fisica (12)`).
  * **B4 / M4:** tratamento de desbalanceamento (`Sem Tratamento`, `Pesos de Classe`, `SMOTE` dentro do `ImbPipeline`).
  * **B5 / M5:** otimização com `GridSearchCV` (5-Fold CV), diagnóstico de *overfitting*, tempo de treino/predição, matrizes de confusão, curvas ROC/PR e *Threshold Tuning* (OOF no binário).
* **`stats_and_xai.py`**: centraliza a validação estatística (`10-Fold Stratified CV`, teste de **Friedman** e *post-hoc* de **Wilcoxon** com correção de **Holm-Bonferroni**) e a explicabilidade **SHAP** (`TreeExplainer`, `LinearExplainer` e `KernelExplainer`).
* **`main.py`**: executa todas as etapas na ordem correta e abre todos os gráficos ao final com um único `plt.show()`.

---

## Como Executar

### 1. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 2. Rodar o projeto completo

```bash
python main.py
```

> **Observação:** na primeira execução, o `kagglehub` fará o download automático da base `shivamb/machine-predictive-maintenance-classification`.

---

## Modelos Avaliados

* **Logistic Regression** (*baseline* linear)
* **Decision Tree**
* **Random Forest** (*Bagging*)
* **XGBoost** (*Boosting*)
* **LightGBM** (*Boosting*)
* **SVM (RBF)**

---

## Saídas Geradas

Todos os artefatos são salvos automaticamente na pasta `resultados_projeto_ml/`:
* **Tabelas (`.csv`):** estatísticas descritivas, resultados de cada experimento (`B1`–`B7` e `M1`–`M7`), resumos do 10-Fold CV, testes Wilcoxon-Holm e comparativos SHAP.
* **Gráficos (`.png`, 200 DPI):** distribuições da EDA, boxplots, correlação, heatmaps de normalização, barras de ablação, matrizes de confusão, curvas ROC e Precision-Recall, *threshold tuning*, boxplots estatísticos e gráficos SHAP (*summary bar*, *beeswarm*, *dependence plots* e *heatmaps* por tipo de falha).

---

## Referências Principais

* **Matzka, S. (2020).** *Explainable Artificial Intelligence for Predictive Maintenance Applications*. IEEE AI4I, 69–74.
* **Sharma, A. et al. (2026).** *Machine Learning-Based Predictive Maintenance and Fault Diagnosis for Intelligent Mechanical Systems*.
* **Demšar, J. (2006).** *Statistical Comparisons of Classifiers over Multiple Data Sets*. JMLR, 7, 1–30.
* **Lundberg, S. M. et al. (2020).** *From local explanations to global understanding with explainable AI for trees*. Nature Machine Intelligence, 2(1), 56–67.