# Manutenção Preditiva com Machine Learning (AI4I 2020)

Projeto em grupo (Grupo 6) para prever falhas em máquinas industriais e classificar o tipo de falha.

**Integrantes:** Bruno Alberto, João Vinícius, Renan de Castro e Vitor Felipe.

## Notebooks

| Arquivo | Conteúdo |
|---|---|
| [`Exp_Dados_JoãoV.ipynb`](Exp_Dados_Jo%C3%A3oV.ipynb) | Exploração de dados, parte 1: visão geral, variáveis-alvo, valores ausentes e estatísticas descritivas |
| [`Exploracao_Parte_2_JoaoVinicius.ipynb`](Exploracao_Parte_2_JoaoVinicius.ipynb) | Exploração de dados, parte 2: distribuições, relações com o alvo e planejamento da modelagem |
| [`projeto_executado.ipynb`](projeto_executado.ipynb) | Estudo experimental executado: classificação binária e multiclasse, validação estatística e SHAP |

## Base de dados

[Machine Predictive Maintenance Classification](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification) (Kaggle), com 10.000 registros. O CSV não está incluído no repositório.

## Como executar

Os notebooks foram feitos para o Google Colab.

- Nos dois notebooks de exploração, envie o arquivo `predictive_maintenance.csv` quando solicitado.
- O `projeto_executado.ipynb` baixa a base pelo `kagglehub`.
