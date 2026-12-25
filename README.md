# Insulina Inteligente: predição de diabetes com Machine Learning

Projeto simples de Machine Learning aplicado à saúde: prever o risco de diabetes a partir de dados clínicos, com classificação no Scikit-learn.

## Objetivo
Identificar, a partir de glicose, pressão arterial, IMC, idade e outras variáveis clínicas, quem tem maior risco de diabetes, para priorizar quem merece investigação. O modelo apenas ajuda, não substitui o médico nem faz diagnóstico.

## Base de dados
Pima Indians Diabetes, base pública clássica: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv

## O que o projeto faz
- Carrega e explora os dados clínicos.
- Separa treino e teste e normaliza as variáveis.
- Treina Regressão Logística e Random Forest.
- Compara acurácia, precisão, sensibilidade, F-score e matriz de confusão.
- Fecha com leitura clínica: apoio à decisão, não diagnóstico.

## Tecnologias
Python, Pandas e Scikit-learn, em notebook Jupyter, executável no Google Colab.

## Como executar
Abra o notebook `predicao_diabetes.ipynb` no Google Colab ou no Jupyter e execute as células em ordem.

## Autora
Juliana Carmem Costa — estudante de Medicina (FAG) e Terapia Ocupacional (UniFatecie), ex-programadora.
GitHub: https://github.com/julianakrmem

## Evolução do projeto
- Gráficos de distribuição de glicose e IMC por diagnóstico.
- Limpeza dos zeros impossíveis em glicose, pressão, pele, insulina e IMC, preenchidos pela mediana.
- Importância das variáveis na predição.
- Curva ROC e AUC do modelo.
