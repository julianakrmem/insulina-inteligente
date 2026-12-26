"""Treina os modelos do Insulina Inteligente e exporta os números do painel.

Reproduz exatamente o notebook predicao_diabetes.ipynb: base pública Pima
Indians Diabetes, limpeza dos zeros impossíveis pela mediana, divisão
treino/teste 80/20 com estratificação e semente 42, normalização, Regressão
Logística e Random Forest. Salva os resultados em resultados.json, que é o
que o painel (index.html) mostra, e os gráficos em graficos/.

Uso:  python3 treinar_modelo.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PASTA = Path(__file__).parent
GRAFICOS = PASTA / "graficos"

URL = ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
       "pima-indians-diabetes.data.csv")
COLUNAS = ["gravidezes", "glicose", "pressao", "pele", "insulina", "imc",
           "heranca", "idade", "diabetes"]
CLINICAS = ["glicose", "pressao", "pele", "insulina", "imc"]

ROTULOS = {
    "gravidezes": "Gestações",
    "glicose": "Glicose (mg/dL)",
    "pressao": "Pressão diastólica (mmHg)",
    "pele": "Espessura da dobra cutânea (mm)",
    "insulina": "Insulina sérica (µU/mL)",
    "imc": "IMC (kg/m²)",
    "heranca": "Função de herança diabética",
    "idade": "Idade (anos)",
}

VERDE = "#14665a"
VERDE_CLARO = "#2a9d8f"
CORAL = "#e4572e"
AMBAR = "#f2a541"
AZUL = "#1f5c78"
TINTA = "#1c2430"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": TINTA,
    "axes.edgecolor": "#d7dde5",
    "axes.labelcolor": TINTA,
    "xtick.color": "#55606e",
    "ytick.color": "#55606e",
    "axes.grid": True,
    "grid.color": "#e6ebf0",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 200,
})


def salvar(figura, nome):
    GRAFICOS.mkdir(exist_ok=True)
    figura.tight_layout()
    figura.savefig(GRAFICOS / nome, bbox_inches="tight")
    plt.close(figura)
    print(nome)


def avaliar(dados, rotulo):
    """Treina os dois modelos como no notebook e devolve as métricas."""
    X = dados.drop(columns=["diabetes"])
    y = dados["diabetes"]
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    escala = StandardScaler()
    X_treino = escala.fit_transform(X_treino)
    X_teste = escala.transform(X_teste)

    saida = {}
    for nome, modelo in [
        ("Regressão Logística", LogisticRegression(max_iter=1000)),
        ("Random Forest", RandomForestClassifier(random_state=42)),
    ]:
        modelo.fit(X_treino, y_treino)
        previsao = modelo.predict(X_teste)
        probabilidade = modelo.predict_proba(X_teste)[:, 1]
        saida[nome] = {
            "acuracia": round(accuracy_score(y_teste, previsao), 4),
            "precisao": round(precision_score(y_teste, previsao), 4),
            "sensibilidade": round(recall_score(y_teste, previsao), 4),
            "f1": round(f1_score(y_teste, previsao), 4),
            "auc": round(roc_auc_score(y_teste, probabilidade), 4),
            "matriz": confusion_matrix(y_teste, previsao).tolist(),
        }
        print(rotulo, nome, saida[nome])
        if nome == "Random Forest":
            saida["_floresta"] = modelo
            saida["_escala"] = escala
            saida["_probabilidade"] = probabilidade
            saida["_y_teste"] = y_teste
    return saida


def main():
    df = pd.read_csv(URL, names=COLUNAS)
    zeros = {c: int((df[c] == 0).sum()) for c in CLINICAS}

    limpo = df.copy()
    limpo[CLINICAS] = limpo[CLINICAS].replace(0, np.nan)
    medianas = {c: float(limpo[c].median()) for c in CLINICAS}
    limpo[CLINICAS] = limpo[CLINICAS].fillna(limpo[CLINICAS].median())

    bruto = avaliar(df, "bruto")
    limpo_res = avaliar(limpo, "limpo")
    floresta = limpo_res.pop("_floresta")
    escala = limpo_res.pop("_escala")
    probabilidade = limpo_res.pop("_probabilidade")
    y_teste = limpo_res.pop("_y_teste")
    bruto.pop("_floresta"); bruto.pop("_escala")
    bruto.pop("_probabilidade"); bruto.pop("_y_teste")

    variaveis = [c for c in COLUNAS if c != "diabetes"]
    importancias = {c: round(float(v), 4) for c, v in
                    zip(variaveis, floresta.feature_importances_)}

    resultados = {
        "base": {
            "linhas": int(df.shape[0]),
            "com_diabetes": int((df["diabetes"] == 1).sum()),
            "sem_diabetes": int((df["diabetes"] == 0).sum()),
            "zeros_impossiveis": zeros,
            "medianas_usadas": medianas,
        },
        "modelos_dados_brutos": bruto,
        "modelos_dados_limpos": limpo_res,
        "importancia_variaveis": importancias,
        "faixas": {c: {"minimo": float(limpo[c].min()),
                       "mediana": float(limpo[c].median()),
                       "maximo": float(limpo[c].max())} for c in variaveis},
    }
    (PASTA / "resultados.json").write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    print("resultados.json")

    # Gráfico 1: glicose e IMC por diagnóstico
    figura, eixos = plt.subplots(1, 2, figsize=(9, 4.0))
    for eixo, coluna in zip(eixos, ["glicose", "imc"]):
        df[df["diabetes"] == 0][coluna].hist(
            ax=eixo, bins=24, alpha=0.75, color=VERDE_CLARO,
            label="Sem diabetes")
        df[df["diabetes"] == 1][coluna].hist(
            ax=eixo, bins=24, alpha=0.75, color=CORAL, label="Com diabetes")
        eixo.set_title(ROTULOS[coluna], fontsize=11, fontweight="bold")
        eixo.set_ylabel("Mulheres")
        eixo.legend(fontsize=9, frameon=False)
        eixo.grid(axis="x", visible=False)
    figura.suptitle("Quem tem diabetes se concentra nos valores mais altos",
                    x=0.02, ha="left", fontsize=13, fontweight="bold")
    salvar(figura, "glicose_imc.png")

    # Gráfico 2: importância das variáveis
    ordenadas = sorted(importancias.items(), key=lambda item: item[1])
    figura, eixo = plt.subplots(figsize=(9, 4.2))
    eixo.barh([ROTULOS[c] for c, _ in ordenadas],
              [v * 100 for _, v in ordenadas], color=VERDE_CLARO, height=0.66)
    for nome, valor in ordenadas:
        eixo.annotate(f"{valor * 100:.1f}%".replace(".", ","),
                      (valor * 100, ROTULOS[nome]),
                      textcoords="offset points", xytext=(6, -3),
                      fontsize=9, fontweight="bold", color=TINTA)
    eixo.set_xlim(0, max(v for _, v in ordenadas) * 118)
    eixo.set_xlabel("Importância na decisão da Random Forest (%)")
    eixo.grid(axis="y", visible=False)
    eixo.set_title("O que mais pesa na predição",
                   loc="left", fontsize=13, fontweight="bold")
    salvar(figura, "importancia_variaveis.png")

    # Gráfico 3: curva ROC dos dois modelos, dados limpos
    figura, eixo = plt.subplots(figsize=(7.2, 5.2))
    fpr, tpr, _ = roc_curve(y_teste, probabilidade)
    eixo.plot(fpr, tpr, color=CORAL, linewidth=2.8,
              label=f"Random Forest (AUC = "
                    f"{limpo_res['Random Forest']['auc']:.3f})".replace(".", ","))
    eixo.plot([0, 1], [0, 1], color="#8a94a6", linestyle="--", linewidth=1.4,
              label="Acaso (AUC = 0,500)")
    eixo.fill_between(fpr, tpr, color=CORAL, alpha=0.10)
    eixo.set_xlabel("Taxa de falsos positivos")
    eixo.set_ylabel("Sensibilidade")
    eixo.legend(loc="lower right", fontsize=9.5, frameon=False)
    eixo.set_title("Curva ROC: quanto o modelo separa quem tem diabetes",
                   loc="left", fontsize=13, fontweight="bold")
    salvar(figura, "curva_roc.png")

    # Gráfico 4: zeros impossíveis por variável
    figura, eixo = plt.subplots(figsize=(9, 3.8))
    nomes = [ROTULOS[c] for c in CLINICAS]
    valores = [zeros[c] / len(df) * 100 for c in CLINICAS]
    ordem = sorted(range(len(nomes)), key=lambda i: valores[i])
    nomes = [nomes[i] for i in ordem]
    valores = [valores[i] for i in ordem]
    eixo.barh(nomes, valores, color=AMBAR, height=0.62)
    for nome, valor in zip(nomes, valores):
        eixo.annotate(f"{valor:.1f}%".replace(".", ","),
                      (valor, nome), textcoords="offset points",
                      xytext=(6, -3), fontsize=9, fontweight="bold",
                      color=TINTA)
    eixo.set_xlim(0, max(valores) * 1.2)
    eixo.set_xlabel("Registros com zero impossível (% das 768 mulheres)")
    eixo.grid(axis="y", visible=False)
    eixo.set_title("O problema escondido nos dados: zeros que não existem",
                   loc="left", fontsize=13, fontweight="bold")
    salvar(figura, "zeros_impossiveis.png")


if __name__ == "__main__":
    main()
