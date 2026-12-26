# Insulina Inteligente: predição de diabetes com Machine Learning

Projeto de Machine Learning aplicado à saúde: prever o risco de diabetes a
partir de dados clínicos simples, com classificação no scikit-learn, e ler o
resultado com olho clínico, incluindo o que o modelo erra.

**Painel publicado:** https://julianakrmem.github.io/insulina-inteligente/

## Autora

**Juliana Carmem Costa**, estudante de Medicina na Faculdade de Guarulhos
(FAG) e de Terapia Ocupacional no Centro Universitário UniFatecie,
ex-programadora.
GitHub: https://github.com/julianakrmem

## Objetivo

Identificar, a partir de glicose, pressão arterial, IMC, idade e outras
variáveis clínicas, quem tem maior risco de diabetes, para priorizar quem
merece investigação. O modelo apenas ajuda, não substitui o médico nem faz
diagnóstico.

## Base de dados

Pima Indians Diabetes, base pública clássica, 768 mulheres, 268 com diabetes:
https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv

## O que o projeto faz

- Carrega e explora os dados clínicos.
- Trata os zeros impossíveis em glicose, pressão, dobra cutânea, insulina e
  IMC, que são dado faltante gravado como zero, preenchendo pela mediana.
  São 48,7% dos registros de insulina e 29,6% dos de dobra cutânea.
- Separa treino e teste (80/20, estratificado, semente 42) e normaliza as
  variáveis.
- Treina Regressão Logística e Random Forest.
- Compara acurácia, precisão, sensibilidade, F1, AUC e matriz de confusão.
- Mostra a importância das variáveis e a curva ROC.
- Fecha com leitura clínica: apoio à decisão, não diagnóstico.

## Resultado

Com os dados limpos, no conjunto de teste:

| Modelo | Acurácia | Precisão | Sensibilidade | F1 | AUC |
| --- | --- | --- | --- | --- | --- |
| Regressão Logística | 70,8% | 60,0% | 50,0% | 54,5% | 0,813 |
| Random Forest | 77,9% | 71,7% | 61,1% | 66,0% | 0,818 |

A Random Forest encontrou 33 das 54 mulheres com diabetes do teste e deixou
passar 21. É um bom instrumento para priorizar quem investigar, e um péssimo
substituto para o diagnóstico, que se faz com glicemia de jejum, hemoglobina
glicada ou teste oral de tolerância.

As variáveis que mais pesam são glicose (27,4%), IMC (16,2%), função de
herança diabética (12,5%) e idade (11,3%), ordem compatível com a fisiologia.

## Limites

- Base pequena, antiga e de uma população só, com prevalência de diabetes de
  34,9%. Não representa o Brasil, homens nem crianças, e o modelo não deve ser
  aplicado em outra população sem revalidação.
- Quase metade dos valores de insulina faltava e foi preenchida pela mediana.
- Uma única divisão treino e teste, sem validação cruzada.
- Conteúdo educacional. Não é calculadora de risco para uso pessoal.

## Tecnologias

Python, Pandas, NumPy, scikit-learn e Matplotlib, em notebook Jupyter
executável no Google Colab, mais o painel em HTML publicado com GitHub Pages.

## Como executar

```bash
pip install -r requirements.txt
python3 treinar_modelo.py   # treina os modelos, gera resultados.json e graficos/
```

Ou abra o notebook `predicao_diabetes.ipynb` no Google Colab ou no Jupyter e
execute as células em ordem.

## Estrutura

- `index.html`: o painel publicado
- `predicao_diabetes.ipynb`: o notebook do projeto
- `treinar_modelo.py`: reproduz o notebook e exporta os números do painel
- `resultados.json`: métricas e estatísticas geradas pelo script
- `graficos/`: imagens usadas no painel

## Projetos irmãos

- [Fraturas que Falam](https://julianakrmem.github.io/fraturas-que-falam/):
  fraturas não acidentais na infância em dados do SUS
- [Pé Torto em Números](https://julianakrmem.github.io/pe-torto-em-numeros/):
  o pé torto congênito no SUS em dados
- [PediDose](https://julianakrmem.github.io/pedidose/): calculadora de dose
  pediátrica com base científica
- [OrtoScore](https://julianakrmem.github.io/ortoscore/): escores ortopédicos
  com base científica

## Licença

MIT. Conteúdo educacional, não substitui avaliação médica.
