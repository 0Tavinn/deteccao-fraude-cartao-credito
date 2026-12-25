# Detecção de Fraude em Cartões de Crédito

Projeto de machine learning para identificar transações fraudulentas em uma base extremamente
desbalanceada, comparando modelos pelas métricas que importam na classe de fraude — recall,
precisão e F1 — e explicando as decisões com SHAP.

**Autor:** Luiz Otávio de Souza Azevedo
**Notebook:** [`deteccao-fraude-cartao-credito.ipynb`](deteccao-fraude-cartao-credito.ipynb)
(com todas as saídas, tabelas e curvas salvas)

## O problema e o desbalanceamento

A base reúne **284.807 transações** de cartões de crédito, das quais apenas **492 são fraude
(0,17%)**; as outras 99,83% são normais. `Class = 1` indica fraude e `Class = 0`, transação
normal. `Time` marca o momento da transação, `Amount` o valor, e `V1` a `V28` são variáveis
transformadas por PCA para proteger a privacidade — elas ajudam o modelo a decidir, mas não têm
significado de negócio direto.

Esse desbalanceamento muda completamente a forma de avaliar. Um modelo preguiçoso que responde
"não é fraude" para tudo alcança **99,83% de acurácia** no conjunto de teste e, ao mesmo tempo,
**recall de 0%**: ele perde as 98 fraudes do teste. Acurácia alta, aqui, não significa modelo bom.

Por isso, a avaliação foca na **classe de fraude**:

- **Recall** — de todas as fraudes reais, quantas o modelo encontrou?
- **Precisão** — das transações marcadas como fraude, quantas eram fraude de verdade?
- **F1** — o equilíbrio entre recall e precisão.
- **PR-AUC** — a separação entre as classes ao longo de vários limiares, com foco na classe rara
  (mais informativa que a ROC-AUC neste cenário).

## Preparação dos dados

1. O dataset é lido no notebook diretamente pelo link público
   (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`) e **não** faz
   parte deste repositório, porque o arquivo passa do limite de 100 MB do GitHub.
2. Criação de `log_amount = np.log1p(Amount)` para reduzir o efeito de valores extremos
   (o valor máximo é 25.691, contra uma mediana de 22), descartando o `Amount` original para não
   duplicar a mesma informação em duas escalas.
3. Separação treino/teste (80/20) com `stratify`, mantendo a proporção de fraudes nos dois
   conjuntos: 394 fraudes no treino e 98 no teste.
4. Padronização com `StandardScaler` **dentro de um `Pipeline`** junto ao modelo, para o scaler
   ser ajustado só com o treino e não vazar informação do teste.
5. Peso maior para a classe rara: `class_weight="balanced"` na Regressão Logística e no Random
   Forest, e `scale_pos_weight` (razão de 577 normais para cada fraude no treino) no XGBoost.

Não há valores ausentes na base.

## Comparação dos modelos

Resultados no conjunto de teste (56.962 transações, 98 fraudes), limiar padrão de 0,5:

| Modelo | Recall (fraude) | Precisão (fraude) | F1 (fraude) | PR-AUC | Fraudes detectadas | Alertas falsos |
|---|---|---|---|---|---|---|
| Regressão Logística | 0,918 | 0,060 | 0,113 | 0,711 | 90 de 98 | 1.403 |
| Random Forest | 0,816 | 0,860 | **0,838** | 0,861 | 80 de 98 | 13 |
| XGBoost | 0,827 | 0,771 | 0,798 | **0,863** | 81 de 98 | 24 |

A Regressão Logística encontra mais fraudes, mas marca 1.403 transações normais como fraude —
inviável para uma equipe revisar. Random Forest e XGBoost têm desempenho parecido, com o Random
Forest à frente no F1 e na precisão, e o XGBoost levemente à frente na PR-AUC e no ROC-AUC
(0,978 contra 0,966). O notebook também mostra as curvas ROC e de precisão-recall dos três
modelos; a segunda é a mais útil aqui, porque olha só para a classe de fraude.

### Ajuste de hiperparâmetros (GridSearchCV)

A busca de hiperparâmetros do XGBoost (`max_depth`, `learning_rate`, `subsample`), com validação
cruzada estratificada e escolha pelo **recall**, encontrou `max_depth=3`, `learning_rate=0,05` e
`subsample=1,0`, com recall médio de 0,853 na validação. No teste, porém, esse modelo teve recall
de 0,888 com precisão de apenas 0,276 (228 alertas falsos) e F1 de 0,421 — pior que o XGBoost
inicial. A lição prática: **otimizar só o recall cobra o preço na precisão**, e por isso esse
modelo não foi o escolhido como final.

### Undersampling x oversampling

Testando as duas estratégias de reamostragem (somente no treino, com a mesma Regressão Logística
sem `class_weight`, para isolar o efeito): ambas elevaram o recall para 0,918, mas com precisão
em torno de 0,05–0,06 e mais de 1.400 alertas falsos. O oversampling se saiu melhor que o
undersampling na PR-AUC (0,710 contra 0,456), porque o undersampling descarta quase todas as
transações normais do treino. Mesmo assim, nenhuma das duas superou os modelos de árvore com peso
de classe.

## Limiar de decisão escolhido

O modelo final é o **Random Forest em Pipeline com limiar de decisão 0,3** (em vez do padrão 0,5):

| Limiar | Recall | Precisão | F1 | Fraudes detectadas | Alertas falsos |
|---|---|---|---|---|---|
| 0,5 | 0,816 | 0,860 | 0,838 | 80 de 98 | 13 |
| **0,3** | **0,847** | **0,776** | **0,810** | **83 de 98** | **24** |

Baixar o limiar captura 3 fraudes reais a mais ao custo de 11 alertas falsos adicionais — uma
troca razoável quando deixar uma fraude passar custa mais caro do que revisar um alerta. O
notebook varre limiares de 0,1 a 0,9 para o Random Forest e para o XGBoost, para essa escolha ser
feita com números: limiares ainda menores (0,2 e 0,1) capturam mais fraudes, mas a precisão cai
rápido.

## O que o SHAP mostrou

A explicação foi feita sobre o modelo final (Random Forest), em uma amostra com todas as 98
fraudes do teste e 1.000 transações normais sorteadas.

- As variáveis que mais pesam nas decisões, pela importância média do SHAP, são **V14, V12, V4 e
  V10**, seguidas de V3, V11 e V17. É o mesmo grupo que lidera a importância das variáveis do
  Random Forest (V14 com 0,184, V4 com 0,119, V10 com 0,109, V12 com 0,097 e V17 com 0,087), o
  que indica um sinal consistente, e não ruído de um único método.
- A direção do efeito também é legível no gráfico beeswarm: valores **baixos** de V14, V12, V10 e
  V17 empurram a decisão para "fraude", enquanto valores **altos** de V4 e V11 fazem o mesmo.
  `Time` e `log_amount` têm peso pequeno perto desses componentes.
- Na fraude real detectada com maior confiança (probabilidade próxima de 1), as maiores
  contribuições a favor de "fraude" foram V14, V10, V17 e V12, todas com valores muito baixos.
- Na fraude real que o modelo deixou passar (probabilidade próxima de 0), nenhuma variável
  apresentou o padrão típico de fraude: todas as contribuições do SHAP apontaram para "normal",
  com V4, V12 e V3 pesando mais contra a detecção. Ou seja, ela escapou porque, nos componentes
  observados, parecia uma transação comum.

Como `V1`–`V28` são componentes de PCA, o SHAP explica **o comportamento do modelo**, mas não o
motivo de negócio por trás de cada componente.

## O que mudei em relação ao roteiro da Expert

- **Modelo trivial de referência:** medi o modelo "tudo normal" (99,83% de acurácia, 0% de recall)
  para deixar explícito por que a acurácia engana neste problema.
- **PR-AUC na comparação**, além das curvas ROC e precisão-recall, por ser a métrica de ranking
  mais informativa para a classe rara.
- **Varredura completa de limiares** (0,1 a 0,9) para XGBoost e Random Forest, em vez de testar só
  0,5 e 0,3 — e o Random Forest também em `Pipeline` com ajuste de limiar, como sugerido nas
  ideias de evolução.
- **Undersampling e oversampling testados e comparados** pelo recall, precisão, F1 e PR-AUC,
  seguindo a regra de decidir testando.
- **GridSearchCV avaliado criticamente:** em vez de adotar automaticamente o modelo escolhido pelo
  recall, conferi precisão, F1 e PR-AUC no teste e mostrei que ele piorou o equilíbrio — por isso
  o modelo final é o Random Forest com limiar 0,3.
- **SHAP também no erro:** além de explicar uma fraude detectada com alta confiança, expliquei uma
  fraude real que o modelo deixou passar, para entender o que pesou contra a detecção.
- **Preparação sem vazamento:** `log_amount` substitui o `Amount` original (sem duplicar a
  informação) e o `StandardScaler` fica dentro do `Pipeline`, ajustado apenas no treino.

## Como executar

O notebook foi feito para rodar no Google Colab ou localmente, do início ao fim, sem célula
quebrada. A primeira célula instala `xgboost` e `shap` caso estejam faltando.

Localmente:

```bash
pip install -r requirements.txt
jupyter notebook deteccao-fraude-cartao-credito.ipynb
```

O dataset é baixado automaticamente pelo link dentro do notebook.

## Estrutura do repositório

```
deteccao-fraude-cartao-credito/
├── deteccao-fraude-cartao-credito.ipynb   # notebook executado, com tabelas e curvas
├── README.md                              # este arquivo
├── requirements.txt                       # bibliotecas utilizadas
└── .gitignore                             # mantém o dataset fora do repositório
```

## Limitações e próximos passos

- `V1`–`V28` são componentes de PCA: o SHAP mostra quais componentes pesaram, mas não o motivo de
  negócio. Variáveis interpretáveis (canal, dispositivo, histórico do cliente) ajudariam a equipe
  de fraude a agir sobre os alertas.
- O limiar ideal depende do custo real de cada erro. Com o custo de uma fraude perdida e o custo
  de revisar um alerta, o limiar pode ser escolhido minimizando o custo total esperado.
- A base cobre dois dias de transações de 2013. Um sistema real precisaria de validação temporal
  (treinar no passado, testar no futuro) e monitoramento de drift.
- Evoluções futuras: ampliar a grade do GridSearchCV, criar variáveis de comportamento ao longo
  do tempo e testar outros classificadores, sempre comparando pelo recall e pela PR-AUC da classe
  de fraude.
