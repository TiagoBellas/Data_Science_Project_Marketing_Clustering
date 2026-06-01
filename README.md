# Data Science Project: Marketing Customer Clustering

Projeto de **segmentação de clientes para marketing/CRM** com métodos de clustering não supervisionado, desenvolvido para Data Mining I. O objetivo é descobrir grupos naturais de clientes a partir de variáveis demográficas, comportamento de compra, histórico transacional, utilização de promoções e localização aproximada.

## Visão geral

O dataset `customer_info.csv` contém 16.978 clientes e 25 variáveis originais, incluindo dados demográficos, composição do agregado familiar, visitas a lojas, reclamações, gastos vitalícios por categoria, percentagem de produtos comprados em promoção, ano da primeira transação e coordenadas geográficas.

A solução principal usa **K-Means comportamental com k=5**, selecionado por equilíbrio entre qualidade estatística e utilidade de negócio. O relatório compara também SOM e K-Means geográfico, concluindo que o K-Means comportamental é a melhor opção operacional para marketing e CRM, enquanto a geolocalização deve ser usada como camada complementar regional.

## Estrutura do repositório

```text
.
├── data/
│   └── customer_info.csv
├── notebooks/
│   └── DM1_2526_Group_52_Notebook.ipynb
├── reports/
│   └── DM1_2526_Group_52_Report.pdf
├── src/
│   └── clustering_pipeline.py
├── outputs/
│   ├── clustered_customers.csv
│   ├── cluster_profile.csv
│   └── model_metrics.csv
├── models/
│   └── kmeans_customer_segmentation.joblib
├── requirements.txt
├── .gitignore
└── README.md
```

## Principais resultados de negócio

| Cluster | Segmento | Interpretação | Ação recomendada |
|---:|---|---|---|
| 0 | Mature demanding families | Famílias maduras, valor médio e maior sensibilidade a reclamações | Retenção, qualidade de serviço e resolução rápida de problemas |
| 1 | Premium focused customers | Clientes de ticket elevado por produto, baixa dependência de promoções | Ofertas premium, early access e cross-sell de maior margem |
| 2 | Intensive family shoppers | Principal segmento de valor, famílias com cabaz amplo | Programas de fidelização familiares, bundles recorrentes e share-of-wallet |
| 3 | Regular families | Famílias regulares, ticket sólido e baixa dependência promocional | Aumentar frequência e largura do cabaz com campanhas de essenciais |
| 4 | Promotion opportunists | Alta variedade, baixo valor por item e forte dependência de promoções | Cupões personalizados, cashback e bundles que protejam margem |

## Como executar

1. Criar e ativar ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Instalar dependências:

```bash
pip install -r requirements.txt
```

3. Executar pipeline principal:

```bash
python src/clustering_pipeline.py --input data/customer_info.csv
```

O script gera:

- `outputs/clustered_customers.csv`: dataset enriquecido com o cluster atribuído;
- `outputs/cluster_profile.csv`: perfil mediano por cluster;
- `outputs/model_metrics.csv`: métricas de avaliação do modelo;
- `models/kmeans_customer_segmentation.joblib`: pipeline treinado com imputação, standardização e K-Means.

## Notas metodológicas

A preparação dos dados inclui extração do nível de educação a partir do nome, cálculo da idade na primeira transação, clipping da variável de promoção para o intervalo `[0, 1]`, conversão para percentagem, correção da hora `24` para `0`, cálculo do gasto total, cálculo do gasto por produto distinto, transformação `log1p` dos gastos, imputação por mediana e standardização.

O modelo primário utiliza K-Means com cinco clusters para maximizar interpretabilidade e acionabilidade. Embora `k=4` apresente a melhor silhouette no teste exploratório, `k=5` mantém uma silhouette próxima e oferece granularidade adicional para campanhas de marketing.

## Autores

- João Galamba - 20250131
- Tamara Arakelyan - 20250290
- Thiago Bellas - 20231131
