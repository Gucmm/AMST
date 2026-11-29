# Previsão de hepatite A por UF com redes entre estados

Projeto de previsão mensal da incidência de hepatite A nas 27 unidades federativas (UFs) do Brasil, de 2007 a 2023. Comparamos modelos com e sem redes entre UFs, e modelos de grafo espaço-temporais.

## Estrutura

```
.
├── experimentos/          código, dados e resultados (ver experimentos/README.md)
│   ├── hepaexp/           pacote: dados, redes, modelos, avaliação, grafo (gnn.py)
│   ├── testes/            testes de vazamento e painel sintético
│   ├── dados/             painel de incidência, população (Censo 2022), malha das UFs
│   ├── resultados/        saídas dos scripts (CSVs e tempos)
│   ├── run_experimentos.py   protocolo principal (LightGBM e híbridos lineares)
│   ├── run_limiares.py       varredura de γ e redes paramétricas
│   ├── verificar_densidade.py densidade das redes inferidas por γ
│   ├── run_gnn.py            modelos de grafo x todas as redes
│   └── run_tudo.py           executa as etapas em ordem (--smoke para teste rápido)
├── pipeline_colab.ipynb   notebook principal (Colab): setup, figuras e comparações
└── resultados_finais.zip  CSVs e figuras geradas no Colab
```

## Dados

- Casos de hepatite A do SINAN, obtidos pelo PySUS (DATASUS).
- Painel mensal: 27 UFs × 204 meses (jan/2007 a dez/2023), transformado em `log(1 + incidência por 100 mil)`.
- População residente de 2022 por UF (IBGE), usada nas redes paramétricas.

## Como rodar

No Colab, use o notebook `pipeline_colab.ipynb` com o zip `experimentos.zip` no painel de arquivos. Os modelos de grafo usam GPU se houver (recomendado: T4).

Localmente:

```bash
cd experimentos
pip install -r requirements.txt
pip install torch            # necessário para run_gnn.py
python testes/test_vazamento.py
python run_tudo.py --smoke   # teste rápido em painel sintético
python run_tudo.py           # protocolo completo (horas, sobretudo os modelos de grafo)
```

## Protocolo

- Origens rolantes: 17 origens de teste, de junho de 2015 a junho de 2023, com intervalo de 6 meses.
- Horizontes de previsão: 1, 3 e 6 meses.
- Validação para escolha de hiperparâmetros: origens de junho de 2013 e junho de 2014.
- Semente única: 42.
- Métricas: MASE (escala do sazonal ingênuo) e average precision para detecção de surto.
- Comparações: mediana do MASE com bootstrap, Wilcoxon pareado sobre as origens e correção de Holm.

## Redes

- **Controle:** geográfica (fronteira terrestre) e regional (mesma região do IBGE).
- **Inferidas (até a origem):** transferência de informação, VAR com lasso, correlação de resíduos e comunidades (Louvain). Cada aresta é sorteada com probabilidade `peso^γ`.
- **Paramétricas:** blocos, tamanho populacional e combinada. Não usam incidência.

## Modelos

- Referências: sazonal ingênuo e média de 3 meses.
- Lineares: Ridge com e sem pressão da rede.
- Híbridos: LightGBM sobre a pressão da rede.
- Grafo (versões simplificadas em PyTorch): GConvGRU, DCRNN, EpiGNN e Gmamba.

## Limitações

- Os modelos de grafo são versões simplificadas, não as implementações originais.
- Os modelos GConvGRU e DCRNN usam configuração fixa, por custo computacional.
- Há uma única semente, então a variação por sorteio não é medida.
- Com 27 UFs e 17 origens de teste, o poder estatístico é limitado.
- As redes inferidas indicam sincronia e propagação estatística, não transmissão comprovada entre estados.

## Referências principais

Ver `pipeline_colab.ipynb` e o arquivo `.bib` do artigo. Principais: Hyndman & Koehler (2006), Schreiber (2000), Benjamini & Hochberg (1995), Blondel et al. (2008), Ke et al. (2017), Seo et al. (2018), Li et al. (2018), Xie et al. (2023) e Gu & Dao (2023).
