# Favorabilidade exploratória na Bacia de Sergipe

Dados e código do artigo **Um Arcabouço Computacional em Dois Estágios para
Mapeamento de Favorabilidade Exploratória com Dados Públicos Geoquímicos e
Geofísicos: Aplicação na Bacia de Sergipe**, de Lorenzo Leopoldino Ansolin,
Kenny Douglas Gretzkie, Rodrigo Ivan Goytia Mejia e Gerson Fauth.

O estudo integra dados geoquímicos, estruturais e geofísicos. O fluxo estima
espessuras amostradas por Random Forest, interpola indicadores por processos
gaussianos, calcula a acessibilidade por Dijkstra e ajusta um classificador
Random Forest avaliado em cinco grupos de blocos espaciais.

## Dados e figuras

| Caminho | Conteúdo |
|---|---|
| [`data/base_compilada/`](data/base_compilada/) | 21 tabelas CSV do estudo, com contagens e hashes SHA-256. |
| [`data/README.md`](data/README.md) | Dicionário de campos, unidades, chaves e origem dos insumos. |
| [`reference/`](reference/) | GeoTIFFs de favorabilidade e suporte na grade completa, recorte operacional em GeoJSON e contagens por quadrante. |
| [`reference/figuras_do_manuscrito/`](reference/figuras_do_manuscrito/) | Figuras 1 a 10 do PDF `Artigo_Sergipe_Conexao_Ciencia5.pdf`. |
| [`study/`](study/) | Código e insumos usados para reconstruir a base e recalcular os modelos. |
| [`manifesto_insumos.json`](manifesto_insumos.json) | Tamanho e SHA-256 dos insumos e dos dados e figuras de referência. |

## Figuras do manuscrito

Os PNGs de referência foram extraídos de `Artigo_Sergipe_Conexao_Ciencia5.pdf`
e preservam as dimensões e os pixels RGB das imagens incorporadas. O
[manifesto](manifesto_insumos.json) registra o SHA-256 do PDF e identifica a
página e o objeto de imagem de cada figura. A numeração da tabela conta as
páginas do PDF a partir de 1.

| Figura | Página | Conteúdo |
|---|---:|---|
| [1](reference/figuras_do_manuscrito/fig01_pocos_e_dominio.png) | 5 | Poços classificados e falhas |
| [2](reference/figuras_do_manuscrito/fig02_fluxo_pipeline.png) | 7 | Fluxo de processamento |
| [3](reference/figuras_do_manuscrito/fig03_regressor_espessura.png) | 8 | Regressor de espessuras |
| [4](reference/figuras_do_manuscrito/fig04_custos_dijkstra.png) | 11 | Custo relativo e custo acumulado |
| [5](reference/figuras_do_manuscrito/fig05_acessibilidade_e_fontes.png) | 12 | Acessibilidade, controles geoquímicos e células-fonte |
| [6](reference/figuras_do_manuscrito/fig06_densidade_e_pesos.png) | 13 | Densidade e pesos relativos dos poços |
| [7](reference/figuras_do_manuscrito/fig07_blocos_e_folds.png) | 14 | Grupos espaciais. As contagens por classe estão na Tabela 1 do artigo. |
| [8](reference/figuras_do_manuscrito/fig08_roc_precision_revocacao.png) | 16 | Curvas ROC e precisão–revocação |
| [9](reference/figuras_do_manuscrito/fig09_shapley.png) | 17 | Contribuições dos atributos ao classificador |
| [10](reference/figuras_do_manuscrito/fig10_favorabilidade_e_suporte.png) | 18 | Favorabilidade exploratória e suporte geoquímico por faixas |

Com uma cópia do PDF, execute `python conferir_artigo.py --pdf CAMINHO_DO_PDF`
para verificar os números do artigo e a igualdade dos pixels das dez figuras.

## Acesso, citação e reúso

O acesso à cópia privada no GitHub exige autorização. A seção
[Origem dos insumos](data/README.md#origem-dos-insumos) identifica os arquivos
usados no estudo e indica onde consultar as fontes da ANP e do REATE.

Cite a versão dos dados junto à referência do artigo. Antes do depósito com DOI,
registre o identificador da revisão consultada (`git rev-parse HEAD`).

> Lorenzo Leopoldino Ansolin, Kenny Douglas Gretzkie, Rodrigo Ivan Goytia Mejia
> e Gerson Fauth (2026). *Favorabilidade exploratória na Bacia de Sergipe: dados
> e código do artigo*. Conjunto de dados, GitHub.
> [Repositório](https://github.com/lorenzo-br/favorabilidade-exploratoria-sergipe).

Para a referência do artigo, a opção **Cite this repository** do GitHub usa o
arquivo [`CITATION.cff`](CITATION.cff). Quando houver um depósito, cite o DOI
da versão dos dados usada no artigo.

O código e a documentação de autoria do projeto têm [licença MIT](LICENSE).
Consulte os [direitos de reúso](data/README.md#direitos-de-reúso) para os termos
dos componentes de terceiros, dos insumos e dos resultados derivados.

## Conferir os números do artigo

Clone o repositório e prepare um ambiente com Python 3.12. Em Linux ou macOS:

```bash
git clone https://github.com/lorenzo-br/favorabilidade-exploratoria-sergipe.git
cd favorabilidade-exploratoria-sergipe
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python conferir_artigo.py
```

No Windows PowerShell, dentro do clone:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe conferir_artigo.py
```

O comando verifica os hashes e recalcula os indicadores a partir dos CSVs e
GeoTIFFs congelados. Ele confere os 246 poços e os cinco grupos espaciais,
os 9.101 registros geoquímicos, as contagens e o erro da imputação de espessura,
as distâncias das fontes de Dijkstra, as contribuições de Shapley e o percentual
de células por grupo de escore e suporte. Os escores de teste reunidos resultam
em ROC-AUC **0,6026** e precisão média **0,2777**.

`python verificar_reproducao.py` verifica tamanhos e hashes.
`python auditar_base.py` reconstrói a seleção de poços a partir do cadastro.
`python -m unittest discover -s tests -v` executa os testes numéricos e os de
estrutura dos dados. Estes últimos usam o [catálogo DCAT](metadados.jsonld)
e o [esquema CSVW](data/base_compilada/csvw-metadata.json) para conferir os
arquivos, cabeçalhos, tipos e chaves.

## Recalcular a partir dos insumos

No ambiente acima, execute `python reproduzir.py` para reconstruir a base a
partir dos insumos. Em seguida, `python conferir_artigo.py --recalculado`
confere os indicadores do artigo nas saídas geradas. A grade de 1.542.072
células pode exigir vários GB de memória. O fluxo gera 14 figuras
quantitativas em PNG, PDF e SVG. A apresentação gráfica das figuras
recalculadas pode variar em relação aos PNGs extraídos do artigo. As Figuras 2
e 3 são diagramas do manuscrito e estão disponíveis nos PNGs de referência.

| Produto | Saída |
|---|---|
| Tabelas compiladas | `outputs/base_compilada/` |
| Camadas, predições, GeoTIFFs e metadados | `study/independent_figures/derived/` e `study/independent_figures/dados_derivados/` |
| Figuras 1, 4 a 10 e S1 a S6 | `study/independent_figures/figuras/` |
| Ambiente e comparação numérica | `outputs/ambiente.json` e `outputs/comparacao_referencia.json` |

Para exportar os GeoTIFFs recortados a partir das grades de referência,
execute `python study/independent_figures/gerar_rasters_recortados.py --referencia`.
Os mapas com NoData fora do recorte são gravados em `outputs/mapas_recortados/`.

Para gerar a Figura 10 por faixas a partir dos rasters congelados do artigo,
execute `python study/independent_figures/gerar_figura_10_faixas.py`. Os dois
painéis usam seis faixas de visualização. O escore inclui o limiar de 0,25 e o
suporte inclui o de 0,35. Os contornos são interpolados entre centros das
células da grade original.

**Verificação do recálculo.** Em cópias limpas no Windows e no Ubuntu,
com as dependências fixadas, os 246 escores de teste e todas as células do
mapa de favorabilidade coincidiram com a referência. A diferença máxima no
índice de suporte foi de 1,46 × 10⁻¹¹. As execuções recuperaram ROC-AUC de
0,6025641026, precisão média de 0,2777124975 e 173.654 células com escore
alto e suporte baixo no recorte (46,78%). A comparação retorna erro quando
uma diferença excede a tolerância.

A ponderação por densidade usa a [exponencial escalar de referência](study/independent_figures/pesos_espaciais.py),
que reproduz o arredondamento da SVML usada pelo NumPy 2.3.5 com AVX-512.
Diferenças nos últimos bits dos pesos podiam mudar as divisões das árvores.
O módulo mantém o cálculo de referência em processadores com diferentes
conjuntos de instruções.

## Interpretação

O escore mede favorabilidade relativa. O índice de suporte combina a
distribuição dos controles com as variâncias preditivas dos GPRs.
O recorte é operacional e abrange 245 dos 246 poços. Os caminhos e as fontes
de Dijkstra representam hipóteses do modelo. A imputação usa nove intervalos
medidos em quatro poços. Registros de uma mesma planilha ou de planilhas
diferentes podem representar amostras repetidas.
