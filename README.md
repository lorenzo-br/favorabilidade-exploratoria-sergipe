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
| [`metadados.jsonld`](metadados.jsonld) | Catálogo DCAT em JSON-LD com autoria, cobertura, fontes, regras de acesso e links para os dados. |
| [`csvw-metadata.json`](data/base_compilada/csvw-metadata.json) | Esquema CSVW das tabelas compiladas e da tabela de quadrantes, com tipos, chaves, nulos e unidades. |
| [`reference/`](reference/) | GeoTIFFs de favorabilidade e suporte, recorte, quadrantes e metadados. Os GeoTIFFs com sufixo `_recorte_provisorio` correspondem ao domínio de apresentação. |
| [`reference/figuras_do_manuscrito/`](reference/figuras_do_manuscrito/) | Figuras 1 a 10 extraídas do PDF do artigo e figuras S1 a S6 da versão suplementar. |
| [`study/`](study/) | Código e insumos usados para reconstruir a base e recalcular os modelos. |
| [`manifesto_insumos.json`](manifesto_insumos.json) | Tamanho e SHA-256 dos insumos e dos dados e figuras de referência. |

Os dados e figuras correspondem ao PDF `Artigo_Sergipe_ABNT_Revisado (1).pdf`
(SHA-256 `5658906536d1f9a5ee8db032eb3dbc09e1de2a3f67e9ab7b907c8ab1381daa41`).
As figuras suplementares foram conferidas com o documento *Material suplementar*
da revisão `92e0a87`. As Figuras 2 e 3 são diagramas do manuscrito.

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
`python -m unittest discover -s tests -v` executa os testes numéricos do fluxo.

## Recalcular a partir dos insumos

No ambiente acima, execute `python reproduzir.py` para reconstruir a base a
partir dos insumos. Em seguida, `python conferir_artigo.py --recalculado`
confere os indicadores do artigo nas saídas geradas. A grade de 1.542.072
células pode exigir vários GB de memória. O fluxo gera 14 figuras
quantitativas em PNG, PDF e SVG. A apresentação gráfica pode variar em
relação às imagens do manuscrito.

| Produto | Saída |
|---|---|
| Tabelas compiladas | `outputs/base_compilada/` |
| Camadas, predições, GeoTIFFs e metadados | `study/independent_figures/derived/` e `study/independent_figures/dados_derivados/` |
| Figuras 1, 4 a 10 e S1 a S6 | `study/independent_figures/figuras/` |
| Ambiente e comparação numérica | `outputs/ambiente.json` e `outputs/comparacao_referencia.json` |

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

## Interpretação e termos de uso

O escore mede favorabilidade relativa. O índice de suporte combina a
distribuição dos controles com as variâncias preditivas dos GPRs.
O recorte é operacional e abrange 245 dos 246 poços. Os caminhos e as fontes
de Dijkstra representam hipóteses do modelo. A imputação usa nove intervalos
medidos em quatro poços. Registros de uma mesma planilha ou de planilhas
diferentes podem representar amostras repetidas.

## Princípios FAIR

| Princípio | Aplicação ao conjunto de dados |
|---|---|
| Encontráveis | O catálogo DCAT, em português e inglês, registra o título, a autoria, as palavras-chave, a cobertura espacial e a relação com o artigo. O `CITATION.cff` reúne os metadados de citação. |
| Acessíveis | Enquanto o repositório estiver privado, o acesso por HTTPS exige uma conta autorizada. O depósito da versão citável deve explicitar como acessar cada arquivo e manter os metadados disponíveis quando houver restrições aos dados. |
| Interoperáveis | CSVW descreve os campos e relacionamentos dos CSVs. As camadas são disponibilizadas em GeoTIFF com EPSG:31984 e o recorte em GeoJSON com longitude e latitude. |
| Reutilizáveis | O dicionário registra fontes, unidades, transformações e condições de reúso. Os manifestos e o fluxo de reprodução permitem conferir a versão dos insumos e reconstruir os resultados. |

A cada versão, atualize o catálogo e o esquema junto dos dados. A suíte de
testes confere se os metadados acompanham os arquivos, campos e chaves.

Antes do depósito, confirme a licença dos dados derivados e os termos de
redistribuição dos insumos. Cite o DOI da versão depositada e registre-o
nos metadados de citação e no catálogo após sua emissão. O depósito em
um repositório com preservação dos metadados, como o Zenodo, permite manter
essa referência estável.
[Princípios FAIR](https://www.gofair.foundation/fair-principles)
· [DOI no Zenodo](https://help.zenodo.org/docs/deposit/describe-records/reserve-doi/)

## Citação

Os nomes e o título do artigo constam em [`CITATION.cff`](CITATION.cff).
Na referência do conjunto de dados, use o DOI da versão depositada junto
à referência do artigo. Antes do depósito, uma referência provisória pode
usar o URL de uma revisão Git acessível aos leitores.
