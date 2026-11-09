# Favorabilidade exploratória na Bacia de Sergipe

Material computacional associado ao artigo [Um Arcabouço Computacional em Dois
Estágios para Mapeamento de Favorabilidade Exploratória com Dados Públicos
Geoquímicos e Geofísicos: Aplicação na Bacia de Sergipe](https://docs.google.com/document/d/1qm6jm8MaA75rMDPVSypS7P4Tj359lPxhiBCj-FUu2ik/edit).
Lorenzo Leopoldino Ansolin, Kenny Douglas Grtezak e Rodrigo Ivan Goytia Mejia.

O fluxo integra dados geoquímicos, estruturais e geofísicos; estima a
espessura dos intervalos amostrados por Random Forest, interpola indicadores
por processos gaussianos, calcula acessibilidade por Dijkstra e ajusta um
classificador Random Forest. A avaliação usa cinco grupos de blocos espaciais.

## Conteúdo

| Caminho | Conteúdo |
|---|---|
| [`reproduzir.py`](reproduzir.py) | Executa o processamento, as figuras e as verificações. |
| [`requirements.txt`](requirements.txt) | Versões das dependências Python. |
| [`study/`](study/) | Código do estudo, dados de entrada e camadas de referência históricas necessárias ao fluxo. |
| [`data/base_compilada/`](data/base_compilada/) | Tabelas de dados e resultados congelados, com manifesto e contagens. |
| [`reference/`](reference/) | Predições, mapas, metadados e figuras de referência para comparação. |
| [`manifesto_insumos.json`](manifesto_insumos.json) | Tamanhos e hashes SHA-256 dos insumos e referências utilizados na verificação. |
| [`tests/`](tests/) | Testes de regras geoquímicas, distâncias no grafo e seleção de fontes. |

Em `data/base_compilada/`, `pocos_classificados.csv` contém a população de
poços; `intervalos_geoquimicos.csv`, os registros e indicadores de
imputação; `predicoes_oof.csv`, os escores fora do treinamento; e
`atributos_do_classificador.csv` e `contribuicoes_shapley.csv`, os atributos
e explicações do modelo ajustado à base completa. Topo e base são profundidades
em metros; as coordenadas estão em SIRGAS 2000 / UTM 24S. O manifesto da pasta
lista os arquivos, suas contagens e seus hashes. As planilhas originais estão
em `study/drive_src/`, e os dados espaciais em
`study/independent_figures/raw/` e `study/boundary/`.

## Instalação e reprodução

Clone o repositório e entre na pasta:

```bash
git clone https://github.com/lorenzo-br/favorabilidade-exploratoria-sergipe.git
cd favorabilidade-exploratoria-sergipe
```

Use Python 3.12 e crie um ambiente virtual. Em Linux ou macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verificar_reproducao.py
python auditar_base.py
python -m unittest discover -s tests -v
python reproduzir.py
```

No Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verificar_reproducao.py
.\.venv\Scripts\python.exe auditar_base.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe reproduzir.py
```

O processamento usa uma grade de 1.542.072 células e pode exigir vários GB
de memória. Uma nova execução sobrescreve os produtos gerados em `outputs/`
e nas pastas `derived/`, `dados_derivados/` e `figuras/` de
`study/independent_figures/`.

O executador verifica os insumos, reconstrói as camadas e validações, gera
figuras e tabelas e compara os produtos com `reference/`.

| Produto gerado | Local |
|---|---|
| Tabelas compiladas e manifesto | `outputs/base_compilada/` |
| Mapas GeoTIFF, predições e metadados | `study/independent_figures/dados_derivados/` |
| Figuras em PNG, PDF e SVG | `study/independent_figures/figuras/` |
| Figuras 9 e 10 revisadas | `outputs/figuras_revisadas/` |
| Ambiente da execução | `outputs/ambiente.json` |
| Comparação numérica, gravada após aprovação | `outputs/comparacao_referencia.json` |

Para gerar somente as figuras revisadas a partir de resultados existentes ou
congelados, use `python gerar_figuras_revisadas.py`. O executador completo só
chega a essa etapa se a comparação numérica anterior passar.

O alvo é o cenário independente documentado no artigo, não uma reprodução
exata da pilha geoespacial original baseada em GDAL. Em uma execução anterior
com as versões fixadas no Windows, a comparação final não passou: ROC-AUC e
precisão média foram 0,60337 e 0,26807, respectivamente, contra 0,60256 e
0,27771 na referência. A causa da diferença entre ambientes ainda não foi
estabelecida; o verificador mantém as tolerâncias originais.

## Figuras do artigo

Os arquivos de referência conservam a numeração original. A tabela relaciona
os assuntos das figuras do artigo aos arquivos disponíveis; a identidade
visual com as imagens incorporadas ao artigo não foi verificada.

| Figura no artigo | Assunto | Referência disponível |
|---|---|---|
| 1 | Poços e falhas | [Poços e domínio](reference/figuras_do_manuscrito/fig01_pocos_e_dominio.png) |
| 2 | Fluxo de processamento | [Fluxo](reference/figuras_do_manuscrito/fig02_fluxo_pipeline_independente.png) |
| 3 | Estimativa de espessura | [Avaliação do regressor](reference/figuras_do_manuscrito/figS5_validacao_espessura_rf.png), material relacionado; correspondência a confirmar |
| 4 | Custos relativos e acumulados | [Dijkstra](reference/figuras_do_manuscrito/fig03_custos_dijkstra_reproducao.png) |
| 5 | Acessibilidade e fontes | [Acessibilidade](reference/figuras_do_manuscrito/fig04_acessibilidade_e_fontes_reproducao.png) |
| 6 | Densidade e pesos | [Densidade dos poços](reference/figuras_do_manuscrito/fig05_densidade_e_pesos.png) |
| 7 | Blocos espaciais | [Blocos e grupos](reference/figuras_do_manuscrito/fig06_blocos_e_folds_reconstruidos.png) |
| 8 | ROC e precisão–revocação | [Curvas de desempenho](reference/figuras_do_manuscrito/fig07_roc_precision_recall_independente.png) |
| 9 | Contribuições dos atributos | [Shapley](reference/figuras_do_manuscrito/fig09_shapley_independente.png); apresentação revisada gerada em `outputs/figuras_revisadas/` |
| 10 | Favorabilidade e suporte | [Mapas de referência](reference/figuras_do_manuscrito/fig10_escore_e_suporte_independentes.png); apresentações revisadas geradas em `outputs/figuras_revisadas/` |

## Interpretação dos resultados

A amostra contém 246 poços, dos quais 39 descobertas e 207 secos sem
indícios. Foram atribuídos 2.442 registros geoquímicos às duas formações;
2.411 tiveram a base estimada. O regressor de espessura foi ajustado com
nove intervalos de quatro poços. Registros de planilhas podem incluir
repetições e não devem ser tratados automaticamente como amostras independentes.

Os escores são medidas relativas de favorabilidade, não probabilidades
calibradas de descoberta. A validação espacial não usa faixa de exclusão
entre blocos. O recorte cartográfico é operacional e não foi confirmado como
limite oficial da bacia; 245 dos 246 poços estão dentro dele. As fontes e os
caminhos calculados por Dijkstra representam hipóteses do modelo, não rotas
de migração comprovadas. A reprodução do cenário não valida, por si só, as
hipóteses geológicas ou a acurácia da imputação.

As fontes informadas no artigo incluem o [Acervo de Dados da ANP](https://www.gov.br/anp/pt-br/assuntos/exploracao-e-producao-de-oleo-e-gas/dados-tecnicos/acervo-de-dados)
e o [ANP Terrestre/REATE](https://reate.cprm.gov.br/anp/TERRESTRE).

## Termos de uso

O código e a documentação de autoria dos responsáveis pelo projeto são
disponibilizados sob a [licença MIT](LICENSE). Essa licença não se aplica aos
dados, planilhas, mapas, figuras e demais materiais de terceiros, que mantêm
os termos de suas fontes. A disponibilidade pública desses materiais não
estabelece, por si só, permissão de redistribuição.

## Citação

Os metadados de citação estão em [`CITATION.cff`](CITATION.cff). A versão
`v0.1.1` identifica este conjunto de código e dados; ela não certifica a
reprodução numérica descrita acima. Os dados de publicação do artigo e um DOI
para o repositório ainda não estão definidos.
