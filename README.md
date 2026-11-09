# Favorabilidade exploratória na Bacia de Sergipe

Código e dados para reproduzir o estudo [Um Arcabouço Computacional em Dois
Estágios para Mapeamento de Favorabilidade Exploratória com Dados Públicos
Geoquímicos e Geofísicos: Aplicação na Bacia de Sergipe](https://docs.google.com/document/d/1qm6jm8MaA75rMDPVSypS7P4Tj359lPxhiBCj-FUu2ik/edit).
O fluxo integra dados geoquímicos, estruturais e geofísicos; estima a
espessura dos intervalos amostrados por Random Forest, interpola indicadores
por processos gaussianos, calcula acessibilidade por Dijkstra e ajusta um
classificador Random Forest. A avaliação usa cinco grupos de blocos espaciais.

## Conteúdo

| Caminho | Conteúdo |
|---|---|
| `reproduzir.py` | Executa o processamento, as figuras e as verificações. |
| `requirements.txt` | Versões das dependências Python. |
| `study/` | Código do estudo, dados de entrada e camadas de referência históricas necessárias ao fluxo. |
| `data/base_compilada/` | Tabelas de dados e resultados congelados, com manifesto e contagens. |
| `reference/` | Predições, mapas, metadados e figuras de referência para comparação. |
| `manifesto_insumos.json` | Tamanhos e hashes SHA-256 dos insumos e referências utilizados na verificação. |
| `tests/` | Testes de regras geoquímicas, distâncias no grafo e seleção de fontes. |

Os nomes das figuras em `reference/figuras_do_manuscrito/` seguem a
numeração da versão em que foram geradas e não coincidem integralmente com a
numeração do artigo final.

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

No PowerShell, crie o ambiente com `py -3.12 -m venv .venv` e execute os
mesmos comandos usando `.\.venv\Scripts\python.exe` no lugar de `python`.
O processamento usa uma grade de 1.542.072 células e pode exigir vários GB
de memória. Uma nova execução sobrescreve os produtos gerados em `outputs/`
e nas pastas `derived/`, `dados_derivados/` e `figuras/` de
`study/independent_figures/`.

O executador verifica os insumos, reconstrói as camadas e validações, gera
figuras e tabelas e compara os produtos com `reference/`. A compilação fica em
`outputs/base_compilada/`; as figuras revisadas ficam em
`outputs/figuras_revisadas/`. Para gerar somente estas últimas a partir de
resultados existentes ou congelados, use `python gerar_figuras_revisadas.py`.

O alvo é o cenário independente documentado no artigo, não uma reprodução
exata da pilha geoespacial original baseada em GDAL. Em uma execução anterior
com as versões fixadas no Windows, a comparação final não passou: ROC-AUC e
precisão média foram 0,60337 e 0,26807, respectivamente, contra 0,60256 e
0,27771 na referência. A causa da diferença entre ambientes ainda não foi
estabelecida; o verificador mantém as tolerâncias originais.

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
e o [ANP Terrestre/REATE](https://reate.cprm.gov.br/anp/TERRESTRE). A
disponibilidade pública de uma fonte não determina, por si só, a licença
de redistribuição de todos os arquivos derivados e planilhas aqui reunidos.

## Citação

O artigo está disponível no link acima, sujeito às permissões do documento.
Os dados bibliográficos de publicação e um identificador persistente desta
versão do repositório ainda não estão definidos.
