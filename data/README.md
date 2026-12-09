# Dicionário de dados

Os CSVs de [`base_compilada/`](base_compilada/) usam UTF-8, vírgula como
separador e ponto decimal. Campos vazios representam valores ausentes.
As coordenadas analíticas projetadas em metros usam SIRGAS 2000 / UTM zona 24S
(EPSG:31984). Os campos originais `X` e `Y` da auditoria preservam as
coordenadas de origem, inclusive quando divergem da reprojeção.
O [manifesto](base_compilada/manifesto_base.json) registra a quantidade de
linhas e o hash de cada tabela.
O [esquema CSVW](base_compilada/csvw-metadata.json) registra nomes exatos,
tipos, nulos, unidades e chaves para leitura automatizada.

## Poços e avaliação espacial

| Arquivo | Campos e interpretação |
|---|---|
| `pocos_classificados.csv` | Uma linha por `well_id`. `x_utm` e `y_utm` são leste e norte. `Target=1` indica descoberta (`discoveries`) e `Target=0` indica seco sem indícios (`barren_dry`). |
| `predicoes_oof.csv` | Uma predição de teste por `well_id`. `fold` é o grupo de teste (0 a 4), dado por `(floor(x_utm/15000) + floor(y_utm/15000)) % 5`. `escore_oof_experimento_independente` é o escore do modelo treinado nos outros quatro grupos. |
| `atributos_do_classificador.csv` | Entradas do ajuste final, uma linha por `well_id`. `Charge_Access` e `Fault_Density` são índices relativos. `Dist_Fault`, `Isopach` e `Basement_Depth` representam distância às falhas, espessura sedimentar e profundidade do embasamento em metros. |
| `contribuicoes_shapley.csv` | Uma linha por `well_id`, com contribuições assinadas nas colunas dos cinco atributos. `base_value` é o escore esperado na distribuição de referência. Sua soma com as contribuições resulta em `prediction`, o escore do classificador ajustado à base completa naquele poço. |

## Geoquímica e espessuras

`Poco` (ou `poco` na validação da espessura) identifica o poço nas tabelas
geoquímicas. Para cruzar com `well_id`, use a função
[`normalize_well_name`](../study/drive_src/stage1_charge.py), que padroniza
maiúsculas e remove pontuação e zeros à esquerda nos trechos numéricos.
A cobertura geoquímica inclui poços
além da amostra de classificação.

| Arquivo | Campos e interpretação |
|---|---|
| `intervalos_geoquimicos.csv` | Uma linha por registro de planilha, com `Topo` e `Base` em metros e coordenadas `X`, `Y`. `S1` e `S2` estão em mg HC/g de rocha, `Tmax` em °C e `Ro` em %. `src_name` identifica a planilha, com `bloco` para `bloco_map_v3.xlsx`. `Source_Unit` indica Coqueiro Seco, Muribeca ou Outras. |
| `intervalos_medidos_treino.csv` | Nove intervalos de quatro poços, com profundidades, formação, coordenadas e `espessura_medida` em metros. |
| `validacao_espessura_por_poco.csv` | Uma linha por intervalo medido, com `topo_m` e `observado_m`, a predição `estimado_rf_m` com exclusão do poço e duas referências de comparação da Figura S5, `constante_10m_m` e `mediana_treino_m`. |
| `auditoria_de_coordenadas.csv` | Coordenadas originais `X` e `Y`, coordenadas geográficas `LATITUDE` e `LONGITUDE` em graus decimais, sua reprojeção `x_geografico` e `y_geografico` e coordenadas do cadastro `x_utm`, `y_utm`. Os campos `dif_*` medem diferenças em metros. `excluido_geoq_inconsistencia` registra a exclusão da geoquímica e das referências estratigráficas. |
| `controles_coqueiro_seco.csv`, `controles_muribeca.csv` | Um valor agregado por poço e formação. `SPI_total` soma `(S1 + S2) × ρ × espessura / 1000`. `Q_exp` é o `Q_proxy` do artigo, que substitui `S2` por `S2 × TR` nessa soma. O código usa densidade `ρ = 2,45` e calcula a razão de transformação `TR` por intervalo. |
| `fold_<n>_<formação>_controles.csv` | Mesmos campos dos controles, recalculados para cada grupo de treino. |
| `fontes_dijkstra.csv` | Índices de grade `linha` e `coluna` iniciados em zero no canto noroeste, coordenadas do centro da célula e distância em km ao controle geoquímico mais próximo. |

Na tabela de intervalos, `base_missing_raw` indica base ausente na fonte,
`base_imputada_rf` identifica a substituição pelo regressor e
`base_zero_substituida` indica tratamento do intervalo com base igual ao
topo. Para obter os 2.411 registros imputados do artigo, conte
`base_imputada_rf=True` apenas em Coqueiro Seco e Muribeca. As linhas de
`Outras` documentam a base geoquímica anterior ao filtro por formação.

## Camadas

Os [GeoTIFFs de referência](../reference/) têm 1.407 linhas, 1.096 colunas e
células de 250 m × 250 m em EPSG:31984. O canto superior esquerdo da grade está
em 672.500 m leste e 9.031.250 m norte. Nos GeoTIFFs recortados, `-9999` indica
células cujo centro está fora do domínio. O recorte inclui 371.206 células, que
somam 23.200,375 km². [`recorte_utilizado.geojson`](../reference/recorte_utilizado.geojson)
contém a geometria de apresentação em longitude/latitude (WGS 84).
[`quadrantes_grade_independente.csv`](../reference/quadrantes_grade_independente.csv)
conta os centros de célula por faixa de escore (corte em 0,25) e suporte (corte
em 0,35).

## Origem dos insumos

O artigo atribui os insumos públicos ao Acervo de Dados Técnicos da ANP e
ao portal ANP Terrestre/REATE. O manifesto identifica a cópia usada pelo
fluxo. Os identificadores de catálogo, endereços individuais e datas de
extração dos arquivos não constam nas cópias locais.
[Acervo de dados da ANP](https://www.gov.br/anp/pt-br/assuntos/exploracao-e-producao-de-oleo-e-gas/dados-tecnicos/acervo-de-dados)
· [ANP Terrestre/REATE](https://reate.cprm.gov.br/anp/TERRESTRE)

Os nomes e hashes usados para identificar os arquivos renomeados abaixo
constam de `study/drive_src/input_manifest.json` na revisão `95ca177`.

| Insumo | Conteúdo usado |
|---|---|
| `study/drive_src/GQ_I.xlsx` a `GQ_IV.xlsx` | Intervalos e geoquímica na aba `Análise Geoquímica`. |
| `study/drive_src/bloco_map_v3.xlsx` | Amostras e dados de coordenadas na aba `Planilha2`. |
| `study/drive_src/Fm_Coqueiro.xls` e `Fm_Muribeca.xls` | Referências de profundidade para associar amostras às formações. |
| `study/independent_figures/raw/wells.csv` | Cópia de `Tabela_pocos_2025_Outubro_12.csv`, identificada pelo mesmo SHA-256 no manifesto da execução de origem. O cadastro da ANP é delimitado por ponto e vírgula e lido em Latin-1. |
| `study/independent_figures/raw/fault_well_metrics.csv` | Tabela intermediária do projeto, com classes e coordenadas usadas na execução do artigo. `auditar_base.py` reconstrói a seleção e confronta a tabela com o cadastro. |
| `study/independent_figures/raw/HSEAL_ISOPACA.txt` | Cópia de `HSEAL_ISOPACA_SEDIMENTOS_Time_GEOG.txt`, verificada pelo SHA-256 do manifesto de origem. Contém longitude, latitude e tempo duplo de trânsito em milissegundos. O fluxo aplica velocidade intervalar de 2.500 m/s. |
| `study/independent_figures/raw/emba_sismic/` | Grade do embasamento acústico em formato ArcInfo Binary Grid. |
| `study/independent_figures/raw/falha_embasamento2.*` | Polígonos da interpretação de falhas usados para a rasterização. |
| `study/boundary/mascara_area.*` | Máscara cartográfica do projeto, da qual se extrai o contorno operacional. |

O catálogo da ANP oferece acesso à versão corrente da Tabela de Poços. Para
recalcular o artigo, use a cópia identificada pelo SHA-256 no manifesto
deste projeto. Para outros insumos, os procedimentos de consulta e solicitação
constam na página de acesso aos dados técnicos da ANP.
[Tabela de Poços e seus metadados](https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/acervo-de-dados-tecnicos)
· [Acesso aos dados técnicos](https://www.gov.br/anp/pt-br/assuntos/exploracao-e-producao-de-oleo-e-gas/dados-tecnicos/acesso-aos-dados-tecnicos)

## Direitos de reúso

| Material | Termos |
|---|---|
| Código e documentação de autoria do projeto | [MIT](../LICENSE). |
| Adaptação da exponencial SVML | [Termos da SVML](../study/independent_figures/LICENSE-SVML.txt). |
| Cópias dos insumos externos | Os termos são os das respectivas fontes. A autorização de redistribuição das cópias precisa ser confirmada. |
| Dados derivados, mapas e figuras do estudo | Licença de dados a confirmar pelos titulares dos direitos, considerando os termos aplicáveis aos insumos. |
