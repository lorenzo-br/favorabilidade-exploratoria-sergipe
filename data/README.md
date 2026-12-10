# Dicionário de dados

Os CSVs de [`base_compilada/`](base_compilada/) usam UTF-8, vírgula como
separador e ponto decimal. Campos vazios representam valores ausentes.
Os indicadores booleanos usam `True` e `False`. Identificadores de poços e
nomes de classes, formações e planilhas são campos de texto. Contagens,
índices de grade, `fold` e `Target` são inteiros.
As coordenadas analíticas projetadas em metros usam SIRGAS 2000 / UTM zona 24S
(EPSG:31984).
O [manifesto](base_compilada/manifesto_base.json) registra a quantidade de
linhas e o SHA-256 de cada tabela compilada.

## Poços e avaliação espacial

Cada tabela desta seção tem uma linha por `well_id`. Use essa coluna para
cruzar predições, atributos e contribuições com o cadastro de poços
classificados. Quando presentes, `x_utm` e `y_utm` são as coordenadas leste e
norte em metros, e `Target` é a classe observada do poço.

- [`pocos_classificados.csv`](base_compilada/pocos_classificados.csv) contém o
  cadastro de modelagem. Em `population`, `discoveries` é a classe positiva
  (`Target=1`) e `barren_dry` indica poço seco sem indícios (`Target=0`).
- [`predicoes_oof.csv`](base_compilada/predicoes_oof.csv) contém as predições
  de teste. `fold` é o grupo espacial (0 a 4), calculado por
  `(floor(x_utm/15000) + floor(y_utm/15000)) % 5`.
  `escore_oof_experimento_independente` é o escore do modelo treinado nos
  outros quatro grupos.
- [`atributos_do_classificador.csv`](base_compilada/atributos_do_classificador.csv)
  contém as entradas do ajuste final. `Charge_Access` é o índice relativo de
  acessibilidade da carga e `Fault_Density` é o índice relativo de densidade de
  falhas. `Dist_Fault`, `Isopach` e `Basement_Depth` indicam, em metros, distância
  às falhas, espessura sedimentar e profundidade do embasamento.
- [`contribuicoes_shapley.csv`](base_compilada/contribuicoes_shapley.csv) usa os
  mesmos cinco nomes de atributos para as contribuições assinadas ao escore.
  `base_value` é o escore esperado na distribuição de referência. A soma de
  `base_value` e das contribuições dá `prediction`, o escore do classificador
  ajustado à base completa naquele poço.

## Geoquímica e espessuras

`Poco` (ou `poco` na validação da espessura) identifica o poço nas tabelas
geoquímicas. Para cruzar com `well_id`, use a função
[`normalize_well_name`](../study/drive_src/stage1_charge.py), que padroniza
maiúsculas e remove pontuação e zeros à esquerda nos trechos numéricos.
A cobertura geoquímica inclui poços além da amostra de classificação.

Nas tabelas de intervalos, `Topo` e `Base` são profundidades em metros, `X`
e `Y` são leste e norte em metros e `Source_Unit` é a formação atribuída.

- [`intervalos_geoquimicos.csv`](base_compilada/intervalos_geoquimicos.csv)
  tem uma linha por registro de planilha. `S1` mede hidrocarbonetos livres e
  `S2` mede o potencial de geração, ambos em mg de hidrocarbonetos por g de
  rocha. `Tmax` é a temperatura do pico de `S2` em °C e `Ro` é a reflectância
  da vitrinita em %. `src_name` identifica a planilha, com `bloco` para
  `bloco_map_v3.xlsx`. Os valores de `Source_Unit` são Coqueiro Seco, Muribeca
  e Outras. `Topo`, `Base`, `S1`, `S2`, `Tmax` e `Ro` podem estar vazios.
- [`intervalos_medidos_treino.csv`](base_compilada/intervalos_medidos_treino.csv)
  reúne nove intervalos de quatro poços. A combinação de `Poco`, `Topo`, `Base`
  e `Source_Unit` identifica cada intervalo. `espessura_medida` é a espessura
  do intervalo em metros.
- [`validacao_espessura_por_poco.csv`](base_compilada/validacao_espessura_por_poco.csv)
  tem uma linha por intervalo testado. `poco` identifica o poço, `topo_m`
  indica a profundidade do topo e `formacao` registra a formação.
  `observado_m` é a espessura medida e `estimado_rf_m` é a espessura predita
  com exclusão do poço. `constante_10m_m` e `mediana_treino_m` registram as
  referências de comparação da Figura S5. Profundidades e espessuras estão
  em metros.

Em `intervalos_geoquimicos.csv`, `base_missing_raw` indica que a base estava
ausente na fonte, `base_imputada_rf` indica que ela foi estimada pelo regressor
e `base_zero_substituida` identifica os casos em que a base original coincidia
com o topo. Para obter os 2.411 registros imputados do artigo, conte
`base_imputada_rf=True` apenas em Coqueiro Seco e Muribeca. As linhas de
`Outras` documentam a base anterior ao filtro por formação.

## Auditoria de coordenadas

Em [`auditoria_de_coordenadas.csv`](base_compilada/auditoria_de_coordenadas.csv),
`Norm_Poco` é a chave única do poço na auditoria e `Poco` é o identificador usado
nas tabelas geoquímicas. `key` é o identificador normalizado no cadastro,
usado para encontrar `well_id`. Os campos do cadastro podem ficar vazios quando
o cruzamento não encontra um poço correspondente.

| Campo | Significado |
|---|---|
| `X`, `Y` | Coordenadas de origem em metros, preservadas para comparação. |
| `LATITUDE`, `LONGITUDE` | Coordenadas de origem em graus decimais. |
| `x_geografico`, `y_geografico` | Coordenadas leste e norte obtidas pela reprojeção de `LONGITUDE` e `LATITUDE` para EPSG:31984. |
| `x_utm`, `y_utm` | Coordenadas leste e norte do cadastro em metros. |
| `dif_xy_geografico_m` | Distância em metros entre `X`, `Y` e a posição reprojetada. |
| `dif_anp_geografico_m` | Distância em metros entre a posição do cadastro e a reprojetada. |
| `excluido_geoq_inconsistencia` | Indica exclusão da geoquímica e das referências estratigráficas por divergência superior a 1 km em relação ao cadastro. |

## Controles geoquímicos e fontes de Dijkstra

[`controles_coqueiro_seco.csv`](base_compilada/controles_coqueiro_seco.csv) e
[`controles_muribeca.csv`](base_compilada/controles_muribeca.csv) têm uma linha
por `Poco` em cada formação. `X` e `Y` são leste e norte em metros.
`SPI_total` soma `(S1 + S2) × ρ × espessura / 1000` por poço. `Q_exp` é o
`Q_proxy` do artigo, que substitui `S2` por `S2 × TR` nessa soma. O código usa
densidade `ρ = 2,45` e calcula a razão de transformação `TR` por intervalo.

Os arquivos `fold_<n>_coqueiro_controles.csv` e
`fold_<n>_muribeca_controles.csv`, com `<n>` de 0 a 4, têm os mesmos campos.
Cada par contém os controles recalculados com os dados de treino da rodada
em que o grupo `<n>` foi reservado para teste.

Em [`fontes_dijkstra.csv`](base_compilada/fontes_dijkstra.csv), o par `linha`,
`coluna` identifica cada célula-fonte. Os dois índices começam em zero no canto
noroeste. `linha` cresce para o sul e `coluna` cresce para o leste.
`x_utm_m` e `y_utm_m` são as coordenadas do centro da célula em metros.
`distancia_controle_mais_proximo_km` é a distância desse centro ao controle
geoquímico mais próximo em quilômetros.

## Camadas

Os [GeoTIFFs de referência](../reference/) têm 1.407 linhas, 1.096 colunas e
células de 250 m × 250 m em EPSG:31984. O canto superior esquerdo da grade está
em 672.500 m leste e 9.031.250 m norte. Os GeoTIFFs de referência contêm a grade
completa. Execute `python study/independent_figures/gerar_rasters_recortados.py --referencia`
para exportar os mapas com `-9999` em células cujo centro está fora do domínio.
O recorte inclui 371.206 células, que
somam 23.200,375 km². [`recorte_utilizado.geojson`](../reference/recorte_utilizado.geojson)
contém a geometria de apresentação em longitude/latitude (WGS 84).
[`quadrantes_grade_independente.csv`](../reference/quadrantes_grade_independente.csv)
usa `categoria` para identificar cada combinação de escore e suporte altos
ou baixos (cortes em 0,25 e 0,35, respectivamente). `celulas` é a contagem de
centros de célula na categoria e `percentual` é sua proporção em relação ao
total do recorte, em %.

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
| `study/drive_src/bloco_map_v3.xlsx` | Amostras, coordenadas e limites estratigráficos na aba `Planilha2`. Os limites são reconstituídos por formação em cada conjunto de treino. |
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
