# Dados, estrutura e proveniência

O manifesto `manifesto_insumos.json` identifica as cópias congeladas com
seus tamanhos e hashes SHA-256. A origem histórica e, quando disponível, os
hashes anteriores estão em `study/drive_src/input_manifest.json` e
`reference/manifesto_completo_pacote_origem.txt`. O último é o manifesto do
pacote original completo; **alguns produtos desse pacote não foram copiados
para este repositório**, portanto ele não deve ser usado como verificação
direta desta árvore.

| Entrada | Local | Papel |
|---|---|---|
| Cadastro ANP de poços | `study/independent_figures/raw/wells.csv` | Curadoria e verificação da seleção de poços |
| Tabela histórica com poços e atributos | `study/independent_figures/raw/fault_well_metrics.csv` | Entradas exatas de posição/classe e comparação auxiliar do embasamento |
| Quatro planilhas GQ1 | `study/drive_src/GQ_I.xlsx` a `GQ_IV.xlsx` | Análises Rock-Eval |
| Planilha de controle | `study/drive_src/bloco_map_v3.xlsx` | Coordenadas, amostras e referências estratigráficas |
| Tabelas de formação | `study/drive_src/Fm_Coqueiro.xls`, `Fm_Muribeca.xls` | Leitura na auditoria original; referências efetivas do experimento são construídas a partir da planilha de controle |
| Polígonos de falhas | `study/independent_figures/raw/falha_embasamento2.*` | Distância às falhas, densidade e condutância relativa |
| Grade AIG do embasamento | `study/independent_figures/raw/emba_sismic/` | Interpolação independente do embasamento |
| Isópaca em tempo | `study/independent_figures/raw/HSEAL_ISOPACA.txt` | Isópaca convertida por velocidade constante |
| Recorte operacional | `study/boundary/mascara_area.*` | Máscara para apresentação cartográfica |
| Rasters/métricas históricas | `study/verify_oct27/new/` | Referência auxiliar da grade, de rótulos históricos, de comparação e da infraestrutura de figuras; não são o novo modelo |

Os limites do recorte não foram identificados como limite oficial da bacia.
O recorte é aplicado para visualização e aos rasters finais; as interpolações
e os caminhos são calculados na grade retangular.

## Base compilada

`data/base_compilada/` é o retrato congelado que acompanha o repositório.
`outputs/base_compilada/` é a reprodução produzida localmente por
`python compilar_base.py` depois das etapas completas. O manifesto dessa
pasta registra o tamanho, hash e número de linhas de cada CSV.

- `pocos_classificados.csv`: `well_id`, coordenadas `x_utm`, `y_utm`
  em metros, `Target` (1 = descoberta; 0 = seco sem indícios) e
  `population`. A base histórica é conferida separadamente a partir do
  cadastro completo.
- `intervalos_geoquimicos.csv`: uma linha por registro geoquímico, com
  poço, topo e base da amostra, coordenadas projetadas, S1, S2, Tmax, Ro,
  fonte, unidade atribuída e indicadores da base ausente/estimada. Topo e
  base são profundidades em metros; S1 e S2 são mg HC/g e Tmax é °C. Ro é
  reflectância em porcentagem quando disponível. `Source_Unit=Outras`
  identifica registros que não integraram os indicadores das duas formações.
- `intervalos_medidos_treino.csv`: nove intervalos observados utilizados no
  ajuste completo do regressor de espessura. São de quatro poços.
- `validacao_espessura_por_poco.csv`: valores medidos e predições no teste
  isolado de exclusão por poço; a seleção estratigráfica desse teste foi
  realizada antes da divisão e não valida a atribuição de um poço novo.
- `sensibilidade_qproxy_10m.csv`: Q-proxy por poço e formação com a
  imputação por RF e com a referência de 10 m, mantendo as coordenadas e
  regras de maturidade do mesmo cenário.
- `controles_*.csv`: indicadores integrados por poço para cada formação.
  Os dez arquivos `fold_*` guardam os controles de cada treinamento
  espacial; poços de teste e seus blocos são excluídos na montagem.
- `predicoes_oof.csv`: identificação, coordenadas, classe, grupo espacial e
  escore gerado quando o poço estava fora do ajuste do classificador.
- `atributos_do_classificador.csv` e `contribuicoes_shapley.csv`:
  atributos e explicações calculados no ajuste completo, não predições OOF.
- `fontes_dijkstra.csv`: células-fonte selecionadas e distância ao controle
  geoquímico mais próximo. São fontes matemáticas, não cozinhas comprovadas.
- `auditoria_de_coordenadas.csv`: comparação entre coordenadas de fontes;
  os registros de dois identificadores com discrepâncias são excluídos dos
  controles geoquímicos e referências, mas mantidos na classificação.

As 9.101 linhas da tabela geoquímica incluem registros `Outras` e possíveis
repetições entre fontes. Das 2.442 linhas atribuídas a Coqueiro Seco e
Muribeca, 2.411 tiveram espessura imputada; essas contagens são de linhas,
não de amostras independentes. A identificação de duplicatas necessita dos
identificadores e protocolos originais.

As planilhas originais, arquivos derivados e camadas do projeto podem ter
termos de uso diferentes. A autorização para compartilhamento público e as
licenças dos dados e códigos devem ser verificadas pelos titulares.
