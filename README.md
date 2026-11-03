# Reprodução do mapeamento de favorabilidade na Bacia de Sergipe

## Figuras revisadas

Após a reprodução, `outputs/figuras_revisadas/` contém a Figura 10 sem poços
para o texto principal, a versão com poços e legenda para o suplemento e a
Figura 9 com o rótulo “Espessura sedimentar estimada”. As figuras são salvas
em PNG (300 dpi), PDF e SVG. Os mapas e os valores não foram recalculados para
esta alteração de apresentação. Os círculos representam poços secos sem
indícios e os triângulos, descobertas; 245 dos 246 poços estão no recorte.
As figuras históricas permanecem em `reference/figuras_do_manuscrito/`.

Para gerar apenas as novas figuras sem reexecutar todo o pipeline:

```bash
python gerar_figuras_revisadas.py
```

Quando presentes, usam-se as saídas numéricas da reprodução em
`study/independent_figures/dados_derivados/`. Caso contrário, o comando usa
os rasters e as tabelas de referência incluídos no repositório. O contorno é
operacional, e sua identificação como limite oficial não foi confirmada.

Este repositório organiza os dados, o código e os resultados de referência
do **cenário independente com imputação de espessura por Random Forest**
utilizado no manuscrito. O fluxo calcula o indicador geoquímico, interpola
as formações por GPR, calcula acessibilidade por Dijkstra, ajusta o
classificador Random Forest e avalia suas predições em cinco grupos espaciais.

**Escopo da reprodução:** o alvo é o cenário experimental de 27/10/2026,
não a execução histórica original baseada na pilha geoespacial GDAL. O
repositório contém tanto dados de origem quanto tabelas e rasters
intermediários históricos congelados necessários à reprodução e à auditoria.
A seleção dos poços é reconstruída e confrontada com o cadastro, mas as
coordenadas e a tabela histórica de poços permanecem como entradas exatas do
experimento. Detalhes e limites estão em [docs/DADOS.md](docs/DADOS.md) e
[docs/METODO_E_LIMITACOES.md](docs/METODO_E_LIMITACOES.md).

## Resultado de referência

| Verificação | Valor do cenário |
|---|---:|
| Poços classificados | 246 (39 descobertas, 207 secos) |
| Registros atribuídos às duas formações | 2.442 |
| Registros atribuídos com base estimada | 2.411 |
| Treinamento do regressor de espessura | 9 intervalos em 4 poços |
| ROC-AUC das predições fora do treinamento | 0,6025641026 |
| Precisão média das predições fora do treinamento | 0,2777124975 |
| Figuras | 10 principais e 6 suplementares |

Os escores não foram calibrados como probabilidades de descoberta. A
acurácia da imputação de espessura não está estabelecida pelos nove
intervalos observados; o recorte cartográfico é operacional, com proveniência
geológica não confirmada.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `study/drive_src/` | Planilhas geoquímicas e estratigráficas e código de origem do experimento |
| `study/independent_figures/raw/` | Cadastro de poços, falhas, isópaca, embasamento e tabela histórica de poços |
| `study/boundary/` | Shapefile do recorte operacional aproximado |
| `study/verify_oct27/new/` | Rasters e métricas históricas usados como referência auxiliar; não são os resultados do cenário RF atual |
| `reference/` | Métricas, predições e mapas congelados para comparação |
| `reference/Artigo_Sergipe_Pipeline_RF_Revisado.docx` | Manuscrito usado como referência; sua diagramação não é regenerada pelo executador |
| `reference/figuras_do_manuscrito/` | As 16 figuras de referência em PNG, PDF e SVG |
| `data/base_compilada/` | Cópia de referência das tabelas consolidadas; geradas novamente por `compilar_base.py` |
| `reproduzir.py` | Execução ordenada do cenário |
| `auditar_base.py` | Verificação da seleção de poços contra o cadastro original |
| `verificar_reproducao.py` | Integridade por SHA-256 e comparação numérica com a referência |
| `tests/` | Testes das regras de maturidade, do grafo e das fontes |
| `docs/` | Dados, método, limites e instruções |

As saídas de uma nova execução ficam em `study/independent_figures/derived/`,
`study/independent_figures/dados_derivados/`,
`study/independent_figures/figuras/` e `outputs/`. Essas pastas são ignoradas
pelo Git para não substituir os dados de entrada ou a referência. A
reexecução **sobrescreve saídas geradas nessa cópia**; use outro clone se
quiser conservar uma execução anterior.

## Instalação

Use Python 3.12, em um ambiente virtual. As versões de pacotes utilizadas na
execução validada estão em `requirements.txt`. A instalação padrão usa a
internet para obter as dependências; as fontes e versões são fixadas, mas
o arquivo não é um lock de binários por plataforma.

Linux/macOS:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verificar_reproducao.py
python auditar_base.py
python -m unittest discover -s tests -v
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verificar_reproducao.py
.\.venv\Scripts\python.exe auditar_base.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

A instalação limpa a partir da internet e o fluxo CI precisam ser testados no
ambiente de destino; a validação local descrita em `docs/VALIDACAO.md` usa as
versões instaladas neste ambiente. A execução completa usa uma grade de
1.542.072 células, computa caminhos em cinco divisões e requer vários GB de
memória. O tempo varia conforme a máquina.

## Executar tudo

```bash
python reproduzir.py
```

O comando verifica os hashes, audita a seleção de poços, prepara os
intervalos, reconstrói as camadas, reajusta o GPR e a acessibilidade,
reexecuta a validação espacial, treina o modelo final, gera os mapas e as
16 figuras e compila as tabelas. Ao final, executa a comparação numérica e
salva `outputs/comparacao_referencia.json`.

A compilação fica em `outputs/base_compilada/`, com um manifesto de
SHA-256 e contagens. A lista de colunas está em `docs/DADOS.md`. Para
verificar novamente uma execução concluída:

```bash
REPRO_CHECK=full python verificar_reproducao.py
```

No PowerShell, use `$env:REPRO_CHECK = 'full'` antes do comando e
`Remove-Item Env:REPRO_CHECK` depois. As métricas e rasters são comparados
numericamente com tolerâncias documentadas; arquivos de figura podem mudar
em bytes devido a versões, fontes ou metadados. O executador registra versões
e plataforma em `outputs/ambiente.json`. As métricas OOF devem ser lidas com
precisão de ida e volta (`float_precision='round_trip'` no pandas): pequenas
diferenças de leitura de escores muito próximos podem alterar sua ordenação.

## Proveniência e compartilhamento

O manifesto `manifesto_insumos.json` registra tamanho e SHA-256 de cada
entrada congelada. O arquivo histórico `study/drive_src/input_manifest.json`
preserva caminhos de origem informados pelo projeto; esses caminhos não são
necessários para executar a cópia.

Os dados foram copiados do pacote de trabalho e incluem fontes atribuídas à
ANP e arquivos do projeto. A existência de dados públicos **não comprova,
por si só, autorização para redistribuir todas as planilhas e camadas**.
Verifique a titularidade, os termos de acesso e as licenças antes de tornar
o repositório público. Não foi atribuída uma licença aberta a arquivos cuja
titularidade não foi estabelecida.

Para publicar esta cópia no GitHub, crie um repositório vazio e privado,
substitua o endereço abaixo pelo endereço desse repositório e execute:

```bash
git remote add origin https://github.com/USUARIO/REPOSITORIO.git
git push -u origin reproducao-pipeline
```

Esta cópia usa a branch `reproducao-pipeline`. A URL de exemplo não é um
repositório real. A criação e o envio dependem da autenticação de quem possui
a conta ou organização de destino.
