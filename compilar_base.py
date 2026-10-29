"""Consolida tabelas geradas em uma pasta independente e rastreável."""
from __future__ import annotations
import hashlib
import json
import shutil
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
FIG=ROOT/'study'/'independent_figures'
DATA=FIG/'dados_derivados'
DER=FIG/'derived'
OUT=ROOT/'outputs'/'base_compilada'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    wells=pd.read_csv(FIG/'raw'/'fault_well_metrics.csv')
    wells=wells[wells.population.isin(['barren_dry','discoveries'])].copy()
    wells=wells[['well_id','x_utm','y_utm','Target','population']].sort_values('well_id')
    if len(wells)!=246 or wells.Target.sum()!=39:raise ValueError('População inconsistente')
    wells.to_csv(OUT/'pocos_classificados.csv',index=False)
    tables={
        'intervalos_geoquimicos.csv':DATA/'intervalos_apos_imputacao_rf.csv',
        'intervalos_medidos_treino.csv':DATA/'intervalos_medidos_treino_rf.csv',
        'validacao_espessura_por_poco.csv':DATA/'espessura_oof_por_poco.csv',
        'sensibilidade_qproxy_10m.csv':DATA/'qexp_rf_e_10m_coordenadas_corrigidas.csv',
        'auditoria_de_coordenadas.csv':DATA/'auditoria_coordenadas_geoquimica.csv',
        'predicoes_oof.csv':DATA/'predicoes_oof_experimento.csv',
        'atributos_do_classificador.csv':DATA/'atributos_pocos_modelo_independente.csv',
        'contribuicoes_shapley.csv':DATA/'shapley_pocos_modelo_independente.csv',
        'fontes_dijkstra.csv':DATA/'fontes_dijkstra_reproducao.csv',
        'controles_coqueiro_seco.csv':DER/'controles_coqueiro.csv',
        'controles_muribeca.csv':DER/'controles_muribeca.csv',
    }
    for fold in range(5):
        for form in ('coqueiro','muribeca'):
            name=f'fold_{fold}_{form}_controles.csv'
            tables[name]=DER/name
    for name,source in tables.items():
        if not source.is_file():raise FileNotFoundError(source)
        shutil.copy2(source,OUT/name)
    intervals=pd.read_csv(OUT/'intervalos_geoquimicos.csv')
    if len(intervals)!=9101 or int(intervals.base_imputada_rf.sum())<2411:
        raise ValueError('A tabela de intervalos diverge da referência')
    info={'observacoes':[
        'Amostras com Source_Unit=Outras permanecem na tabela, mas não compõem o indicador das duas formações.',
        'base_imputada_rf=True pode incluir registros não elegíveis à integração; 2411 é a contagem entre as duas formações.',
        'X e Y são coordenadas projetadas do cenário independente em SIRGAS 2000 / UTM 24S, em metros.',
        'Base e Topo representam intervalos amostrados em metros; uma base estimada é topo mais espessura prevista.',
        'As linhas de diferentes planilhas foram preservadas; coincidências são candidatas a duplicidade, não duplicatas comprovadas.',
        'Valores em tabelas históricas e premissas de origem e uso devem ser verificados antes de distribuição pública.'
    ],'arquivos':[]}
    for path in sorted(OUT.glob('*.csv')):
        data=path.read_bytes()
        info['arquivos'].append({'arquivo':path.name,'bytes':len(data),
           'sha256':hashlib.sha256(data).hexdigest(),
           'linhas':int(len(pd.read_csv(path)))})
    (OUT/'manifesto_base.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'arquivos_csv':len(info['arquivos']),'pocos_classificados':len(wells),
                      'intervalos_geoquimicos':len(intervals),'pasta':str(OUT)},ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
