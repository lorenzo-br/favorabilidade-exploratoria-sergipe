"""Gera figuras revisadas a partir dos resultados reproduzidos ou congelados."""
from pathlib import Path
import sys
import os
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'study' / 'independent_figures'
sys.path.insert(0, str(FIG))
import recorte

DER = FIG / 'dados_derivados'
REF = ROOT / 'reference'
OUT = ROOT / 'outputs' / 'figuras_revisadas'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.8,'axes.titlesize':11,
                     'axes.labelsize':9.5,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})

def input_path(current, reference):
    return current if current.exists() else reference

def save(fig, name):
    for ext in ('png','pdf','svg'):
        fd, temp = tempfile.mkstemp(prefix='.'+name+'_', suffix='.'+ext, dir=OUT)
        os.close(fd)
        try:
            fig.savefig(temp, format=ext, dpi=300, bbox_inches='tight', pad_inches=.12)
            os.replace(temp, OUT / (name + '.' + ext))
        finally:
            if os.path.exists(temp): os.unlink(temp)
    plt.close(fig)

score_path=input_path(DER/'favorabilidade_independente.tif',REF/'favorabilidade_independente.tif')
support_path=input_path(DER/'suporte_independente.tif',REF/'suporte_independente.tif')
def read_grid(path):
    with Image.open(path) as im:
        scale=im.tag_v2[33550]; tie=im.tag_v2[33922]
        assert tie[0:3] == (0.0,0.0,0.0) and scale[:2] == (250.0,250.0)
        x,y=tie[3:5]; arr=np.asarray(im).copy()
        return arr,(x,y-im.height*scale[1],x+im.width*scale[0],y)
score,bounds=read_grid(score_path); support,bounds2=read_grid(support_path)
assert score.shape == support.shape == (1407,1096) and bounds==bounds2
minx,miny,maxx,maxy=np.asarray(bounds)/1000; ext=(minx,maxx,miny,maxy)
w=pd.read_csv(FIG/'raw'/'fault_well_metrics.csv')
w=w[w.population.isin(['barren_dry','discoveries'])].copy()
assert len(w)==246 and int(w.Target.sum())==39
w=w.loc[recorte.contains(w.x_utm.to_numpy(),w.y_utm.to_numpy())]
assert len(w)==245
limits=(recorte.all_xy[:,0].min()/1000-4, recorte.all_xy[:,0].max()/1000+4,
        recorte.all_xy[:,1].min()/1000-4, recorte.all_xy[:,1].max()/1000+4)

def make_maps(with_wells):
    fig, axes=plt.subplots(1,2,figsize=(12.7,7.5),layout='constrained')
    for ax,arr,cmap,title,label in zip(axes,[score,support],['magma','viridis'],
        ['A  Favorabilidade exploratória','B  Suporte geoquímico'],
        ['Escore de favorabilidade','Índice de suporte geoquímico']):
        ax.set(xlim=limits[:2],ylim=limits[2:],xlabel='Coordenada leste UTM (km)',ylabel='Coordenada norte UTM (km)')
        ax.set_aspect('equal'); ax.grid(color='white',alpha=.3,lw=.5);recorte.decorate(ax)
        im=ax.imshow(arr,origin='upper',extent=ext,cmap=cmap,vmin=0,vmax=1,rasterized=True)
        ax.text(.015,.98,title,transform=ax.transAxes,va='top',fontweight='bold',fontsize=10,
                bbox={'facecolor':'white','alpha':.88,'edgecolor':'none','pad':2},zorder=20)
        fig.colorbar(im,ax=ax,shrink=.82,pad=.02,label=label)
        if with_wells:
            dry=w[w.Target==0]; disc=w[w.Target==1]
            ax.scatter(dry.x_utm/1000,dry.y_utm/1000,s=11,c='#8dc6f0',edgecolors='#15374d',linewidths=.35,zorder=6)
            ax.scatter(disc.x_utm/1000,disc.y_utm/1000,s=28,c='#ed5249',marker='^',edgecolors='white',linewidths=.5,zorder=7)
    fig.suptitle('Favorabilidade exploratória e suporte geoquímico',fontweight='bold',fontsize=13,color='#24364a')
    if with_wells:
        fig.legend(handles=[Line2D([],[],marker='o',ls='',markerfacecolor='#8dc6f0',markeredgecolor='#15374d',label='Seco sem indícios'),
                            Line2D([],[],marker='^',ls='',markerfacecolor='#ed5249',markeredgecolor='white',label='Descoberta')],
                   loc='lower center',ncol=2,frameon=True,fontsize=9)
    save(fig, 'fig10_com_pocos' if with_wells else 'fig10_sem_pocos')

make_maps(False); make_maps(True)

feature_path=input_path(DER/'atributos_pocos_modelo_independente.csv',ROOT/'data/base_compilada/atributos_do_classificador.csv')
shap_path=input_path(DER/'shapley_pocos_modelo_independente.csv',ROOT/'data/base_compilada/contribuicoes_shapley.csv')
f=pd.read_csv(feature_path); s=pd.read_csv(shap_path)
cols=['Charge_Access','Dist_Fault','Fault_Density','Isopach','Basement_Depth']
assert len(s)==246 and f.well_id.tolist()==s.well_id.tolist()
assert np.max(np.abs(s.base_value+s[cols].sum(axis=1)-s.prediction))<1e-10
labels={'Charge_Access':'Acessibilidade de carga','Dist_Fault':'Distância às falhas','Fault_Density':'Densidade de falhas','Isopach':'Espessura sedimentar estimada','Basement_Depth':'Profundidade do embasamento'}
means={c:float(np.mean(np.abs(s[c]))) for c in cols}; order=sorted(cols,key=lambda c:means[c]);rng=np.random.default_rng(42)
fig,axes=plt.subplots(1,2,figsize=(13.1,5.3),sharey=True,gridspec_kw={'width_ratios':[1.05,1.5]},layout='constrained')
vals=[means[c] for c in order];bars=axes[0].barh(range(5),vals,color=['#19847b' if c=='Charge_Access' else '#27638b' for c in order],height=.65)
for b,v in zip(bars,vals):axes[0].text(v+.0006,b.get_y()+b.get_height()/2,f'{v:.3f}',fontsize=8,va='center',color='#24364a')
axes[0].set_yticks(range(5),[labels[c] for c in order]);axes[0].set_xlim(0,max(vals)*1.28);axes[0].set_xlabel('Média absoluta');axes[0].set_title('A  Importância global',loc='left',fontweight='bold');axes[0].grid(axis='x',color='#dce4ea');axes[0].set_axisbelow(True)
axes[1].axvline(0,color='#9aa7b0',lw=1)
for i,c in enumerate(order):
    colors=(rankdata(f[c].to_numpy(),method='average')-1)/(len(f)-1)
    pts=axes[1].scatter(s[c],i+rng.uniform(-.24,.24,len(s)),c=colors,cmap='coolwarm',vmin=0,vmax=1,s=13,alpha=.7,linewidths=0,rasterized=True)
axes[1].set_xlabel('Contribuição de Shapley para o escore');axes[1].set_title('B  Distribuição nos poços',loc='left',fontweight='bold');axes[1].grid(axis='x',color='#dce4ea');axes[1].set_axisbelow(True)
bar=fig.colorbar(pts,ax=axes[1],shrink=.76,pad=.02);bar.set_ticks([0,1],labels=['Baixo','Alto']);bar.set_label('Valor relativo do atributo')
fig.suptitle('Contribuições dos atributos no modelo independente',fontweight='bold',fontsize=13,color='#24364a')
save(fig,'fig09_shapley_revisada')
print('Figuras revisadas geradas em', OUT)
