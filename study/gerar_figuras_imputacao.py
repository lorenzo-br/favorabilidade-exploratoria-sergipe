from pathlib import Path
import os,sys,io
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R=Path(__file__).resolve().parent;B=R/'independent_figures';D=B/'dados_derivados';out=B/'figuras'
sys.path.insert(0,str(B));import recorte
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})
ink='#24364a';grid='#dce4ea'
def save(fig,name):
    for ext in ['png','pdf','svg']:
        buf=io.BytesIO();fig.savefig(buf,format=ext,dpi=300,bbox_inches='tight',pad_inches=.12)
        (out/(name+'.'+ext)).write_bytes(buf.getvalue())
    plt.close(fig);print('SAVED',name,flush=True)

d=pd.read_csv(D/'espessura_oof_por_poco.csv')
assert len(d)==9 and d.poco.nunique()==4
palette={'1AG1SE':'#27638b','1ALG1SE':'#19847b','1AN3SE':'#bd8129','1NI3SE':'#8a6799'}
fig,ax=plt.subplots(1,2,figsize=(12,5.4),layout='constrained')
for well,sub in d.groupby('poco',sort=True):
    ax[0].scatter(sub.observado_m,sub.estimado_rf_m,s=45,c=palette[well],edgecolors='white',lw=.5,label=well,zorder=3)
ax[0].plot([0,23],[0,23],ls='--',lw=1,color='#758695',label='Estimativa igual à observação')
ax[0].axhline(10,color='#a47b4b',lw=1,ls=':',label='Referência de 10 m')
ax[0].set(xlim=(0,23),ylim=(0,23),xlabel='Espessura observada (m)',ylabel='Estimativa para poço não visto (m)')
ax[0].set_title('A  Estimativas por intervalo',loc='left',fontweight='bold');ax[0].legend(fontsize=7.8,loc='upper left')
cols=['estimado_rf_m','constante_10m_m','mediana_treino_m'];labs=['Random Forest','Referência de 10 m','Mediana do treino'];colors=['#27638b','#bd8129','#8a6799']
by=[]
for well,sub in d.groupby('poco',sort=True):by.append([well]+[float(np.abs(sub[c]-sub.observado_m).mean()) for c in cols])
by=pd.DataFrame(by,columns=['poco']+cols);pos=np.arange(len(by));width=.25
for i,(c,label,color) in enumerate(zip(cols,labs,colors)):ax[1].bar(pos+(i-1)*width,by[c],width=width,label=label,color=color)
ax[1].set_xticks(pos,by.poco,rotation=20,ha='right');ax[1].set_ylabel('Erro absoluto médio (m)');ax[1].set_title('B  Erro por poço',loc='left',fontweight='bold');ax[1].legend(fontsize=8)
for a in ax:a.grid(color=grid,lw=.7);a.set_axisbelow(True)
fig.suptitle('Estimativa experimental da espessura amostrada',fontsize=14,fontweight='bold',color=ink)
fig.text(.5,-.015,'9 intervalos em 4 poços; pontos coincidentes podem se sobrepor. Evidência insuficiente para validação conclusiva.',ha='center',va='top',fontsize=8,color='#435968')
save(fig,'figS5_validacao_espessura_rf')

# Spatial support of the thickness regressor: per-well medians avoid counting
# repeat analytical rows as independent wells. Controls are observed samples.
df=pd.read_csv(D/'intervalos_apos_imputacao_rf.csv');obs=pd.read_csv(D/'intervalos_medidos_treino_rf.csv')
f=df[(df.Source_Unit.isin(['Coqueiro Seco','Muribeca']))&df.base_imputada_rf].copy();f['espessura']=abs(f.Base-f.Topo)
bywell=f.groupby('Poco').agg(X=('X','first'),Y=('Y','first'),espessura=('espessura','median')).reset_index()
inside=recorte.contains(bywell.X,bywell.Y);bywell=bywell.loc[inside].copy()
ctrl=obs[['Poco','X','Y']].drop_duplicates('Poco');dist=cKDTree(ctrl[['X','Y']]).query(bywell[['X','Y']])[0]/1000
fig,axes=plt.subplots(1,2,figsize=(12.3,6.3),layout='constrained')
ax=axes[0];xy=recorte.all_xy/1000;ax.set(xlim=(xy[:,0].min()-4,xy[:,0].max()+4),ylim=(xy[:,1].min()-4,xy[:,1].max()+4),
    xlabel='Coordenada leste UTM (km)',ylabel='Coordenada norte UTM (km)');ax.set_aspect('equal');recorte.decorate(ax)
sc=ax.scatter(bywell.X/1000,bywell.Y/1000,c=bywell.espessura,cmap='viridis',s=34,edgecolors='white',lw=.4,zorder=5)
ctrl_in=ctrl[recorte.contains(ctrl.X,ctrl.Y)];ax.scatter(ctrl_in.X/1000,ctrl_in.Y/1000,s=94,marker='*',color='#f8df7c',edgecolor=ink,lw=.6,zorder=7)
ax.legend(handles=[Line2D([0],[0],marker='*',color='none',markerfacecolor='#f8df7c',markeredgecolor=ink,markersize=9,label='Poço com espessura medida')],loc='lower right',fontsize=8)
fig.colorbar(sc,ax=ax,shrink=.8,pad=.02,label='Mediana das estimativas no poço (m)')
ax.set_title('A  Estimativas por poço',loc='left',fontweight='bold',color=ink)
ax=axes[1];upper=max(200,int(np.ceil(dist.max()/20)*20));ax.hist(dist,bins=np.arange(0,upper+21,20),color='#27638b',edgecolor='white');ax.axvline(np.median(dist),ls='--',color='#bd8129',label=f'Mediana = {np.median(dist):.1f} km')
ax.set(xlabel='Distância ao controle medido mais próximo (km)',ylabel='Número de poços no recorte')
ax.set_title('B  Distância aos controles',loc='left',fontweight='bold',color=ink);ax.grid(axis='y',color=grid);ax.set_axisbelow(True);ax.legend(fontsize=8)
fig.suptitle('Cobertura espacial da estimativa de espessura',fontweight='bold',fontsize=14,color=ink)
fig.text(.5,-.015,'Distância é um diagnóstico de cobertura, não uma medida de erro. Recorte operacional aproximado; limite da bacia não confirmado.',ha='center',va='top',fontsize=8,color='#435968')
save(fig,'figS6_cobertura_imputacao_rf')
