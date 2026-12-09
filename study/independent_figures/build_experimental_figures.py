"""Figures for the independent, geospatially approximate complete rerun."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors,patches
from scipy.stats import rankdata
from sklearn.metrics import roc_curve,roc_auc_score,precision_recall_curve,average_precision_score
from PIL import Image
import build_figures as base
BASE=Path(__file__).resolve().parent; D=BASE/'dados_derivados';BLUE=base.BLUE;TEAL=base.TEAL;RED=base.RED;INK=base.INK;GRID=base.GRID
oof=pd.read_csv(D/'predicoes_oof_experimento.csv',float_precision='round_trip');y=oof.Target.to_numpy();p=oof.escore_oof_experimento_independente.to_numpy()
meta=json.loads((D/'validacao_experimental_metadados.json').read_text());auc=roc_auc_score(y,p);ap=average_precision_score(y,p)
assert len(oof)==246 and y.sum()==39 and abs(auc-meta['roc_auc'])<1e-13 and abs(ap-meta['average_precision'])<1e-13
sc=np.asarray(Image.open(D/'favorabilidade_independente.tif'));su=np.asarray(Image.open(D/'suporte_independente.tif'))
assert sc.shape==su.shape==(1407,1096) and np.isfinite(sc).all() and np.isfinite(su).all()
features=pd.read_csv(D/'atributos_pocos_modelo_independente.csv');shap=pd.read_csv(D/'shapley_pocos_modelo_independente.csv')
assert features.well_id.tolist()==shap.well_id.tolist() and len(shap)==246
cols=['Charge_Access','Dist_Fault','Fault_Density','Isopach','Basement_Depth']
err=np.max(np.abs(shap.base_value+shap[cols].sum(axis=1)-shap.prediction));assert err<1e-10

# Fig. 8
fpr,tpr,_=roc_curve(y,p);precision,recall,_=precision_recall_curve(y,p)
fig,axes=plt.subplots(1,2,figsize=(11.2,5),layout='constrained')
for a in axes:a.set_xlim(0,1);a.set_ylim(0,1);a.grid(color=GRID,lw=.7);a.set_axisbelow(True)
axes[0].plot(fpr,tpr,color=BLUE,lw=2.3,label=f'Random Forest · ROC-AUC = {auc:.3f}')
axes[0].plot([0,1],[0,1],ls='--',color='#9aa7b0',lw=1.1,label='Referência aleatória')
axes[0].set_xlabel('Taxa de falsos positivos');axes[0].set_ylabel('Taxa de verdadeiros positivos');axes[0].set_title('A  Curva ROC',loc='left',fontweight='bold',color=INK)
axes[1].step(recall[::-1],precision[::-1],where='pre',color=TEAL,lw=2.2,label=f'Random Forest · AP = {ap:.3f}')
axes[1].axhline(y.mean(),ls='--',color='#9aa7b0',lw=1.1,label=f'Prevalência = {y.mean():.3f}')
axes[1].set_xlabel('Revocação');axes[1].set_ylabel('Precisão');axes[1].set_title('B  Precisão e revocação',loc='left',fontweight='bold',color=INK)
for a in axes:a.legend(fontsize=8.5,loc='lower right')
fig.suptitle('Avaliação espacial do cenário com imputação por RF',fontsize=13,fontweight='bold',color=INK)
base.save(fig,'fig08_roc_precision_revocacao')

# Interventional Shapley summary from the same independently fitted RF.
labels={'Charge_Access':'Acessibilidade de carga','Dist_Fault':'Distância às falhas','Fault_Density':'Densidade de falhas','Isopach':'Isópaca','Basement_Depth':'Profundidade do embasamento'}
means={c:float(np.mean(np.abs(shap[c]))) for c in cols};order=sorted(cols,key=lambda c:means[c]);rng=np.random.default_rng(42)
fig,axes=plt.subplots(1,2,figsize=(13.1,5.3),sharey=True,gridspec_kw={'width_ratios':[1.05,1.5]},layout='constrained')
vals=[means[c] for c in order];bars=axes[0].barh(range(5),vals,color=[TEAL if c=='Charge_Access' else BLUE for c in order],height=.65)
for b,v in zip(bars,vals):axes[0].text(v+.0006,b.get_y()+b.get_height()/2,f'{v:.3f}',fontsize=8,va='center',color=INK)
axes[0].set_yticks(range(5),[labels[c] for c in order]);axes[0].set_xlim(0,max(vals)*1.28);axes[0].set_xlabel('Média absoluta');axes[0].set_title('A  Importância global',loc='left',fontweight='bold',color=INK);axes[0].grid(axis='x',color=GRID);axes[0].set_axisbelow(True)
axes[1].axvline(0,color='#9aa7b0',lw=1)
for i,c in enumerate(order):
    color=(rankdata(features[c].to_numpy(),method='average')-1)/(len(features)-1)
    pts=axes[1].scatter(shap[c],i+rng.uniform(-.24,.24,len(shap)),c=color,cmap='coolwarm',vmin=0,vmax=1,s=13,alpha=.7,linewidths=0,rasterized=True)
axes[1].set_xlabel('Contribuição de Shapley para o escore');axes[1].set_title('B  Distribuição nos poços',loc='left',fontweight='bold',color=INK);axes[1].grid(axis='x',color=GRID);axes[1].set_axisbelow(True)
bar=fig.colorbar(pts,ax=axes[1],shrink=.76,pad=.02);bar.set_ticks([0,1],labels=['Baixo','Alto']);bar.set_label('Valor relativo do atributo')
fig.suptitle('Contribuições dos atributos no modelo independente',fontweight='bold',fontsize=13,color=INK)
base.save(fig,'fig09_shapley')

# S2. Per-feature dependence points without causal interpretation.
display={'Charge_Access':('Acessibilidade de carga (×10³)',1000),'Dist_Fault':('Distância às falhas (km)',1000),
         'Fault_Density':('Densidade de falhas (índice)',1),'Isopach':('Isópaca (m)',1),'Basement_Depth':('Profundidade do embasamento (m)',1)}
fig,axes=plt.subplots(2,3,figsize=(13,7.4),layout='constrained')
for i,c in enumerate(cols):
    ax=axes.ravel()[i];label,div=display[c];ax.scatter(features[c]/div,shap[c],s=14,color=BLUE,alpha=.62,edgecolors='none',rasterized=True)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(4));ax.axhline(0,color='#9aa7b0',lw=.8);ax.set_xlabel(label);ax.set_ylabel('Contribuição de Shapley');ax.set_title('ABCDE'[i],loc='left',fontweight='bold',color=INK);ax.grid(color=GRID,lw=.6);ax.set_axisbelow(True)
axes.ravel()[5].axis('off');axes.ravel()[5].text(.02,.7,'Valores nos 246 poços\nda base de ajuste.\n\nReferência: distribuição empírica\ndos cinco atributos.',transform=axes.ravel()[5].transAxes,fontsize=10,color=INK,linespacing=1.5)
fig.suptitle('Contribuições de Shapley e atributos de entrada',fontweight='bold',fontsize=13,color=INK)
base.save(fig,'figS2_dependencias_shapley_independentes')

# Independent final score and support.
fig,axes=plt.subplots(1,2,figsize=(11.7,7.5),layout='constrained')
for a in axes:base.mapaxis(a)
im=axes[0].imshow(sc,origin='upper',extent=base.ext,cmap='magma',vmin=0,vmax=1,rasterized=True);base.panel(axes[0],'A  Escore não calibrado');base.cbar(fig,im,axes[0],'Escore do Random Forest')
im=axes[1].imshow(su,origin='upper',extent=base.ext,cmap='viridis',vmin=0,vmax=1,rasterized=True);base.panel(axes[1],'B  Suporte heurístico');base.cbar(fig,im,axes[1],'Índice heurístico de suporte')
fig.suptitle('Escore e suporte no cenário com imputação por RF',fontweight='bold',fontsize=14,color=INK)
base.save(fig,'fig10_favorabilidade_e_suporte')

fig,axes=plt.subplots(1,2,figsize=(11.6,7.5),layout='constrained')
for a in axes:base.mapaxis(a)
im=axes[0].imshow(su,origin='upper',extent=base.ext,cmap='viridis',vmin=0,vmax=1,rasterized=True);base.panel(axes[0],'A  Suporte contínuo');base.cbar(fig,im,axes[0],'Índice heurístico')
msk=su>=.35;axes[1].imshow(msk,origin='upper',extent=base.ext,cmap=colors.ListedColormap(['#e7e3df','#217e77']),vmin=0,vmax=1,rasterized=True)
base.panel(axes[1],'B  Limiar operacional de 0,35');base.scatter_wells(axes[1],size=4)
axes[1].legend(handles=[patches.Patch(color='#e7e3df',label='Suporte < 0,35'),patches.Patch(color='#217e77',label='Suporte ≥ 0,35')],loc='lower right',fontsize=8)
fig.suptitle('Diagnóstico de suporte independente',fontweight='bold',fontsize=14,color=INK)
base.save(fig,'figS3_suporte_independente')

cats=(sc>=.25).astype(np.uint8)+2*(su>=.35).astype(np.uint8);count=np.bincount(cats[base.ROI],minlength=4);percent=100*count/base.ROI.sum()
assert int(count.sum())==int(base.ROI.sum())
pd.DataFrame({'categoria':['escore_baixo_suporte_baixo','escore_alto_suporte_baixo','escore_baixo_suporte_alto','escore_alto_suporte_alto'],
              'celulas':count,'percentual':percent}).to_csv(D/'quadrantes_grade_independente.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12.5,7),layout='constrained');base.mapaxis(axes[0],False)
cm=colors.ListedColormap(['#e4e9ed','#dfaa66','#88b4ba','#285d7d']);axes[0].imshow(cats,origin='upper',extent=base.ext,cmap=cm,vmin=-.5,vmax=3.5,interpolation='nearest',rasterized=True);base.panel(axes[0],'A  Classes na grade')
labs=[f'Escore < 0,25; suporte < 0,35  ({percent[0]:.2f}%)',f'Escore ≥ 0,25; suporte < 0,35  ({percent[1]:.2f}%)',
      f'Escore < 0,25; suporte ≥ 0,35  ({percent[2]:.2f}%)',f'Escore ≥ 0,25; suporte ≥ 0,35  ({percent[3]:.2f}%)']
axes[0].legend(handles=[patches.Patch(color=cm(i),label=labs[i]) for i in range(4)],loc='lower right',fontsize=7.5,framealpha=.95)
ax=axes[1];sample=np.flatnonzero(base.ROI.ravel())[::25];ax.scatter(su.ravel()[sample],sc.ravel()[sample],s=1,c='#35667a',alpha=.17,rasterized=True)
ax.axvline(.35,color=TEAL,lw=1.2,ls='--');ax.axhline(.25,color=RED,lw=1.2,ls='--');ax.set(xlim=(0,1),ylim=(0,1),xlabel='Suporte heurístico',ylabel='Escore não calibrado');ax.grid(color=GRID)
ax.set_title('B  Amostra sistemática de células',loc='left',fontweight='bold',color=INK);fig.suptitle('Escore e suporte: limiares operacionais',fontweight='bold',fontsize=14,color=INK)
base.save(fig,'figS4_quadrantes_independentes')
print('EXPERIMENTAL FIGURES DONE',flush=True)
