"""Create independently redrawn Sergipe figures from traceable inputs.

The geochemical/Dijkstra panels are independently recomputed.  The classifier,
OOF and support panels use the historical stored results, explicitly labelled.
"""
from pathlib import Path
import json, os, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, patches
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
from read_raster import read_geotiff
from geodesia import read_polygon_shp
import recorte

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
DER=BASE/'derived'; OUT=BASE/'figuras'; OUT.mkdir(exist_ok=True)
OUTDATA=BASE/'dados_derivados'; OUTDATA.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.8,'axes.titlesize':11,
    'axes.labelsize':9.5,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white',
    'figure.facecolor':'white'})
INK='#24364a'; BLUE='#27638b'; TEAL='#19847b'; RED='#be504a'; GOLD='#bd8129'; GRID='#dce4ea'
score,bounds=read_geotiff(ROOT/'verify_oct27/new/favorability_map.tif')
support,bounds2=read_geotiff(ROOT/'verify_oct27/new/confidence_mask.tif')
assert bounds==bounds2 and score.shape==support.shape==(1407,1096)
minx,miny,maxx,maxy=np.array(bounds)/1000
ext=(minx,maxx,miny,maxy)
W=pd.read_csv(BASE/'raw/fault_well_metrics.csv')
W=W[W.population.isin(['barren_dry','discoveries'])].copy()
W['fold']=((np.floor(W.x_utm/15000).astype(int)+np.floor(W.y_utm/15000).astype(int))%5)
assert len(W)==246 and (W.Target==1).sum()==39 and (W.Target==0).sum()==207
W['dentro_recorte']=recorte.contains(W.x_utm.to_numpy(),W.y_utm.to_numpy())
ROI=recorte.grid_mask(score.shape)
assert ROI.any() and not ROI.all()
(OUTDATA/'recorte_utilizado.geojson').write_text(json.dumps(recorte.as_geojson(),ensure_ascii=False),encoding='utf-8')
pd.DataFrame({'well_id':W.well_id,'population':W.population,'dentro_recorte':W.dentro_recorte}).to_csv(OUTDATA/'pocos_dentro_e_fora_recorte.csv',index=False)
plot_minx=recorte.all_xy[:,0].min()/1000-4;plot_maxx=recorte.all_xy[:,0].max()/1000+4
plot_miny=recorte.all_xy[:,1].min()/1000-4;plot_maxy=recorte.all_xy[:,1].max()/1000+4
W.to_csv(OUTDATA/'pocos_folds_reconstruidos.csv',index=False)
M=json.loads((ROOT/'verify_oct27/new/pipeline_metrics.json').read_text(encoding='utf-8'))
y=np.asarray(M['benchmarks']['Proposed_RF']['y_true'],dtype=int)
p=np.asarray(M['benchmarks']['Proposed_RF']['y_pred'],dtype=float)
assert len(y)==246 and y.sum()==39 and len(p)==len(y) and np.isfinite(p).all()
auc=roc_auc_score(y,p); ap=average_precision_score(y,p)
assert abs(auc-0.5941409637061811)<1e-12 and abs(ap-0.2372618961498556)<1e-12
pd.DataFrame({'classe':y,'escore_oof_historico':p}).to_csv(OUTDATA/'predicoes_oof_historicas.csv',index=False)
coq=pd.read_csv(DER/'controles_coqueiro.csv');mur=pd.read_csv(DER/'controles_muribeca.csv')
g=np.load(DER/'gpr_duas_formacoes.npz'); dj=np.load(DER/'dijkstra_independente.npz')
faults=read_polygon_shp(BASE/'raw/falha_embasamento2.shp')
segments=[ring/1000 for item in faults for ring in item if len(ring)>=2]
sources=dj['sources']; sx=(672500+(sources[:,1]+.5)*250)/1000; sy=(9031250-(sources[:,0]+.5)*250)/1000
ctrl=pd.concat([coq,mur]).drop_duplicates(subset=['X','Y'])
sdist=cKDTree(ctrl[['X','Y']].to_numpy()).query(np.c_[sx*1000,sy*1000])[0]/1000
pd.DataFrame({'linha':sources[:,0],'coluna':sources[:,1],'x_utm_m':sx*1000,'y_utm_m':sy*1000,
              'distancia_controle_mais_proximo_km':sdist}).to_csv(OUTDATA/'fontes_dijkstra_reproducao.csv',index=False)

def save(fig,name):
    selected=os.environ.get('FIG_ONLY','').split(',')
    if selected != [''] and name not in selected:
        plt.close(fig); return
    map_names=('fig01_','fig03_','fig04_','fig05_','fig06_','fig10_','figS1_','figS3_','figS4_')
    if name.startswith(map_names):
        fig.text(.5,-.006,'Imputação RF exploratória · '+recorte.LABEL,ha='center',va='top',fontsize=7.5,color='#435968')
    else:
        fig.text(.5,-.006,'Cenário exploratório: espessuras estimadas por Random Forest',ha='center',va='top',fontsize=7.5,color='#435968')
    for extn in ('png','pdf','svg'):
        buf=io.BytesIO()
        fig.savefig(buf,format=extn,dpi=300,bbox_inches='tight',pad_inches=.12)
        payload=buf.getvalue()
        if len(payload)<1000:raise ValueError(f'Incomplete {name}.{extn}')
        if extn=='png':
            from PIL import Image
            with Image.open(io.BytesIO(payload)) as check:check.verify()
        if extn=='svg':
            import xml.etree.ElementTree as ET
            ET.fromstring(payload)
        dest=OUT/f'{name}.{extn}';temp=OUT/f'.{name}.{extn}.tmp'
        with temp.open('wb') as f:
            f.write(payload);f.flush();os.fsync(f.fileno())
        os.replace(temp,dest)
    plt.close(fig);print('SAVED',name,flush=True)
def mapaxis(ax,grid=True):
    ax.set_xlim(plot_minx,plot_maxx);ax.set_ylim(plot_miny,plot_maxy);ax.set_aspect('equal')
    ax.set_xlabel('Coordenada leste UTM (km)');ax.set_ylabel('Coordenada norte UTM (km)')
    if grid:ax.grid(color='white',alpha=.3,lw=.5)
    recorte.decorate(ax)
def fault_lines(ax,color='#526b7b',alpha=.6,lw=.35):
    item=LineCollection(segments,colors=color,alpha=alpha,linewidths=lw,zorder=2)
    ax.add_collection(item);recorte.clip_artist(item,ax)
def scatter_wells(ax,frame=W,size=9,alpha=.8):
    frame=frame.loc[recorte.contains(frame.x_utm.to_numpy(),frame.y_utm.to_numpy())]
    a=frame[frame.Target==0];b=frame[frame.Target==1]
    ax.scatter(a.x_utm/1000,a.y_utm/1000,s=size,c='#8c98a4',alpha=alpha,edgecolors='none',zorder=5,label='Seco sem indícios')
    ax.scatter(b.x_utm/1000,b.y_utm/1000,s=size*1.8,c=RED,marker='^',edgecolors='white',linewidths=.25,zorder=6,label='Descoberta')
def scale_north(ax):
    left=plot_minx+12; y0=plot_miny+15
    ax.plot([left,left+50],[y0,y0],color=INK,lw=2.2,zorder=10)
    ax.plot([left,left],[y0-2,y0+2],color=INK,lw=1,zorder=10)
    ax.plot([left+50,left+50],[y0-2,y0+2],color=INK,lw=1,zorder=10)
    ax.text(left+25,y0+3,'50 km',ha='center',fontsize=8,color=INK,zorder=10)
    ax.annotate('N',xy=(.94,.92),xytext=(.94,.83),xycoords='axes fraction',ha='center',
                arrowprops={'arrowstyle':'-|>','lw':1,'color':INK},color=INK,fontsize=9,zorder=10)
def panel(ax,text):ax.text(.015,.98,text,transform=ax.transAxes,va='top',fontweight='bold',fontsize=11,
                           bbox={'facecolor':'white','alpha':.88,'edgecolor':'none','pad':2},zorder=20)
def cbar(fig,m,ax,label):
    bar=fig.colorbar(m,ax=ax,shrink=.82,pad=.02);bar.set_label(label);return bar
def title(fig,text,sub=''):
    fig.suptitle(text,fontsize=14,fontweight='bold',color=INK,y=.985)
    if sub:fig.text(.5,.948,sub,ha='center',va='top',fontsize=9,color='#4e5e6d')

# 01. Study data and grid, avoiding a claimed geological outline.
fig,ax=plt.subplots(figsize=(7.8,8.3),layout='constrained');fig.set_constrained_layout_pads(h_pad=.11,w_pad=.11)
ax.set_facecolor('#f3f6f8');fault_lines(ax,alpha=.7,lw=.55);scatter_wells(ax,size=14)
mapaxis(ax,False);scale_north(ax)
handles=[Line2D([0],[0],color='#526b7b',lw=.9,label='Contorno dos polígonos de falhas'),
         Line2D([0],[0],color=INK,lw=.9,label='Recorte cartográfico'),
         Line2D([0],[0],marker='o',color='none',markerfacecolor='#8c98a4',markeredgecolor='none',markersize=6,label=f"Secos sem indícios ({int(((W.Target==0)&W.dentro_recorte).sum())})"),
         Line2D([0],[0],marker='^',color='none',markerfacecolor=RED,markeredgecolor='white',markersize=7,label=f"Descobertas ({int(((W.Target==1)&W.dentro_recorte).sum())})")]
ax.legend(handles=handles,loc='lower right',fontsize=8.5,framealpha=.96)
ax.set_title('Poços e dados estruturais',loc='left',pad=10,fontweight='bold',color=INK)
save(fig,'fig01_pocos_e_dominio')

# 02. Workflow with explicitly separate historical CV architecture.
fig=plt.figure(figsize=(13,8));ax=fig.add_axes([.02,.03,.96,.92]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
ax.text(.02,.98,'Fluxo de processamento e avaliação espacial',fontsize=15,fontweight='bold',color=INK,va='top')
ax.text(.02,.935,'A avaliação histórica disponível difere da configuração usada no mapa final.',fontsize=9.5,color='#526675')
def box(x,y,w,h,headline,body,face='#f2f6f8',edge='#b6c7d0'):
    ax.add_patch(patches.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.007,rounding_size=.012',facecolor=face,edgecolor=edge,lw=1))
    ax.text(x+.012,y+h-.018,headline,fontsize=10,fontweight='bold',color=INK,va='top')
    ax.text(x+.012,y+h-.052,body,fontsize=8.4,color='#344b5b',va='top',linespacing=1.25)
def arrow(x,y,x2,y2):ax.annotate('',xy=(x2,y2),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.2,color='#718896'))
ax.text(.03,.865,'A  MAPA FINAL',fontweight='bold',fontsize=11,color=TEAL)
ax.text(.53,.865,'B  VALIDAÇÃO HISTÓRICA',fontweight='bold',fontsize=11,color=BLUE)
for x in (.03,.53):
    box(x,.745,.43,.09,'Dados geoquímicos e estratigráficos','Rock-Eval → indicador por poço e formação')
    box(x,.610,.43,.09,'Regressão por processos gaussianos',
        'Dois GPRs, um por formação; soma das médias' if x<.5 else 'Um GPR da carga agregada por poço',face='#edf7f6' if x<.5 else '#eef4f9')
    box(x,.475,.43,.09,'Acessibilidade estrutural','Custos relativos e caminhos mínimos por Dijkstra')
    box(x,.340,.43,.09,'Random Forest ponderado',
        '150 árvores; profundidade máxima 6' if x<.5 else '100 árvores; profundidade máxima 5',face='#edf7f6' if x<.5 else '#eef4f9')
    box(x,.205,.43,.09,'Produto',
        'Escore regional e índice heurístico de suporte' if x<.5 else 'Predições out-of-fold e métricas ROC-AUC / AP')
    for y0 in [.745,.610,.475,.340]:arrow(x+.215,y0-.006,x+.215,y0-.038)
ax.text(.03,.12,'Atributos estruturais e ponderação por densidade de poços são incorporados no classificador.',fontsize=9,color=INK)
ax.text(.03,.075,'O alinhamento da configuração avaliada com a configuração cartográfica ainda deve ser verificado.',fontsize=9,color=INK)
save(fig,'fig02_fluxo_e_avaliacao_historica')

# 03. Dijkstra cost surfaces, independent polygon rasterization.
fig,axes=plt.subplots(1,2,figsize=(11.8,7.7),layout='constrained')
for ax in axes:mapaxis(ax)
im=axes[0].imshow(dj['cost'],origin='upper',extent=ext,cmap='viridis_r',vmin=.2,vmax=1.,interpolation='nearest',rasterized=True)
panel(axes[0],'A  Custo relativo por célula');cbar(fig,im,axes[0],'1 / condutância relativa')
im=axes[1].imshow(dj['min_cost']/1000,origin='upper',extent=ext,cmap='cividis',interpolation='nearest',rasterized=True)
in_sources=recorte.contains(sx*1000,sy*1000)
axes[1].scatter(sx[in_sources],sy[in_sources],s=28,marker='*',color='#f7de81',edgecolors='#24364a',linewidths=.35,zorder=5)
panel(axes[1],'B  Menor custo acumulado');cbar(fig,im,axes[1],'Custo acumulado (km equivalentes)')
fig.suptitle('Custo estrutural e caminhos mínimos',fontweight='bold',fontsize=14,color=INK)
save(fig,'fig03_custos_dijkstra_reproducao')

# 04. Accessibility with source locations and controls.
fig,ax=plt.subplots(figsize=(8,8.2),layout='constrained');mapaxis(ax)
im=ax.imshow(dj['access'],origin='upper',extent=ext,cmap='inferno',interpolation='nearest',rasterized=True)
ctrl_in=ctrl.loc[recorte.contains(ctrl.X.to_numpy(),ctrl.Y.to_numpy())]
ax.scatter(ctrl_in.X/1000,ctrl_in.Y/1000,s=19,marker='o',facecolors='white',edgecolors='#1b3845',linewidths=.6,zorder=5,label='Controles geoquímicos no recorte')
ax.scatter(sx[in_sources],sy[in_sources],s=54,marker='*',color='#ffe78a',edgecolors='#1a2530',linewidths=.5,zorder=6,label=f'Fontes no recorte ({int(in_sources.sum())} de 25)')
fault_lines(ax,color='white',alpha=.13,lw=.3);cbar(fig,im,ax,'Índice relativo de acessibilidade')
ax.legend(loc='lower left',fontsize=8.2,framealpha=.92);ax.set_title('Acessibilidade e fontes selecionadas',loc='left',fontweight='bold',color=INK)
save(fig,'fig04_acessibilidade_e_fontes_reproducao')

# 05. Full-population KDE and exact project weights.
coords=W[['x_utm','y_utm']].to_numpy(float);dv=coords[:,None,:]-coords[None,:,:]
density=np.mean(np.exp(-.5*(dv*dv).sum(axis=-1)/(8000**2))/(2*np.pi*8000**2),axis=1)
weights=1/(density+.05*density.max());weights*=len(weights)/weights.sum()
neff=weights.sum()**2/np.sum(weights**2);W['peso_ipw']=weights
gx=np.arange(672500+500,946500,1000);gy=np.arange(8679500+500,9031250,1000);xx,yy=np.meshgrid(gx,gy)
query=np.c_[xx.ravel(),yy.ravel()];rho=np.empty(len(query))
for start in range(0,len(query),3000):
    delta=query[start:start+3000,None,:]-coords[None,:,:]
    rho[start:start+3000]=np.mean(np.exp(-.5*np.sum(delta*delta,axis=2)/(8000**2))/(2*np.pi*8000**2),axis=1)*1e6
rho=rho.reshape(xx.shape)
fig,axes=plt.subplots(1,2,figsize=(11.8,7.4),layout='constrained')
for ax in axes:mapaxis(ax)
im=axes[0].imshow(rho,origin='lower',extent=ext,cmap='magma',interpolation='bilinear',rasterized=True);panel(axes[0],'A  Densidade espacial');cbar(fig,im,axes[0],'KDE normalizada (km⁻²)')
in_wells=W.dentro_recorte.to_numpy()
sc=axes[1].scatter(coords[in_wells,0]/1000,coords[in_wells,1]/1000,c=weights[in_wells],s=18+weights[in_wells]*6,cmap='viridis',edgecolors='white',linewidth=.2,zorder=4)
panel(axes[1],'B  Pesos relativos por poço');cbar(fig,sc,axes[1],'Peso normalizado')
axes[1].text(.04,.045,f'Base: n = 246  |  n efetivo = {neff:.1f}\nNo recorte: {int(in_wells.sum())} poços',transform=axes[1].transAxes,fontsize=8.5,bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
fig.suptitle('Densidade de perfuração e ponderação',fontweight='bold',fontsize=14,color=INK)
save(fig,'fig05_densidade_e_pesos')

# 06. Spatial folds reconstructed deterministically from exported well positions.
bx=np.arange(int(np.floor(672500/15000)),int(np.ceil(946500/15000)))
by=np.arange(int(np.floor(8679500/15000)),int(np.ceil(9031250/15000)))
checker=(by[:,None]+bx[None,:])%5
fig=plt.figure(figsize=(10.7,7.6),layout='constrained');gs=fig.add_gridspec(1,2,width_ratios=[1.7,1])
ax=fig.add_subplot(gs[0]);mapaxis(ax,False)
cmap=colors.ListedColormap(['#b5d6e8','#b5dccc','#f3d4a2','#d1c4df','#e5b9b9'])
ax.imshow(checker,origin='lower',extent=(bx[0]*15,(bx[-1]+1)*15,by[0]*15,(by[-1]+1)*15),cmap=cmap,vmin=-.5,vmax=4.5,interpolation='nearest')
scatter_wells(ax,size=18,alpha=.9);ax.legend(loc='lower right',fontsize=8)
ax.set_title('Grupos espaciais de teste',loc='left',fontweight='bold',color=INK)
ax2=fig.add_subplot(gs[1]);ax2.axis('off')
counts=pd.crosstab(W.fold,W.Target).reindex(index=range(5),columns=[0,1],fill_value=0)
counts.columns=['Secos','Descobertas'];counts['Total']=counts.sum(axis=1)
counts.to_csv(OUTDATA/'contagem_folds.csv',index_label='fold')
ax2.text(0,.93,'Poços por grupo · base completa',fontsize=11,fontweight='bold',color=INK,transform=ax2.transAxes)
tab=ax2.table(cellText=[[f'{i}',*map(str,counts.loc[i].tolist())] for i in counts.index],
              colLabels=['Grupo','Secos','Desc.','Total'],cellLoc='center',loc='center',bbox=[0,.38,1,.48]);tab.auto_set_font_size(False);tab.set_fontsize(9.2)
for (r,c),cell in tab.get_celld().items():
    cell.set_edgecolor('#d8e1e6');cell.set_facecolor('#edf2f5' if r==0 else ('#ffffff' if r%2 else '#f6f8f9'))
    if r>0 and c==0:cell.set_facecolor(cmap(r-1))
    if r==0:cell.set_text_props(weight='bold',color=INK)
ax2.text(0,.22,f'Blocos de 15 × 15 km\nSem faixa de exclusão (buffer)\n{int(W.dentro_recorte.sum())} de 246 poços dentro do recorte\nGrupos reconstruídos pela regra do código',fontsize=8.8,color=INK,transform=ax2.transAxes,linespacing=1.5)
save(fig,'fig06_blocos_e_folds_reconstruidos')

# 07. ROC and precision-recall, historical OOF only.
fpr,tpr,_=roc_curve(y,p);precision,recall,_=precision_recall_curve(y,p);prev=float(y.mean())
fig,axes=plt.subplots(1,2,figsize=(11.2,5),layout='constrained')
for ax in axes:ax.set_xlim(0,1);ax.set_ylim(0,1);ax.grid(color=GRID,lw=.7);ax.set_axisbelow(True)
axes[0].plot(fpr,tpr,color=BLUE,lw=2.3,label=f'Random Forest · ROC-AUC = {auc:.3f}')
axes[0].plot([0,1],[0,1],ls='--',color='#9aa7b0',lw=1.1,label='Referência aleatória')
axes[0].set_xlabel('Taxa de falsos positivos');axes[0].set_ylabel('Taxa de verdadeiros positivos');axes[0].set_title('A  Curva ROC',loc='left',fontweight='bold',color=INK)
axes[1].step(recall[::-1],precision[::-1],where='pre',color=TEAL,lw=2.2,label=f'Random Forest · AP = {ap:.3f}')
axes[1].axhline(prev,ls='--',color='#9aa7b0',lw=1.1,label=f'Prevalência = {prev:.3f}')
axes[1].set_xlabel('Revocação');axes[1].set_ylabel('Precisão');axes[1].set_title('B  Precisão e revocação',loc='left',fontweight='bold',color=INK)
for ax in axes:ax.legend(fontsize=8.5,loc='lower right')
fig.suptitle('Desempenho out-of-fold da configuração histórica',fontsize=13,fontweight='bold',color=INK)
save(fig,'fig07_roc_precision_recall_historica')

# 08. Ranking using exact historical OOF arrays.
order=np.argsort(p)[::-1];cum=np.cumsum(y[order]);k=int(np.flatnonzero(cum>=.5*y.sum())[0]+1)
x=np.r_[0,np.arange(1,len(y)+1)/len(y)*100];z=np.r_[0,cum/y.sum()*100]
assert k==113 and cum[k-1]==20
fig,ax=plt.subplots(figsize=(8.1,6),layout='constrained');ax.step(x,z,where='post',color=BLUE,lw=2.2,label='Random Forest · OOF histórico')
ax.plot([0,100],[0,100],color='#929fa9',ls='--',lw=1.2,label='Ordenação aleatória esperada')
ax.scatter([100*k/len(y)],[100*cum[k-1]/y.sum()],s=35,c=RED,zorder=4)
ax.annotate('113 de 246 poços\n20 de 39 descobertas',xy=(100*k/len(y),100*cum[k-1]/y.sum()),xytext=(52,38),fontsize=9,
            arrowprops={'arrowstyle':'->','color':INK,'lw':1},color=INK)
ax.set(xlim=(0,100),ylim=(0,100),xlabel='Poços ordenados acumulados (%)',ylabel='Descobertas acumuladas (%)')
ax.grid(color=GRID);ax.legend(loc='lower right',fontsize=9)
ax.set_title('Ordenação acumulada de poços',loc='left',fontweight='bold',color=INK,pad=8)
save(fig,'fig08_ordenacao_acumulada_historica')

# 09. Historical model SHAP summary only; full SHAP samples were not saved.
sh=M['shap_mean_abs_importance'];names={'Charge_Access':'Acessibilidade de carga','Dist_Fault':'Distância às falhas',
       'Fault_Density':'Densidade de falhas','Isopach':'Isópaca','Basement_Depth':'Profundidade do embasamento'}
items=sorted(sh.items(),key=lambda kv:kv[1]);fig,ax=plt.subplots(figsize=(8.1,4.9),layout='constrained')
vals=[v for k,v in items];labs=[names[k] for k,v in items];bar=ax.barh(labs,vals,color=[TEAL if k=='Charge_Access' else BLUE for k,v in items],height=.65)
for b,v in zip(bar,vals):ax.text(v+.0008,b.get_y()+b.get_height()/2,f'{v:.4f}',va='center',fontsize=9,color=INK)
ax.set_xlim(0,max(vals)*1.23);ax.set_xlabel('Média absoluta de SHAP no modelo histórico');ax.grid(axis='x',color=GRID);ax.set_axisbelow(True)
ax.set_title('Importância global dos atributos',loc='left',fontweight='bold',color=INK)
save(fig,'fig09_importancia_shap_historica')

# 10. Historical score and support, two separate continuous panels.
fig,axes=plt.subplots(1,2,figsize=(11.7,7.5),layout='constrained')
for ax in axes:mapaxis(ax)
im=axes[0].imshow(score,origin='upper',extent=ext,cmap='magma',vmin=0,vmax=1,rasterized=True)
panel(axes[0],'A  Escore não calibrado');scatter_wells(axes[0],size=5);cbar(fig,im,axes[0],'Escore do Random Forest')
im=axes[1].imshow(support,origin='upper',extent=ext,cmap='viridis',vmin=0,vmax=1,rasterized=True)
panel(axes[1],'B  Suporte heurístico');scatter_wells(axes[1],size=5);cbar(fig,im,axes[1],'Índice heurístico de suporte')
fig.suptitle('Escore e suporte na grade histórica',fontweight='bold',fontsize=14,color=INK)
save(fig,'fig10_escore_e_suporte_historicos')

# S1. Refit GPR means and variances from current input snapshot.
fig,axes=plt.subplots(2,2,figsize=(11.5,10.8),layout='constrained')
meanmax=max(float(g['coqueiro_media'].max()),float(g['muribeca_media'].max()))
varmax=max(float(g['coqueiro_variancia'].max()),float(g['muribeca_variancia'].max()))
for row,(name,frame) in enumerate([('coqueiro',coq),('muribeca',mur)]):
    for col,(kind,cmap,maxval,label) in enumerate([('media','magma',meanmax,'Média de Q-proxy (t HC/m²)'),('variancia','viridis',varmax,'Variância preditiva (unidade²)')]):
        ax=axes[row,col];mapaxis(ax)
        im=ax.imshow(g[name+'_'+kind],origin='upper',extent=ext,cmap=cmap,vmin=0,vmax=maxval,interpolation='nearest',rasterized=True)
        frame_in=frame.loc[recorte.contains(frame.X.to_numpy(),frame.Y.to_numpy())]
        ax.scatter(frame_in.X/1000,frame_in.Y/1000,s=12,facecolors='none',edgecolors='white',linewidths=.65,zorder=5)
        form='Coqueiro Seco' if name=='coqueiro' else 'Muribeca'
        panel(ax,('ABCD'[row*2+col])+f'  {form} · '+('média' if col==0 else 'variância'))
        cbar(fig,im,ax,label)
fig.suptitle('Superfícies geoquímicas por formação',fontweight='bold',fontsize=14,color=INK)
save(fig,'figS1_gpr_formacoes_reproducao')

# S3. Historical support and fixed threshold.
fig,axes=plt.subplots(1,2,figsize=(11.6,7.5),layout='constrained')
for ax in axes:mapaxis(ax)
im=axes[0].imshow(support,origin='upper',extent=ext,cmap='viridis',vmin=0,vmax=1,rasterized=True);panel(axes[0],'A  Suporte contínuo');cbar(fig,im,axes[0],'Índice heurístico')
mask=support>=.35;im=axes[1].imshow(mask,origin='upper',extent=ext,cmap=colors.ListedColormap(['#e7e3df','#217e77']),vmin=0,vmax=1,rasterized=True)
panel(axes[1],'B  Limiar operacional de 0,35');scatter_wells(axes[1],size=4)
axes[1].legend(handles=[patches.Patch(color='#e7e3df',label='Suporte < 0,35'),patches.Patch(color='#217e77',label='Suporte ≥ 0,35')],loc='lower right',fontsize=8)
fig.suptitle('Diagnóstico de suporte histórico',fontweight='bold',fontsize=14,color=INK)
save(fig,'figS3_suporte_historico')

# S4. Joint threshold analysis across the full computational grid.
cats=(score>=.25).astype(np.uint8)+2*(support>=.35).astype(np.uint8)
cnt=np.bincount(cats[ROI],minlength=4); pct=100*cnt/ROI.sum()
assert int(cnt.sum())==int(ROI.sum())
pd.DataFrame({'categoria':['escore_baixo_suporte_baixo','escore_alto_suporte_baixo','escore_baixo_suporte_alto','escore_alto_suporte_alto'],
              'celulas':cnt,'percentual':pct}).to_csv(OUTDATA/'quadrantes_grade_historica.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12.5,7),layout='constrained');mapaxis(axes[0],False)
cm=colors.ListedColormap(['#e4e9ed','#dfaa66','#88b4ba','#285d7d'])
axes[0].imshow(cats,origin='upper',extent=ext,cmap=cm,vmin=-.5,vmax=3.5,interpolation='nearest',rasterized=True);panel(axes[0],'A  Classes na grade')
labs=[f'Escore < 0,25; suporte < 0,35  ({pct[0]:.2f}%)',f'Escore ≥ 0,25; suporte < 0,35  ({pct[1]:.2f}%)',
      f'Escore < 0,25; suporte ≥ 0,35  ({pct[2]:.2f}%)',f'Escore ≥ 0,25; suporte ≥ 0,35  ({pct[3]:.2f}%)']
axes[0].legend(handles=[patches.Patch(color=cm(i),label=labs[i]) for i in range(4)],loc='lower right',fontsize=7.5,framealpha=.95)
ax=axes[1];idx=np.flatnonzero(ROI.ravel())[::25];ax.scatter(support.ravel()[idx],score.ravel()[idx],s=1,c='#35667a',alpha=.17,rasterized=True)
ax.axvline(.35,color=TEAL,lw=1.2,ls='--');ax.axhline(.25,color=RED,lw=1.2,ls='--')
ax.set(xlim=(0,1),ylim=(0,1),xlabel='Suporte heurístico',ylabel='Escore não calibrado');ax.grid(color=GRID);ax.set_title('B  Amostra sistemática de células',loc='left',fontweight='bold',color=INK)
fig.suptitle('Escore e suporte: limiares operacionais',fontweight='bold',fontsize=14,color=INK)
save(fig,'figS4_quadrantes_historicos')

audit={'n_wells':len(W),'n_positive':int(y.sum()),'fold_counts':counts.to_dict(orient='index'),
       'roc_auc_historico':auc,'average_precision_historico':ap,'prevalencia':prev,
       'rank_half_wells':k,'rank_half_discoveries':int(cum[k-1]),'ipw_neff':neff,
       'raster_cells':int(ROI.sum()),'quadrant_counts':cnt.tolist(),'quadrant_percent':pct.tolist(),
       'source_distance_km_median':float(np.median(sdist)), 'sources_over_50km':int((sdist>50).sum()),
       'sources_over_100km':int((sdist>100).sum())}
(OUTDATA/'conferencia_numerica.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
print('ALL DONE',json.dumps(audit,ensure_ascii=False),flush=True)
