"""Gera as figuras espaciais a partir das camadas recalculadas."""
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
from geodesia import read_polygon_shp
import recorte

BASE=Path(__file__).resolve().parent
DER=BASE/'derived'; OUT=BASE/'figuras'; OUT.mkdir(exist_ok=True)
OUTDATA=BASE/'dados_derivados'; OUTDATA.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.8,'axes.titlesize':11,
    'axes.labelsize':9.5,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white',
    'figure.facecolor':'white'})
INK='#24364a'; BLUE='#27638b'; TEAL='#19847b'; RED='#be504a'; GOLD='#bd8129'; GRID='#dce4ea'
minx,miny,maxx,maxy=672.5,8679.5,946.5,9031.25
ext=(minx,maxx,miny,maxy)
W=pd.read_csv(BASE/'raw/fault_well_metrics.csv')
W=W[W.population.isin(['barren_dry','discoveries'])].copy()
W['fold']=((np.floor(W.x_utm/15000).astype(int)+np.floor(W.y_utm/15000).astype(int))%5)
assert len(W)==246 and (W.Target==1).sum()==39 and (W.Target==0).sum()==207
W['dentro_recorte']=recorte.contains(W.x_utm.to_numpy(),W.y_utm.to_numpy())
ROI=recorte.grid_mask()
assert ROI.any() and not ROI.all()
plot_minx=recorte.all_xy[:,0].min()/1000-4;plot_maxx=recorte.all_xy[:,0].max()/1000+4
plot_miny=recorte.all_xy[:,1].min()/1000-4;plot_maxy=recorte.all_xy[:,1].max()/1000+4

def save(fig,name):
    map_names=('fig01_','fig04_','fig05_','fig06_','fig07_','fig10_','figS1_','figS3_','figS4_')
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
def fault_lines(ax,segments,color='#526b7b',alpha=.6,lw=.35):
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

def main():
    (OUTDATA/'recorte_utilizado.geojson').write_text(json.dumps(recorte.as_geojson(),ensure_ascii=False),encoding='utf-8')
    pd.DataFrame({'well_id':W.well_id,'population':W.population,'dentro_recorte':W.dentro_recorte}).to_csv(OUTDATA/'pocos_dentro_e_fora_recorte.csv',index=False)
    W.to_csv(OUTDATA/'pocos_folds_reconstruidos.csv',index=False)
    coq=pd.read_csv(DER/'controles_coqueiro.csv');mur=pd.read_csv(DER/'controles_muribeca.csv')
    g=np.load(DER/'gpr_duas_formacoes.npz'); dj=np.load(DER/'dijkstra_independente.npz')
    faults=read_polygon_shp(BASE/'raw/falha_embasamento2.shp')
    segments=[ring/1000 for item in faults for ring in item if len(ring)>=2]
    sources=dj['sources']; sx=(672500+(sources[:,1]+.5)*250)/1000; sy=(9031250-(sources[:,0]+.5)*250)/1000
    ctrl=pd.concat([coq,mur]).drop_duplicates(subset=['X','Y'])
    sdist=cKDTree(ctrl[['X','Y']].to_numpy()).query(np.c_[sx*1000,sy*1000])[0]/1000
    pd.DataFrame({'linha':sources[:,0],'coluna':sources[:,1],'x_utm_m':sx*1000,'y_utm_m':sy*1000,
                  'distancia_controle_mais_proximo_km':sdist}).to_csv(OUTDATA/'fontes_dijkstra_reproducao.csv',index=False)

    # 01. Study data and grid, avoiding a claimed geological outline.
    fig,ax=plt.subplots(figsize=(7.8,8.3),layout='constrained');fig.set_constrained_layout_pads(h_pad=.11,w_pad=.11)
    ax.set_facecolor('#f3f6f8');fault_lines(ax,segments,alpha=.7,lw=.55);scatter_wells(ax,size=14)
    mapaxis(ax,False);scale_north(ax)
    handles=[Line2D([0],[0],color='#526b7b',lw=.9,label='Contorno dos polígonos de falhas'),
             Line2D([0],[0],color=INK,lw=.9,label='Recorte cartográfico'),
             Line2D([0],[0],marker='o',color='none',markerfacecolor='#8c98a4',markeredgecolor='none',markersize=6,label=f"Secos sem indícios ({int(((W.Target==0)&W.dentro_recorte).sum())})"),
             Line2D([0],[0],marker='^',color='none',markerfacecolor=RED,markeredgecolor='white',markersize=7,label=f"Descobertas ({int(((W.Target==1)&W.dentro_recorte).sum())})")]
    ax.legend(handles=handles,loc='lower right',fontsize=8.5,framealpha=.96)
    ax.set_title('Poços e dados estruturais',loc='left',pad=10,fontweight='bold',color=INK)
    save(fig,'fig01_pocos_e_dominio')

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
    save(fig,'fig04_custos_dijkstra')

    # 04. Accessibility with source locations and controls.
    fig,ax=plt.subplots(figsize=(8,8.2),layout='constrained');mapaxis(ax)
    im=ax.imshow(dj['access'],origin='upper',extent=ext,cmap='inferno',interpolation='nearest',rasterized=True)
    ctrl_in=ctrl.loc[recorte.contains(ctrl.X.to_numpy(),ctrl.Y.to_numpy())]
    ax.scatter(ctrl_in.X/1000,ctrl_in.Y/1000,s=19,marker='o',facecolors='white',edgecolors='#1b3845',linewidths=.6,zorder=5,label='Controles geoquímicos no recorte')
    ax.scatter(sx[in_sources],sy[in_sources],s=54,marker='*',color='#ffe78a',edgecolors='#1a2530',linewidths=.5,zorder=6,label=f'Fontes no recorte ({int(in_sources.sum())} de 25)')
    fault_lines(ax,segments,color='white',alpha=.13,lw=.3);cbar(fig,im,ax,'Índice relativo de acessibilidade')
    ax.legend(loc='lower left',fontsize=8.2,framealpha=.92);ax.set_title('Acessibilidade e fontes selecionadas',loc='left',fontweight='bold',color=INK)
    save(fig,'fig05_acessibilidade_e_fontes')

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
    save(fig,'fig06_densidade_e_pesos')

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
    save(fig,'fig07_blocos_e_folds')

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


if __name__ == "__main__":
    main()
