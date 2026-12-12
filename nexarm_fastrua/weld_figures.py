"""Rebuild publication figures directly from the versioned experiment records."""
from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np

from .lab_data import read
from .weld_research import WORK,EVAL,STUDY,PILOT

FIG=WORK/'07_figures'
PALETTE=['#65778a','#0072b2','#d55e00','#00866b']


def build():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.75,'axes.labelsize':8,
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,
        'axes.axisbelow':True,'lines.linewidth':1.5,'legend.frameon':False,'legend.fontsize':7,
        'xtick.direction':'out','ytick.direction':'out','grid.color':'#dbe3e9','grid.linewidth':.48})
    d=read(STUDY)
    FIG.mkdir(parents=True,exist_ok=True)
    def save(fig,key):
        for ext in ['svg','pdf','png']:
            fig.savefig(FIG/(key+'.'+ext),dpi=600,bbox_inches='tight',pad_inches=.055)
        plt.close(fig)
    def format_axis(ax,title,x,y):
        ax.set_title(title,loc='left',fontweight='bold',fontsize=8.5)
        ax.set(xlabel=x,ylabel=y)
        ax.grid(axis='y')
        ax.yaxis.set_major_locator(MaxNLocator(5))
    fig,axs=plt.subplots(2,3,figsize=(7.25,4.35),layout='constrained')
    for k,(ax,row) in enumerate(zip(axs.flat,d['trajectories'])):
        xy=np.asarray(row['truth'])
        ax.plot(*xy[:61].T,color='#a6b3c1',label='Prefix')
        ax.plot(*xy[60:].T,color='#172938',lw=1.8,label='Human proxy')
        for j,m in enumerate(row['estimates']):
            ax.plot(*np.asarray(m['tail']).T,color=PALETTE[j],ls=['--','-.',':'][j],label=['Uniform','Retrieval','Retrieval + Aug'][j])
        ax.plot(1,0,'o',ms=3,color='#172938')
        format_axis(ax,f'({chr(97+k)})  {row["id"]}','Longitudinal / L','Transverse / L')
        ax.set_aspect('equal',adjustable='datalim')
    fig.legend(*axs.flat[0].get_legend_handles_labels(),ncol=5,loc='outside lower center')
    save(fig,'WLD-F01')
    fig,axes=plt.subplots(2,2,figsize=(7.25,4.4),layout='constrained')
    for i,ax in enumerate(axes.flat):
        vals=np.array(d['scores']['group_scores'])[:,:,i]
        for j,v in enumerate(vals):
            ax.plot(range(3),v,['o-','s-','^-'][j%3],lw=.85,ms=4,color=PALETTE[j%3],label=d['scores']['groups'][j])
        ax.plot(range(3),vals.mean(0),'D--',color='#162732',ms=4,label='Macro mean')
        ax.set_xticks(range(3),['Uniform','Retrieval','Retrieval + Aug'])
        ax.margins(x=.15)
        ax.set_ylim(bottom=0)
        format_axis(ax,'('+chr(97+i)+')  '+['Average displacement','Final displacement','Dynamic time warping','Speed profile error'][i],
                    '', ['ADE / L','FDE / L','DTW / (40 L)','MAE / L per step'][i])
    fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=4,loc='outside lower center')
    save(fig,'WLD-F02')
    fig,axes=plt.subplots(1,3,figsize=(7.25,2.48),layout='constrained')
    loss=d['pilot']['loss']
    axes[0].plot(range(1,len(loss)+1),loss,color='#b6c8da',lw=.6)
    axes[0].plot(range(10,len(loss)+1),np.convolve(loss,np.ones(10)/10,'valid'),color=PALETTE[1])
    format_axis(axes[0],'(a)  Pilot LoRA','Optimizer step','Token loss')
    groups=d['pilot']['groups']
    for j,legend in enumerate(['Base','LoRA']):
        axes[1].bar(np.arange(len(groups))+(j-.5)*.36,[r['correct'][j]/r['n']*100 for r in groups],width=.35,
                    color=PALETTE[j],label=legend)
    axes[1].set_xticks(range(len(groups)),[v['group']+'\n(n='+str(v['n'])+')' for v in groups])
    axes[1].set_ylim(0,100)
    axes[1].legend(loc='upper left',ncol=2,columnspacing=.8)
    format_axis(axes[1],'(b)  Held-out windows','','9-class accuracy (%)')
    for j,legend in enumerate(['PD','Damped']):
        for k,joint in enumerate(['diagonal','vertical','ring']):
            data=[r['rmse'][j] for r in d['transfer']['results'] if r['split']=='val' and r['joint']==joint]
            x=k+(j-.5)*.36
            axes[2].scatter(x+np.linspace(-.05,.05,len(data)),data,s=12,color=PALETTE[j],label=legend if k==0 else None)
            axes[2].hlines(np.mean(data),x-.135,x+.135,color=PALETTE[j],lw=2)
    axes[2].set_xticks(range(3),['Diag.','Vert.','Ring'])
    axes[2].set_ylim(0,axes[2].get_ylim()[1]*1.28)
    axes[2].legend(ncol=2,loc='upper left',columnspacing=.7,handletextpad=.15)
    format_axis(axes[2],'(c)  Simulation only','','Tracking RMSE (mm)')
    save(fig,'WLD-F03')
    with ZipFile(FIG/'WLD-FIGURES-v001.zip','w',ZIP_DEFLATED) as out:
        for path in [*sorted(FIG.glob('WLD-F0*')),EVAL/'WLD-EVAL-v001.csv',STUDY]:
            out.write(path,path.name)
        out.writestr('README.txt','WELD-001. L = image-plane displacement of the observed first 60% of each clip. '
                     'The last 40% are held out. Groups are video sources, not verified individuals. '
                     'Fig. 2 shows all three source groups; no inferential CI is claimed. '
                     'Fig. 3(a,b) is the separate exploratory 9-class LoRA, (c) is simulated PD vs damped control, '
                     '4 transferable test clips x 32 perturbations per joint, dots are clip means. No weld quality labels.')


if __name__=='__main__':
    build()
