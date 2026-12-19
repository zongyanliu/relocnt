"""Draft figure for the paired-reference benchmark."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
D=Path(__file__).resolve().parent
c=pd.read_table(D/'paired_benchmark/counts.tsv').query("panel=='paired' and element=='all' and tolerance==2").iloc[0]
b=pd.read_table(D/'paired_benchmark/bounds.tsv').query("element=='all'").set_index(['tolerance','linear_vs'])
dark='#142942'
teal='#02766c'
red='#ac4326'
gray='#4e6276'
line='#d6e0e7'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'text.color':dark,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig=plt.figure(figsize=(11,7.3))
fig.text(.052,.933,'Which comparisons survive a change of reference site?',fontsize=19,fontweight='bold')
fig.text(.052,.87,'A    Same sequences, same predictions, two reference sites',fontweight='bold',fontsize=13)
fig.text(.052,.828,'498 proteins    /    400 families    /    Hits within two residues of each reference',color=gray)
fig.text(.052,.761,'25.1%',fontsize=29,color=red,weight='bold')
fig.text(.052,.715,'125 of 498 proteins have',fontsize=11)
fig.text(.052,.683,'reference sites more than',fontsize=11)
fig.text(.052,.651,'four residues apart. No single',fontsize=11)
fig.text(.052,.619,'prediction can hit both.',fontsize=11)
fig.text(.409,.773,'Scoring changes after switching reference',size=11,weight='bold')
ax=fig.add_axes([.575,.588,.31,.157])
for i,(key,label) in enumerate([('linear','ESM-C linear'),('deep','ESM-C CNN–BiLSTM'),('DeepMaT','DeepMaT'),('TargetP','TargetP 2.0')]):
    y=3-i
    lost=c[key+'_lost']
    gain=c[key+'_gained']
    for left,v,col in [(0,lost,red),(lost,gain,teal)]:
        ax.barh(y,v,left=left,color=col,height=.72)
        ax.text(left+v*.5,y,str(v),ha='center',va='center',color='white',weight='bold',size=10)
    ax.text(-3,y,label,va='center',ha='right',fontsize=10)
    ax.text(lost+gain+3,y,f'{(lost+gain)/498:.1%}',va='center',fontsize=10)
ax.set(xticks=[],yticks=[],xlim=(0,100),ylim=(-.5,3.5))
fig.text(.574,.555,'■  Hit to miss',color=red,weight='bold',size=10)
fig.text(.731,.555,'■  Miss to hit',color=teal,weight='bold',size=10)
fig.add_artist(Line2D([.052,.945],[.519,.519],transform=fig.transFigure,color=line,lw=1))
fig.text(.052,.463,'B    Linear ESM-C minus each comparator across all supported site choices',size=13,weight='bold')
fig.text(.052,.419,'865 separate proteins    /    690 families    /    Each pair is scored against the same site on each protein',color=gray)
for j,(k,title) in enumerate([(2,'Within two residues'),(0,'Exact position')]):
    x=.261+.358*j
    fig.text(x,.363,title,weight='bold',size=11)
    ax=fig.add_axes([x,.167,.29,.17])
    ax.axvline(0,color=gray,lw=1)
    for i,(key,label) in enumerate([('deep','ESM-C CNN–BiLSTM'),('forced','DeepMaT constrained*'),('DeepMaT','DeepMaT'),('TargetP','TargetP 2.0')]):
        y=3-i
        r=b.loc[(k,key)]
        l,h=r.min_hits_difference,r.max_hits_difference
        color=teal if l>0 else red
        ax.plot([l,h],[y,y],lw=3,color=color,marker='o',ms=5)
        if j==0:ax.text(-53,y,label,ha='right',va='center',size=10)
        ax.text(l-6,y,f'{l:+d}',ha='right',va='center',size=9,color=color)
        ax.text(h+6,y,f'{h:+d}',ha='left',va='center',size=9,color=color)
    ax.set(xticks=[0,50,100,150],yticks=[],xlim=(-48,209),ylim=(-.5,3.5))
    ax.tick_params(colors=gray,length=0,labelsize=9)
    ax.grid(axis='x',color=line,lw=.7)
    ax.set_axisbelow(True)
fig.text(.052,.083,'Intervals in B are feasible differences in hit counts, not confidence intervals. Positive values favor the linear readout.'.replace(', not confidence intervals','. Sampling uncertainty is separate'),size=9.5,color=gray)
fig.text(.052,.046,'* Diagnostic decoding of DeepMaT model0 with a mandatory site. Native missing positions count as misses.',size=9.5,color=gray)
for ext in ['pdf','png']:fig.savefig(D/('reference_figure.'+ext),dpi=125)
