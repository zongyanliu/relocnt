"""Exploratory comparison on fixed X1b rows."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from paired import *
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#162942','axes.labelcolor':'#253754'})
blue='#006d77'
slate='#546e88'
grey='#dae4ed'
orange='#bf4b27'
dark='#152941'
fig=plt.figure(figsize=(12,7.15),facecolor='white')
fig.text(.035,.942,'Recovering observed N termini in organelle-associated proteins',size=19,weight='bold')
fig.text(.035,.898,'X1b   /   One prediction per protein for the linear model. A hit falls within two residues of the observed start.',color=slate,size=11.5)
d=read(OUT/'evidence.tsv').query("panel=='X1b' and tol==2")
a=read(OUT/'observations.tsv').query("panel=='X1b'")
for j,(el,h) in enumerate([('cTP','Plastid'),('mTP','Mitochondrial')]):
    x=.246+j*.379
    y=.54
    sub=a[a.element==el]
    c=d[d.el==el]
    ax=fig.add_axes([x,y,.259,.253])
    ax.text(0,1.11,f'{h} proteins    n = {len(sub)}',fontsize=12,weight='bold',transform=ax.transAxes)
    for i,(m,l) in enumerate([('linear15','Linear, 15 positions'),('nonlinear','CNN–BiLSTM, site only'),('X1','X1, multitask'),('linear1','Linear, 1 position'),('forced','DeepMaT, constrained*'),('DeepMaT','DeepMaT, native'),('TargetP','TargetP 2.0')]):
        p=100*(sub[m].sub(sub.ref).abs()<=2).mean()
        col=blue if m=='linear15' else orange if m=='forced' else slate
        ax.barh(6-i,p,height=.59,color=col)
        ax.text(p+1,6-i,f'{p:.1f}%',ha='left',va='center',color=col,fontsize=10,weight='bold' if m=='linear15' else 'normal')
        if not j:ax.text(-3,6-i,l,ha='right',va='center',weight='bold' if i==0 else 'normal')
    ax.set(xlim=(0,100),ylim=(-.45,6.45),yticks=[],xticks=[0,25,50,75,100])
    ax.grid(axis='x',color=grey,lw=.75)
    ax.tick_params(colors=slate,length=0,labelsize=9)
    ax.set_axisbelow(True)
    ax=fig.add_axes([x,.181,.259,.188])
    ax.axvline(0,color=dark,lw=1.1)
    for i,(test,l) in enumerate([('all','All proteins'),('emitted','Native site reported'),('dual30','Low sequence similarity'),('mostPSM','Most-supported start'),('direct','Excluding RBH-only labels')]):
        r=c[(c.subset==test)&(c.vs=='forced')].iloc[0]
        q=100*r.delta
        ax.plot([100*r.lo,100*r.hi],[4-i]*2,lw=2,color=blue)
        ax.scatter([q],[4-i],s=37,edgecolor='white',color=blue,zorder=3)
        ax.text(17.5,4-i,f'{q:+.1f}   ({r.n})',va='center',ha='left',fontsize=9,color=dark)
        if not j:ax.text(-5.9,4-i,l,ha='right',va='center')
    ax.set(xlim=(-5,17),ylim=(-.5,4.5),yticks=[],xticks=[-5,0,5,10,15])
    ax.tick_params(colors=slate,length=0,labelsize=9)
    ax.grid(axis='x',color=grey,lw=.75)
    ax.set_axisbelow(True)
fig.text(.035,.818,'A   Hit rate',weight='bold',size=12)
fig.text(.035,.421,'B   Linear model minus constrained DeepMaT*',weight='bold',size=12)
fig.text(.476,.421,'Percentage points, paired 95% family bootstrap intervals. Sample counts in parentheses.',size=9.2,color=slate)
fig.add_artist(Line2D([.035,.965],[.475,.475],transform=fig.transFigure,color=grey,lw=1))
fig.text(.035,.087,'* Constrained DeepMaT is a diagnostic re-decoding of model0 with a mandatory site at residues 2–200 or up to the sequence end.',size=9.6,color=slate)
fig.text(.035,.053,'Native missing sites count as misses. Subsets overlap. RBH denotes reciprocal best hit. All comparisons are exploratory.',size=9.6,color=slate)
for fmt in ['pdf','png']:fig.savefig(OUT/('evidence.'+fmt),dpi=130)
