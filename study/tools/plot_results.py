"""Regenerate public SVG figures from the frozen aggregate CSV evidence."""
from pathlib import Path
import csv
R=Path(__file__).resolve().parents[2];F=R/'study/figures';F.mkdir(parents=True,exist_ok=True)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
with (R/'study/results/test_metrics.csv').open(encoding='utf-8-sig') as f:
 d={(int(r['seed']),r['strategy'],r['training_style'],r['test_style']):(float(r['cer'])*100,float(r['wer'])*100) for r in csv.DictReader(f)}
with (R/'study/results/development_two_seeds.csv').open(encoding='utf-8-sig') as f:
 devrows=list(csv.DictReader(f))
def pair(method,training,style,seed):
 method=method.replace('sharedfocus_','focus_')
 row=next(r for r in devrows if r['strategy']==method and r['training_composition']==training and r['evaluation_style']==style and int(r['seed'])==seed)
 return float(row['cer_percent']),float(row['wer_percent'])
methods=['original_direct','original_transfer','sharedfocus_direct','sharedfocus_transfer'];trains=['naturalistic','constrained','mixed'];styles=['naturalistic','constrained']
names=['Original tokenizer\nDirect Uneme fine-tuning','Original tokenizer\nYoruba 200h → Uneme','Shared FOCUS\nDirect Uneme fine-tuning','Shared FOCUS\nYoruba 200h → Uneme'];colors=['#0072B2','#D55E00','#009E73','#CC79A7']
fig=plt.figure(figsize=(7.2,4.9));gs=fig.add_gridspec(1,3,width_ratios=[1.7,1.35,1.35],wspace=.10)
la=fig.add_subplot(gs[0]);la.set_xlim(0,1);la.set_ylim(11.5,-.5);la.axis('off')
la.text(.01,1.08,'Tokenizer /\nadaptation',transform=la.transAxes,weight='bold',fontsize=9.5)
la.text(.81,1.08,'Uneme\naudio',transform=la.transAxes,ha='center',weight='bold',fontsize=9.5)
for i,name in enumerate(names):
 la.text(.01,3*i+1,name,fontsize=9,va='center')
 for j,lab in enumerate(['Nat.','Constr.','Mixed']):la.text(.81,3*i+j,lab,ha='center',va='center',fontsize=9.5)
axs=[]
for m,(title,lo,hi) in enumerate([('CER (%)',25,60),('WER (%)',70,105)]):
 ax=fig.add_subplot(gs[m+1]);axs.append(ax)
 vals=np.array([[d[seed,method,t,st][m] for st in styles for seed in [42,43]] for method in methods for t in trains])
 im=ax.imshow(vals,aspect='auto',cmap='YlOrRd',vmin=lo,vmax=hi)
 ax.set_xticks(range(4),['Nat.\n42','Nat.\n43','Constr.\n42','Constr.\n43'],fontsize=9.5);ax.xaxis.tick_top();ax.tick_params(length=0,pad=5);ax.set_yticks([]);ax.set_title(title,fontsize=11,weight='bold',pad=42)
 for y in range(12):
  for x in range(4):
   best=vals[y,x]==vals[:,x].min()
   ax.text(x,y,f'{vals[y,x]:.2f}',ha='center',va='center',fontsize=9.5,weight='bold' if best else 'normal',color='white' if vals[y,x]>lo+.62*(hi-lo) else '#111111')
   if best:ax.add_patch(Rectangle((x-.48,y-.48),.96,.96,fill=False,lw=1.2,color='#111111'))
 ax.axvline(1.5,color='white',lw=2)
 for y in [2.5,5.5,8.5]:ax.axhline(y,color='white',lw=2)
 for sp in ax.spines.values():sp.set_visible(False)
 ax._cb=(im,lo,hi)
fig.subplots_adjust(left=.01,right=.98,top=.80,bottom=.18)
for ax in axs:
 im,lo,hi=ax._cb;pos=ax.get_position();cax=fig.add_axes([pos.x0,.14,pos.width,.012]);cb=fig.colorbar(im,cax=cax,orientation='horizontal');cb.set_ticks([lo,hi]);cb.ax.tick_params(labelsize=8.5);cb.ax.get_xticklabels()[0].set_ha('left');cb.ax.get_xticklabels()[-1].set_ha('right')
fig.text(.5,.035,'Seed 42: primary · Seed 43: replication · Lower is better\nNat. = naturalistic; Constr. = constrained. Colors differ by metric; bold outlines mark column minima.',ha='center',fontsize=8.7)
for ext in ['svg']:fig.savefig(F/f'style_stratified_test_matrix.{ext}',dpi=220)
plt.close(fig)
fig=plt.figure(figsize=(7.2,3.8));gs=fig.add_gridspec(1,3,width_ratios=[1.55,1,1],wspace=.14)
la=fig.add_subplot(gs[0]);la.set_xlim(0,1);la.set_ylim(3.55,-.55);la.axis('off')
for i,name in enumerate(names):la.text(.01,i,name,fontsize=9.5,va='center')
plotrows=[]
for j,st in enumerate(styles):
 ax=fig.add_subplot(gs[j+1]);ax.set_ylim(3.55,-.55);ax.set_xlim(-.8,5.7 if j==0 else 12.5);ax.axvline(0,color='#555555',lw=.9)
 for i,method in enumerate(methods):
  devkey=method.replace('sharedfocus','focus')
  for seed,offset,marker in [(42,-.14,'o'),(43,.14,'^')]:
   test=d[seed,method,'mixed',st][0];dev=pair(devkey,'Mixed',st.title(),seed)[0];gap=test-dev;y=i+offset
   ax.scatter(gap,y,marker=marker,s=34,color=colors[i],edgecolor='white',linewidth=.35,zorder=3)
   ax.annotate(f'{gap:+.2f}',(gap,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=9.2)
   plotrows.append(dict(strategy=method,training_style='mixed',test_style=st,seed=seed,development_cer=dev,test_cer=test,gap_pp=gap))
 ax.set_title(st.title()+'\nevaluation',fontsize=10.5,weight='bold');ax.set_yticks([]);ax.set_xlabel('Test − dev CER (pp)',fontsize=9.5);ax.tick_params(axis='x',labelsize=9);ax.grid(axis='x',color='#dddddd',lw=.6);ax.set_axisbelow(True);ax.spines[['top','right','left']].set_visible(False)
fig.subplots_adjust(left=.015,right=.98,top=.82,bottom=.27)
fig.legend(handles=[Line2D([],[],marker='o',color='#333333',linestyle='none',label='42: primary'),Line2D([],[],marker='^',color='#333333',linestyle='none',label='43: replication')],loc='lower center',bbox_to_anchor=(.55,.045),ncol=2,frameon=False,fontsize=10)
fig.text(.5,.01,'Mixed Uneme training · Different recordings across partitions · Positive = higher test CER',ha='center',fontsize=9)
for ext in ['svg']:fig.savefig(F/f'development_test_stability.{ext}',dpi=220)
plt.close(fig)
