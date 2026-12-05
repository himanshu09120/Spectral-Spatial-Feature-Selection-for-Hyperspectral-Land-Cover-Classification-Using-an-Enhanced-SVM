"""Build original figures and a machine-readable evidence digest for submission."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.io import loadmat
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/feedback_2026-12-04'
FIG=ROOT/'report/figures/final'
FIG.mkdir(parents=True,exist_ok=True)
NAMES=['Corn','Cotton','Sesame','Broad-leaf soybean','Narrow-leaf soybean','Rice','Water','Roads / houses','Mixed weed']
SEEDS=[7,19,42,73,101]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
TEAL='#146b71'; GOLD='#bb7018'; BLUE='#244b89'

def save(fig,name):
    fig.savefig(FIG/name,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def build():
    audit=json.loads((OUT/'audit.json').read_text())
    assert audit['status']=='PASS' and audit['completed_evaluations']==35
    baseline=pd.read_csv(ROOT/'results/spatial_block_2026-11-05/comparison.csv')
    fresh=pd.read_csv(OUT/'per_seed.csv')
    summary=pd.read_csv(OUT/'summary.csv')
    curves=[]
    for seed in SEEDS:
        for method in ['selected','selected_spatial']:
            for row in json.loads((OUT/'spatial_block'/f'seed_{seed}'/f'threshold_{method}_curve.json').read_text()):
                curves.append(dict(seed=seed,method=method,**{k:row[k] for k in ['threshold','band_count','feature_count','validation_macro_f1']}))
    curves=pd.DataFrame(curves)
    curves.to_csv(OUT/'threshold_curves.csv',index=False)
    grouped=curves.groupby(['method','threshold']).agg(f1=('validation_macro_f1','mean'),sd=('validation_macro_f1','std'),bands=('band_count','mean'),band_min=('band_count','min'),band_max=('band_count','max')).reset_index()
    grouped.to_csv(OUT/'threshold_summary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
    thresholds=sorted(curves.threshold.unique())
    for method,label,color in [('selected','Selected bands',GOLD),('selected_spatial','Selected bands + spatial',TEAL)]:
        g=grouped[grouped.method==method]
        axes[0].errorbar(range(len(g)),100*g.f1,yerr=100*g.sd,label=label,marker='o',capsize=3,color=color)
    axes[0].set(xticks=range(len(thresholds)),xticklabels=[str(t) for t in thresholds],xlabel='Absolute-correlation threshold',ylabel='Validation macro-F1 (%)',ylim=(40,100))
    axes[0].legend(fontsize=8,loc='lower right')
    g=grouped[grouped.method=='selected']
    axes[1].plot(range(len(g)),g.bands,'o-',color=BLUE)
    for i,row in enumerate(g.itertuples()): axes[1].annotate(f'{row.band_min}-{row.band_max}' if row.band_min!=row.band_max else str(row.band_min),(i,row.bands),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
    axes[1].set(xticks=range(len(thresholds)),xticklabels=[str(t) for t in thresholds],xlabel='Absolute-correlation threshold',ylabel='Retained bands (mean)',ylim=(0,max(g.bands)*1.25))
    save(fig,'threshold_sweep.png')
    fig,ax=plt.subplots(figsize=(8.5,3),layout='constrained')
    b=baseline[baseline.method!='E0']
    x=np.arange(len(b))
    ax.bar(x-.18,100*b.macro_f1_mean_pixel,.36,label='Random pixels',color=GOLD,yerr=100*b.macro_f1_std_pixel,capsize=3)
    ax.bar(x+.18,100*b.macro_f1_mean_spatial,.36,label='Buffered blocks',color=TEAL,yerr=100*b.macro_f1_std_spatial,capsize=3)
    ax.set(xticks=x,xticklabels=['All bands','PCA','MNF','Selected','FRSS-SVM','Spatial RF'],ylabel='Test macro-F1 (%)',ylim=(0,104))
    ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1.02),fontsize=9,frameon=False)
    save(fig,'protocol_comparison.png')
    fig,ax=plt.subplots(figsize=(7.8,3.1),layout='constrained')
    mnf_deltas=[]
    for i,protocol in enumerate(['pixel','spatial_block']):
        for j,method in enumerate(['mnf20','mnf20_spatial']):
            s=summary[(summary.protocol==protocol)&(summary.method==method)].iloc[0]
            ax.bar(i+(j-.5)*.32,100*s.macro_f1_mean,.32,yerr=100*s.macro_f1_sd,capsize=4,color=[GOLD,TEAL][j],label=['MNF-20','MNF-20 + spatial'][j] if i==0 else None)
            ax.text(i+(j-.5)*.32,100*s.macro_f1_mean+4.5,f'{100*s.macro_f1_mean:.2f}',ha='center',fontsize=10)
        pivot=fresh[fresh.protocol==protocol].pivot(index='seed',columns='method',values='macro_f1')
        delta=100*(pivot.mnf20_spatial-pivot.mnf20)
        mnf_deltas.append(dict(protocol=protocol,mean=float(delta.mean()),sd=float(delta.std(ddof=1))))
    ax.set(xticks=[0,1],xticklabels=['Random pixels','Buffered blocks'],ylabel='Test macro-F1 (%)',ylim=(0,108))
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,frameon=False)
    save(fig,'mnf_spatial.png')
    y=loadmat(ROOT/'data/raw/WHU_Hi_LongKou_gt.mat')['WHU_Hi_LongKou_gt']
    fig,axes=plt.subplots(1,3,figsize=(8.7,3.8),layout='constrained')
    gtcolors=['#eeeeee']+[plt.get_cmap('tab10')(i) for i in range(9)]
    gtimage=axes[0].imshow(y,cmap=ListedColormap(gtcolors),vmin=-.5,vmax=9.5,interpolation='nearest'); axes[0].set_title('Ground-truth class ID')
    colorbar=fig.colorbar(gtimage,ax=axes[0],ticks=np.arange(1,10),fraction=.045,pad=.02)
    colorbar.ax.tick_params(labelsize=8)
    for ax,protocol,title in zip(axes[1:],['spatial_block','row_holdout'],['Buffered blocks','Top/bottom holdout']):
        splits=np.load(OUT/protocol/'seed_7/split.npz')
        region=np.zeros(y.shape,np.uint8)
        for i,key in enumerate(['train_pool','validation','test'],1): region.ravel()[splits[key]]=i
        ax.imshow(region,cmap=ListedColormap(['#eeeeee',TEAL,GOLD,BLUE]),vmin=0,vmax=3,interpolation='nearest');ax.set_title(title)
    for ax in axes: ax.set_xticks([]);ax.set_yticks([])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=TEAL,label='Training pool'),Patch(color=GOLD,label='Validation'),Patch(color=BLUE,label='Test'),Patch(color='#eeeeee',label='Excluded / background')],loc='outside lower center',ncol=4,fontsize=8)
    save(fig,'split_maps.png')
    cms=[np.array(json.loads((ROOT/'report/evidence/pixel'/f'seed_{s}'/'E5.json').read_text())['confusion_matrix']) for s in SEEDS]
    cm=sum(cms)
    classdetails=[]
    for j in [4,8]:
        tp=int(cm[j,j]);fp=int(cm[:,j].sum()-tp)
        classdetails.append(dict(class_id=j+1,name=NAMES[j],tp=tp,fp=fp,broad_leaf_fp=int(cm[3,j]),broad_leaf_fp_share=float(cm[3,j]/fp)))
    fig,ax=plt.subplots(figsize=(6.8,4.4),layout='constrained')
    norm=100*cm/cm.sum(axis=1,keepdims=True)
    im=ax.imshow(norm,cmap='Blues',vmin=0,vmax=100)
    for r in range(9):
        for c in range(9):
            if norm[r,c]>=.5:ax.text(c,r,f'{norm[r,c]:.1f}',ha='center',va='center',fontsize=8,color='white' if norm[r,c]>50 else 'black')
    short=['Corn','Cotton','Sesame','Broad soybean','Narrow soybean','Rice','Water','Roads/houses','Mixed weed']
    ax.set(xticks=range(9),yticks=range(9),xticklabels=short,yticklabels=short,xlabel='Predicted class',ylabel='True class')
    plt.setp(ax.get_xticklabels(),rotation=40,ha='right')
    fig.colorbar(im,ax=ax,label='Percentage of true-class evaluations')
    save(fig,'pooled_confusion.png')
    rowstats=[]
    for seed in SEEDS:
        p=np.load(OUT/'row_holdout'/f'seed_{seed}'/'selected_spatial_095_predictions.npz')
        rowstats.append(dict(seed=seed,macro_f1_six=float(f1_score(p['truth'],p['prediction'],labels=np.unique(p['truth']),average='macro',zero_division=0)),test_count=len(p['truth'])))
    perclass=pd.read_csv(ROOT/'report/evidence/per_class_summary.csv')
    perclass=perclass[perclass.method=='E5']
    digest=dict(baseline=baseline.to_dict('records'),summary=summary.to_dict('records'),threshold_summary=grouped.to_dict('records'),
        selected_thresholds=fresh[fresh.method.str.startswith('threshold')][['seed','method','selected_threshold','band_count','macro_f1']].to_dict('records'),
        mnf_deltas=mnf_deltas,row_six_class=rowstats,row_six_mean=float(np.mean([r['macro_f1_six'] for r in rowstats])),
        row_six_sd=float(np.std([r['macro_f1_six'] for r in rowstats],ddof=1)),class_errors=classdetails,
        per_class_pixel=perclass.to_dict('records'),row_coverage=json.loads((OUT/'row_holdout/seed_7/coverage.json').read_text()))
    (OUT/'submission_data.json').write_text(json.dumps(digest,indent=2,allow_nan=False),encoding='utf-8')
    return digest

if __name__=='__main__':build()
