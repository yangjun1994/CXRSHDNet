import os, argparse, logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
logging.getLogger('fontTools').setLevel(logging.ERROR)

from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, roc_auc_score, roc_curve,
)

from mydataset import asdDatasetCached
from model.net import ResNet, build_model
from data_utils import make_transforms, make_extra_loaders
from ckpt import resume_model, MultiLabelFocalLoss


PHENO = ['No target SHD', 'CHD', 'VHD']
LESIONS = ['ASD', 'VSD', 'PDA', 'TOF', 'MS', 'PS', 'AS']
C_INT, C_EXT, C_NEG, C_POS, C_REF = '#1f77b4', '#ff7f0e', '#4d4d4d', '#d62728', '#9e9e9e'


def setup_style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
        'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white'
    })


def idx(x):
    x = np.asarray(x)
    if x.ndim == 1: return x.astype(int)
    if x.ndim == 2 and x.shape[1] == 1: return x[:, 0].astype(int)
    return np.argmax(x, axis=1).astype(int)


def div(a, b): return np.nan if b == 0 else a / b


def ci(vals):
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    return (np.nan, np.nan) if len(vals) == 0 else tuple(np.percentile(vals, [2.5, 97.5]))


def wilson(k, n):
    if n <= 0: return np.nan, np.nan
    z, p = 1.95996398454, k / n
    den = 1 + z*z/n
    ctr = (p + z*z/(2*n)) / den
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return max(0, ctr-half), min(1, ctr+half)


def binary_metrics(y, s, thr, nboot=1000, seed=42):
    y, s = np.asarray(y, int), np.asarray(s, float)
    p = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    out = dict(
        n=len(y), positive_n=int(y.sum()), auc=roc_auc_score(y, s),
        accuracy=div(tp+tn, len(y)), sensitivity=div(tp, tp+fn),
        specificity=div(tn, tn+fp), ppv=div(tp, tp+fp), npv=div(tn, tn+fn),
        f1=f1_score(y, p, zero_division=0), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)
    )
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in ['auc','accuracy','sensitivity','specificity','ppv','npv','f1']}
    for _ in range(nboot):
        ii = rng.choice(len(y), len(y), replace=True)
        yt, st = y[ii], s[ii]
        pt = (st >= thr).astype(int)
        tn_, fp_, fn_, tp_ = confusion_matrix(yt, pt, labels=[0, 1]).ravel()
        if len(np.unique(yt)) == 2: boot['auc'].append(roc_auc_score(yt, st))
        boot['accuracy'].append(div(tp_+tn_, len(yt)))
        boot['sensitivity'].append(div(tp_, tp_+fn_))
        boot['specificity'].append(div(tn_, tn_+fp_))
        boot['ppv'].append(div(tp_, tp_+fp_))
        boot['npv'].append(div(tn_, tn_+fn_))
        boot['f1'].append(f1_score(yt, pt, zero_division=0))
    for k, v in boot.items():
        lo, hi = ci(v); out[f'{k}_lo'], out[f'{k}_hi'] = lo, hi
    return out


def multilabel_auc(y, s, names, nboot=1000, seed=42):
    y, s = np.asarray(y, int), np.asarray(s, float)
    if y.shape != s.shape or y.shape[1] != len(names):
        raise ValueError(f'multilabel mismatch: y={y.shape}, s={s.shape}, names={len(names)}')
    rows = []
    rng = np.random.default_rng(seed)
    boot = {j: [] for j in range(len(names))}
    for j, name in enumerate(names):
        a = roc_auc_score(y[:, j], s[:, j]) if len(np.unique(y[:, j])) == 2 else np.nan
        rows.append(dict(class_name=name, auc=a, positive_n=int(y[:, j].sum())))
    for _ in range(nboot):
        ii = rng.choice(len(y), len(y), replace=True)
        for j in range(len(names)):
            if len(np.unique(y[ii, j])) == 2:
                boot[j].append(roc_auc_score(y[ii, j], s[ii, j]))
    for j, r in enumerate(rows):
        r['auc_lo'], r['auc_hi'] = ci(boot[j])
    return pd.DataFrame(rows)


def savefig(fig, out, stem):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, stem + '.png'), dpi=600, bbox_inches='tight')
    fig.savefig(os.path.join(out, stem + '.pdf'), bbox_inches='tight')
    plt.close(fig)


def clean(ax, grid=False):
    ax.spines[['top', 'right']].set_visible(False)
    if grid:
        ax.grid(axis='y', ls='--', lw=.6, color='#d9d9d9')
        ax.set_axisbelow(True)


def audit_age(df, name):
    cols = [c for c in df.columns if str(c).strip().lower() in {'age','年龄'}]
    if not cols: return
    age = pd.to_numeric(df[cols[0]].astype(str).str.extract(r'(-?\d+(?:\.\d+)?)', expand=False), errors='coerce')



def dedup(df, name, out):
    x = df.copy().reset_index(drop=True)
    h = '医院/中心'
    if h not in x:
        if name.lower().startswith('inter'): x[h] = 'INTERNAL_SINGLE_CENTER'
        else: raise ValueError(f'{name}: missing {h}')
    if 'imageid' not in x: raise ValueError(f'{name}: missing imageid')
    x['imageid'], x[h] = x['imageid'].astype('string').str.strip(), x[h].astype('string').str.strip()
    labs = [f'label{i}' for i in range(8)]
    miss = [c for c in labs if c not in x]
    if miss: raise ValueError(f'{name}: missing {miss}')
    L = x[labs].apply(pd.to_numeric, errors='coerce').fillna(0)
    bad = x['imageid'].isna() | x['imageid'].eq('').fillna(False)
    bad |= x['imageid'].isin(x.groupby('imageid')[h].nunique().loc[lambda z: z > 1].index)
    conflicts = set()
    for c in labs:
        z = L[c].groupby(x['imageid']).nunique(dropna=False)
        conflicts.update(z[z > 1].index)
    bad |= x['imageid'].isin(conflicts) | x.duplicated([h, 'imageid'], keep='first')
    x.loc[bad].to_csv(os.path.join(out, f'{name.lower()}_excluded_duplicate_ids.csv'), index=False)
    x = x.loc[~bad].reset_index(drop=True)
    print(f'[DEDUP] {name}: kept {len(x)}')
    return x


@torch.no_grad()
def infer(model, loader, loss_main, loss_aux, device, amp=False, segment=False):
    model.eval().to(device)
    PM, YM, PC, YC, PA, YA, IDS = [], [], [], [], [], [], []
    loss_sum = n = 0
    for x, _, _, ya, yc, ym, ids_, _ in loader:
        IDS.extend(map(str, ids_))
        x, ya, yc, ym = x.to(device).float(), ya.to(device).float(), yc.to(device).float(), ym.to(device).long()
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == 'cuda'):
            heads = model(x, return_seg=segment, detach_hier=False)[0][1]
            pm, pc, pa = heads[:3]
            target = ym.squeeze(1) if ym.ndim == 2 and ym.shape[1] == 1 else ym
            if target.ndim == 2: target = target.argmax(1)
            loss = loss_main(pm, target.long()) + .1*loss_aux(pc, yc).mean() + .1*loss_aux(pa, ya).mean()
        b = x.size(0); loss_sum += loss.item()*b; n += b
        PM.append(torch.softmax(pm.float(),1).cpu().numpy()); YM.append(ym.cpu().numpy())
        PC.append(torch.sigmoid(pc).cpu().numpy()); YC.append(yc.cpu().numpy())
        PA.append(torch.sigmoid(pa).cpu().numpy()); YA.append(ya.cpu().numpy())
    cat = lambda z: np.concatenate(z)
    return loss_sum/max(n,1), cat(PM),cat(YM),cat(PC),cat(YC),cat(PA),cat(YA),IDS


def align(df, loader, ids):
    expected = [str(r[0]) for r in loader.dataset.data_info]
    if ids != expected: raise ValueError('Inference order differs from dataset order; use shuffle=False')
    meta = df.copy().reset_index(drop=True); meta['imageid'] = meta['imageid'].astype('string')
    p = pd.DataFrame({'imageid': pd.Series(ids, dtype='string'), '_i': np.arange(len(ids))})
    p['_occ'] = p.groupby('imageid').cumcount(); meta['_occ'] = meta.groupby('imageid').cumcount()
    z = p.merge(meta, on=['imageid','_occ'], how='left', validate='one_to_one')
    return z.sort_values('_i').drop(columns=['_i','_occ']).reset_index(drop=True)


def evaluate(name, model, loader, df, loss_main, loss_aux, device, cfg):
    loss, pm, ym, pc, yc, pa, ya, ids = infer(model, loader, loss_main, loss_aux, device, cfg.amp, cfg.segment)
    r = dict(name=name, loss=loss, aligned_df=align(df, loader, ids),
             pred_main=pm, lab_main=ym, pred_cls=pc, lab_cls=yc, pred_all=pa, lab_all=ya,
             main_threshold=cfg.main_threshold)
    r['main_metrics'] = binary_metrics(idx(ym), pm[:,1], cfg.main_threshold, cfg.n_bootstraps, cfg.seed)
    r['phenotype_table'] = multilabel_auc(yc, pc, PHENO, cfg.n_bootstraps, cfg.seed)
    r['lesion_table'] = multilabel_auc(ya[:,1:8], pa[:,1:8], LESIONS, cfg.n_bootstraps, cfg.seed)
    if cfg.save_pred:
        z = r['aligned_df'].copy(); z['main_score'] = pm[:,1]; z['main_pred'] = (pm[:,1]>=cfg.main_threshold).astype(int)
        z.to_csv(os.path.join(cfg.out_dir, f'{name.lower()}_pred.csv'), index=False)
    print(f'[{name}] loss={loss:.4f}')
    return r


# ---------------- Plots: one file per panel ----------------

def plot_roc(a, b, out):
    fig, ax = plt.subplots(figsize=(5,4.6))
    for label, c, r in [('Prospective internal',C_INT,a), ('Multicenter external',C_EXT,b)]:
        y, s, m = idx(r['lab_main']), r['pred_main'][:,1], r['main_metrics']
        fpr,tpr,_ = roc_curve(y,s)
        ax.plot(fpr,tpr,lw=2,color=c,label=f"{label}: AUC={m['auc']:.3f} ({m['auc_lo']:.3f}-{m['auc_hi']:.3f})")
    ax.plot([0,1],[0,1],'--',lw=1,color=C_REF); ax.set(xlabel='1 - Specificity',ylabel='Sensitivity',xlim=(0,1),ylim=(0,1))
    ax.legend(frameon=False,loc='lower right'); clean(ax); savefig(fig,out,'Fig2a_ROC')


def plot_pr(a, b, out):
    fig, ax = plt.subplots(figsize=(5,4.6))
    for label,c,r in [('Prospective internal',C_INT,a),('Multicenter external',C_EXT,b)]:
        y,s = idx(r['lab_main']), r['pred_main'][:,1]; p,rec,_ = precision_recall_curve(y,s)
        ax.plot(rec,p,lw=2,color=c,label=f'{label}: AP={average_precision_score(y,s):.3f}')
    ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1)); ax.legend(frameon=False,loc='upper right'); clean(ax)
    savefig(fig,out,'Fig2b_precision_recall')


def plot_cm(r, title, out, stem):
    y,s = idx(r['lab_main']), r['pred_main'][:,1]; p = (s>=r['main_threshold']).astype(int)
    cm = confusion_matrix(y,p,labels=[0,1]); z = cm/cm.sum(1,keepdims=True)
    fig,ax=plt.subplots(figsize=(4.5,4.1)); im=ax.imshow(z,cmap='Blues',vmin=0,vmax=1)
    ax.set_xticks([0,1],['Screen-negative','Screen-positive']); ax.set_yticks([0,1],['No target SHD','Target SHD'])
    ax.set(xlabel='Model classification',ylabel='Reference standard',title=f'{title}\nLocked threshold = {r["main_threshold"]:.3f}')
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f'{cm[i,j]:,}\n{z[i,j]*100:.1f}%',ha='center',va='center',fontsize=10,
                    color='white' if z[i,j]>.55 else 'black',fontweight='bold' if i==j else 'normal')
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.colorbar(im,ax=ax,fraction=.046,pad=.04); savefig(fig,out,stem)


def plot_burden(a,b,out):
    rows=[]
    for label,r in [('Internal',a),('External',b)]:
        m=r['main_metrics']; n,tp,fp=m['n'],m['tp'],m['fp']; rows.append((label,tp/n*1000,fp/n*1000,n/tp,(tp+fp)/tp))
    x=np.arange(2); tp=np.array([r[1] for r in rows]); fp=np.array([r[2] for r in rows])
    fig,ax=plt.subplots(figsize=(5.6,4.8)); ax.bar(x,tp,color=C_INT,edgecolor='none',label='True-positive detections')
    ax.bar(x,fp,bottom=tp,color=C_EXT,edgecolor='none',label='False-positive screen results')
    for i,r in enumerate(rows):
        total=r[1]+r[2]; ax.text(i,total+5,f'{total:.0f}/1,000\nNNS={r[3]:.1f}; screen-positive/TP={r[4]:.2f}',ha='center',va='bottom',fontsize=8.5)
    ax.set_xticks(x,[r[0] for r in rows]); ax.set_ylabel('Screen-positive results per 1,000 screened'); ax.set_ylim(0,max(tp+fp)+40)
    ax.legend(frameon=False,loc='upper left'); clean(ax,True); savefig(fig,out,'Fig2d_screening_burden')


def risk_df(r, cohort):
    y,s=idx(r['lab_main']),r['pred_main'][:,1]; total=y.sum(); rows=[]
    for name,lo,hi in [('Low',0,.2),('Intermediate',.2,.8),('High',.8,1.000001)]:
        m=(s>=lo)&(s<hi); n=int(m.sum()); k=int(y[m].sum()); l,u=wilson(k,n)
        rows.append(dict(cohort=cohort,group=name,n=n,shd_cases=k,population_share=n/len(y),case_capture=k/total,prevalence=k/n,ci_lo=l,ci_hi=u))
    return pd.DataFrame(rows)


def plot_risk_share(df,title,out,stem):
    x=np.arange(3); w=.36; pop=df.population_share.to_numpy()*100; cap=df.case_capture.to_numpy()*100
    fig,ax=plt.subplots(figsize=(5.2,4.7)); b1=ax.bar(x-w/2,pop,w,color=C_INT,edgecolor='none',label='Population share'); b2=ax.bar(x+w/2,cap,w,color=C_EXT,edgecolor='none',label='SHD cases captured')
    for bars in (b1,b2):
        for b in bars: ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.1,f'{b.get_height():.1f}%',ha='center',fontsize=8)
    ax.set_xticks(x,['Low\n<0.20','Intermediate\n0.20-<0.80','High\n>=0.80']); ax.set_ylabel('Percentage (%)'); ax.set_ylim(0,100); ax.set_title(title); ax.legend(frameon=False)
    clean(ax,True); savefig(fig,out,stem)


def plot_risk_prev(di,de,out):
    x=np.arange(3); fig,ax=plt.subplots(figsize=(5.8,4.6))
    for off,label,c,d in [(-.1,'Internal',C_INT,di),(.1,'External',C_EXT,de)]:
        y=d.prevalence.to_numpy()*100; lo=d.ci_lo.to_numpy()*100; hi=d.ci_hi.to_numpy()*100
        ax.errorbar(x+off,y,yerr=np.vstack([y-lo,hi-y]),fmt='o',color=c,capsize=3,lw=1.4,label=label)
    ax.set_xticks(x,['Low\n<0.20','Intermediate\n0.20-<0.80','High\n>=0.80']); ax.set_ylabel('Observed target-SHD prevalence (%)'); ax.legend(frameon=False)
    clean(ax,True); savefig(fig,out,'Fig4c_observed_prevalence_by_score_stratum')


def plot_score_hist(r,title,out,stem):
    y,s=idx(r['lab_main']),r['pred_main'][:,1]; bins=np.linspace(0,1,41); fig,ax=plt.subplots(figsize=(5.5,4.4))
    ax.hist(s[y==0],bins=bins,density=True,histtype='step',lw=2.4,color=C_INT,label='No target SHD')
    ax.hist(s[y==1],bins=bins,density=True,histtype='step',lw=2.4,color=C_EXT,label='Target SHD')
    ax.axvline(.2,ls='--',lw=1.4,color=C_REF); ax.axvline(.8,ls='--',lw=1.4,color=C_REF)
    ax.set(xlim=(0,1),xlabel='Model score',ylabel='Density',title=title); ax.legend(frameon=False); clean(ax); savefig(fig,out,stem)


def intervention_df(r,cohort,col):
    if col not in r['aligned_df']:
        print(f'[WARN] {cohort}: no {col}'); return pd.DataFrame()
    y=idx(r['lab_main']); p=(r['pred_main'][:,1]>=r['main_threshold']).astype(int); z=pd.to_numeric(r['aligned_df'][col],errors='coerce').to_numpy(); rows=[]
    for status in [0,1]:
        m=(y==1)&(z==status); n=int(m.sum()); tp=int(p[m].sum()); l,u=wilson(tp,n)
        rows.append(dict(cohort=cohort,intervention=status,n=n,tp=tp,sensitivity=tp/n if n else np.nan,ci_lo=l,ci_hi=u))
    return pd.DataFrame(rows)


def plot_intervention_one(t, cohort, out, stem):
    d=t[t.cohort==cohort].sort_values('intervention')
    if len(d)!=2:
        print(f'[WARN] {cohort}: intervention=0/1 groups not both available')
        return
    x=np.arange(2); vals=d.sensitivity.to_numpy()*100
    lo=d.ci_lo.to_numpy()*100; hi=d.ci_hi.to_numpy()*100
    err=np.vstack([vals-lo,hi-vals])
    color=C_INT if cohort=='Internal' else C_EXT

    fig,ax=plt.subplots(figsize=(5.0,4.5))
    bars=ax.bar(x,vals,width=.62,color=color,edgecolor='none',alpha=.95)
    ax.errorbar(x,vals,yerr=err,fmt='none',ecolor='black',elinewidth=1.2,capsize=4,capthick=1.2)
    for i,(bar,row) in enumerate(zip(bars,d.itertuples())):
        ax.text(bar.get_x()+bar.get_width()/2,hi[i]+2.2,
                f'{vals[i]:.1f}%\nTP={int(row.tp)}/{int(row.n)}',
                ha='center',va='bottom',fontsize=9)
    ax.set_xticks(x,['No recorded\nintervention','Subsequent\nintervention'])
    ax.set_ylabel('Sensitivity (%)'); ax.set_ylim(0,100)
    ax.set_title(f'{cohort} cohort')
    clean(ax,True); savefig(fig,out,stem)


def plot_intervention(t,out):
    if t.empty:return
    plot_intervention_one(t,'Internal',out,'Fig5a1_internal_intervention_sensitivity')
    plot_intervention_one(t,'External',out,'Fig5a2_external_intervention_sensitivity')


def plot_auc_forest(a,b,out,stem):
    names=a.class_name.tolist(); y=np.arange(len(names))[::-1]; fig,ax=plt.subplots(figsize=(6.6,max(4,0.5*len(names)+1.2)))
    for off,label,c,d in [(-.1,'Internal',C_INT,a),(.1,'External',C_EXT,b)]:
        v=d.auc.to_numpy(); lo=d.auc_lo.to_numpy(); hi=d.auc_hi.to_numpy(); ax.errorbar(v,y+off,xerr=np.vstack([v-lo,hi-v]),fmt='o',color=c,capsize=3,lw=1.3,label=label)
    ax.axvline(.5,ls='--',lw=1,color=C_REF); ax.set_yticks(y,names); ax.set_xlim(.5,1); ax.set_xlabel('ROC-AUC (95% CI)'); ax.legend(frameon=False); clean(ax); savefig(fig,out,stem)


def plot_multi_roc(y,s,names,title,out,stem):
    fig,ax=plt.subplots(figsize=(5.8,5.2)); colors=plt.cm.tab10(np.linspace(0,1,len(names)))
    for j,(name,c) in enumerate(zip(names,colors)):
        if len(np.unique(y[:,j]))<2: continue
        fpr,tpr,_=roc_curve(y[:,j],s[:,j]); ax.plot(fpr,tpr,lw=1.5,color=c,label=f'{name}: {roc_auc_score(y[:,j],s[:,j]):.3f}')
    ax.plot([0,1],[0,1],'--',lw=1,color=C_REF); ax.set(xlabel='1 - Specificity',ylabel='Sensitivity',xlim=(0,1),ylim=(0,1),title=title); ax.legend(frameon=False,fontsize=7,loc='lower right'); clean(ax); savefig(fig,out,stem)


def region_table(r,col,nboot,seed):
    if col not in r['aligned_df']:
        print(f'[WARN] no region column: {col}'); return pd.DataFrame()
    df=r['aligned_df']; y=idx(r['lab_main']); s=r['pred_main'][:,1]; rows=[]
    for region in sorted(df[col].dropna().unique(),key=str):
        m=df[col].to_numpy()==region; yt,st=y[m],s[m]
        if len(np.unique(yt))<2: continue
        z=binary_metrics(yt,st,r['main_threshold'],nboot,seed); rows.append(dict(region=str(region),n=len(yt),positive_n=int(yt.sum()),prevalence=float(yt.mean()),auc=z['auc'],auc_lo=z['auc_lo'],auc_hi=z['auc_hi']))
    z=r['main_metrics']; rows.append(dict(region='Overall',n=z['n'],positive_n=z['positive_n'],prevalence=z['positive_n']/z['n'],auc=z['auc'],auc_lo=z['auc_lo'],auc_hi=z['auc_hi']))
    return pd.DataFrame(rows)


def plot_region(t,out):
    if t.empty:return
    y=np.arange(len(t))[::-1]; fig,ax=plt.subplots(figsize=(8.8,max(4.8,.54*len(t)+1.3)))
    for i,r in t.reset_index(drop=True).iterrows():
        ax.errorbar(r.auc,y[i],xerr=[[r.auc-r.auc_lo],[r.auc_hi-r.auc]],fmt='D' if r.region=='Overall' else 'o',color=C_INT,capsize=3,lw=1.3)
        ax.text(1.01,y[i],f'{r.auc:.3f} ({r.auc_lo:.3f}-{r.auc_hi:.3f})  n={int(r.n):,}; SHD={int(r.positive_n):,}; {r.prevalence*100:.1f}%',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=8)
    labs=['Overall external cohort' if r=='Overall' else (r if not str(r).isdigit() else f'Region {r}') for r in t.region]
    ax.set_yticks(y,labs); ax.set_xlim(.5,1); ax.axvline(.5,ls='--',lw=1,color=C_REF); ax.set_xlabel('ROC-AUC (95% CI)'); clean(ax); fig.subplots_adjust(right=.58); savefig(fig,out,'EDFig4_geographic_auc_forest')


def export_tables(a,b,cfg):
    rows=[]
    for cohort,r in [('Internal prospective',a),('Multicenter external',b)]:
        m=r['main_metrics']; n,tp,fp=m['n'],m['tp'],m['fp']; y=idx(r['lab_main']); s=r['pred_main'][:,1]
        rows.append(dict(cohort=cohort,n=n,SHD_positive_n=m['positive_n'],ROC_AUC=m['auc'],AUC_CI_low=m['auc_lo'],AUC_CI_high=m['auc_hi'],average_precision=average_precision_score(y,s),sensitivity=m['sensitivity'],specificity=m['specificity'],PPV=m['ppv'],NPV=m['npv'],F1=m['f1'],TP=tp,FN=m['fn'],TN=m['tn'],FP=fp,screen_positive_per_1000=(tp+fp)/n*1000,false_positive_per_1000=fp/n*1000,NNS=n/tp,screen_positive_per_true_positive=(tp+fp)/tp))
    pd.DataFrame(rows).to_csv(os.path.join(cfg.out_dir,'Extended_Data_Table1_primary_screening.csv'),index=False)
    for name,key in [('phenotype_auc_with_ci.csv','phenotype_table'),('lesion_auc_with_ci.csv','lesion_table')]:
        x=pd.concat([a[key].assign(cohort='Internal'),b[key].assign(cohort='External')],ignore_index=True)
        x.to_csv(os.path.join(cfg.out_dir,name),index=False)


def make_outputs(a,b,cfg):
    out=os.path.join(cfg.out_dir,'manuscript_panels'); os.makedirs(out,exist_ok=True)
    plot_roc(a,b,out); plot_pr(a,b,out)
    plot_cm(a,'Prospective internal cohort',out,'Fig2c1_internal_confusion_matrix')
    plot_cm(b,'Multicenter external cohort',out,'Fig2c2_external_confusion_matrix')
    plot_burden(a,b,out)

    ri,re=risk_df(a,'Internal'),risk_df(b,'External')
    pd.concat([ri,re]).to_csv(os.path.join(cfg.out_dir,'risk_enrichment_three_strata.csv'),index=False)
    plot_risk_share(ri,'Internal cohort',out,'Fig4a_internal_score_group_distribution')
    plot_risk_share(re,'External cohort',out,'Fig4b_external_score_group_distribution')
    plot_risk_prev(ri,re,out)
    plot_score_hist(a,'Internal cohort',out,'EDFig3a_internal_score_distribution')
    plot_score_hist(b,'External cohort',out,'EDFig3b_external_score_distribution')

    ti,te=intervention_df(a,'Internal',cfg.intervention_col),intervention_df(b,'External',cfg.intervention_col)
    t=pd.concat([ti,te],ignore_index=True); t.to_csv(os.path.join(cfg.out_dir,'intervention_sensitivity.csv'),index=False); plot_intervention(t,out)
    plot_auc_forest(a['phenotype_table'],b['phenotype_table'],out,'Fig5b_disease_category_auc')
    plot_auc_forest(a['lesion_table'],b['lesion_table'],out,'Fig5c_target_lesion_auc')

    rt=region_table(b,cfg.region_col,cfg.n_bootstraps,cfg.seed)
    if not rt.empty: rt.to_csv(os.path.join(cfg.out_dir,'geographic_auc_with_ci.csv'),index=False); plot_region(rt,out)

    plot_multi_roc(a['lab_cls'],a['pred_cls'],PHENO,'Prospective internal cohort',out,'EDFig2a_internal_phenotype_ROC')
    plot_multi_roc(b['lab_cls'],b['pred_cls'],PHENO,'Multicenter external cohort',out,'EDFig2b_external_phenotype_ROC')
    plot_multi_roc(a['lab_all'][:,1:8],a['pred_all'][:,1:8],LESIONS,'Prospective internal cohort',out,'EDFig2c_internal_lesion_ROC')
    plot_multi_roc(b['lab_all'][:,1:8],b['pred_all'][:,1:8],LESIONS,'Multicenter external cohort',out,'EDFig2d_external_lesion_ROC')
    export_tables(a,b,cfg)


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--data_list2',default='/home/cmr/ASD/interdata.xlsx'); p.add_argument('--data_dir2',default='/home/cmr/ASD/dataset_inter_pt')
    p.add_argument('--data_list3',default='/home/cmr/ASD/outdata.xlsx'); p.add_argument('--data_dir3',default='/home/cmr/ASD/dataset_extra_pt')
    p.add_argument('--ex_data_list',default='/home/cmr/ASD/exlist.xlsx'); p.add_argument('--seg_data_dir',default='/home/cmr/ASD/dataset_single_pt')
    p.add_argument('--work_dir',default='/home/cmr/ASD/log/'); p.add_argument('--resume_path',default=None); p.add_argument('--model_name',default='swin_large')
    p.add_argument('--n_class1',type=int,default=2); p.add_argument('--n_class2',type=int,default=3); p.add_argument('--n_class3',type=int,default=8)
    p.add_argument('--seg_classes',type=int,default=4); p.add_argument('--dim',type=int,default=128); p.add_argument('--image_size',type=int,default=224); p.add_argument('--drop_path_rate',type=float,default=.05)
    p.add_argument('--batch_size',type=int,default=16); p.add_argument('--amp',action=argparse.BooleanOptionalAction,default=True); p.add_argument('--segment',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--out_dir',default='./test_results_final'); p.add_argument('--save_pred',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--main_threshold',type=float,default=.737); p.add_argument('--intervention_col',default='intervention'); p.add_argument('--region_col',default='region')
    p.add_argument('--n_bootstraps',type=int,default=1000); p.add_argument('--seed',type=int,default=42)
    return p.parse_args()


def main(cfg):
    setup_style(); os.makedirs(cfg.out_dir,exist_ok=True); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ResNet(num_classes_list=[cfg.n_class1,cfg.n_class2,cfg.n_class3]).to(device) if cfg.model_name=='ResNet' else build_model(cfg,[cfg.n_class1,cfg.n_class2,cfg.n_class3],key='state_dict')
    weight = cfg.resume_path or os.path.join(cfg.work_dir,f'best_weight/Best_class_model_{cfg.model_name}_{cfg.n_class3}.pth')
    if not os.path.exists(weight): raise FileNotFoundError(weight)
    resume_model(model,weight,device)

    loss_main=nn.CrossEntropyLoss(weight=torch.tensor([1.,2.],device=device)); loss_aux=MultiLabelFocalLoss(alpha=.75,gamma=2.,reduction='none')
    ex=pd.read_excel(cfg.ex_data_list,dtype={'imageid':str}); _,tf=make_transforms(cfg.image_size)
    di=pd.read_excel(cfg.data_list2,dtype={'imageid':str}); de=pd.read_excel(cfg.data_list3,dtype={'imageid':str})
    audit_age(di,'Internal'); audit_age(de,'External'); di=dedup(di,'Inter',cfg.out_dir); de=dedup(de,'Outer',cfg.out_dir)

    def loader(df,root):
        ds=asdDatasetCached(df,ex,root,cfg.seg_data_dir,cutoff=False,image_size=cfg.image_size,transform=tf,num=cfg.n_class3)
        return make_extra_loaders(ds,cfg.batch_size)

    a=evaluate('Inter',model,loader(di,cfg.data_dir2),di,loss_main,loss_aux,device,cfg)
    b=evaluate('Outer',model,loader(de,cfg.data_dir3),de,loss_main,loss_aux,device,cfg)
    make_outputs(a,b,cfg)
    print('[DONE] Single-panel manuscript figures generated.')


if __name__=='__main__': main(parse_args())
