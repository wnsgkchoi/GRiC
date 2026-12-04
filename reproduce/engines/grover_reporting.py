"""Fixed conditional paired statistics shared by the two final experiments."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr

ASSAYS=['HLM','MDR1_ER','Sol','hPPB','rPPB','RLM']
POLICIES=['fixed_sum3000','fixed_mean3','cv_penalty']
SUBSETS=['all','exclude_tdc_overlap','exclude_tdc_and_own_train']

def subset_mask(a,subset):
    mask=np.ones(len(a['y']),bool)
    if subset!='all':mask &= ~a['tdc_overlap']
    if subset=='exclude_tdc_and_own_train':mask &= ~a['own_train_overlap']
    return mask

def score_rows(a,entry):
    rows=[]
    for subset in SUBSETS:
        mask=subset_mask(a,subset);y=a['y'][mask]
        for name,p in a.items():
            if not name.startswith('pred__'):continue
            z=p[mask];assert np.isfinite(z).all()
            values=dict(mae=float(np.mean(abs(y-z))),mse=float(np.mean((y-z)**2)))
            variable=len(y)>2 and np.ptp(y)>0 and np.ptp(z)>0
            values.update(pearson=float(pearsonr(y,z).statistic) if variable else np.nan,
                          spearman=float(spearmanr(y,z).statistic) if variable else np.nan)
            for metric,value in values.items():
                rows.append(dict(base=entry['base'],assay=entry['assay'],seed=entry['seed'],subset=subset,
                    variant=name.removeprefix('pred__'),metric=metric,value=value,n_test=len(y),
                    metric_defined=bool(np.isfinite(value))))
    return rows

def comparisons(kind,available):
    pairs=[]
    if kind=='e2':
        return [(name,'e2_native','equal_label_control') for name in available if name!='e2_native']
    for head in ['manual','joint']:
        oldhead='residual_'+head
        direct='manual_direct' if head=='manual' else 'concat'
        penalized='stacking' if head=='manual' else 'full_context_direct'
        for policy in POLICIES:
            variant=head+'__free_p__'+policy
            pairs.extend((variant,reference,'free_prediction_slope') for reference in
                ['graph',oldhead+'__'+policy,direct+'__'+policy,penalized+'__'+policy])
        variant=head+'__adaptive_residual'
        if variant in available:
            pairs.extend((variant,reference,'admitted_adaptive_candidate') for reference in
                [head+'__adaptive_direct',oldhead+'__cv_penalty','graph',head+'__free_p__cv_penalty'])
    return pairs

def paired_contrasts(arrays,kind,base,assay,pairs=None):
    assert len(arrays)==5
    first=arrays[0]
    for a in arrays[1:]:
        for name in ['canonical','y','test_indices','tdc_overlap','own_train_overlap']:
            assert np.array_equal(a[name],first[name]),name
    names=[k.removeprefix('pred__') for k in first if k.startswith('pred__')]
    assert all(set(k for k in a if k.startswith('pred__'))==set('pred__'+n for n in names) for a in arrays)
    pairs=comparisons(kind,names) if pairs is None else pairs;rows=[]
    for subset in SUBSETS:
        mask=subset_mask(first,subset)
        _,clusters=np.unique(first['canonical'][mask],return_inverse=True)
        count=int(clusters.max())+1;sizes=np.bincount(clusters)
        rng=np.random.RandomState(20261115)
        draws=rng.multinomial(count,np.ones(count)/count,size=2000)
        denominators=draws@sizes;loss={};boot={}
        for name in names:
            error=np.stack([a['pred__'+name][mask]-a['y'][mask] for a in arrays])
            for metric,value in [('mae',abs(error)),('mse',error**2)]:
                per_row=value.mean(axis=0);loss[name,metric]=float(per_row.mean())
                boot[name,metric]=(draws@np.bincount(clusters,weights=per_row,minlength=count))/denominators
        for variant,reference,comparison in pairs:
            for metric in ['mae','mse']:
                value,control=loss[variant,metric],loss[reference,metric]
                relative=value/control-1.
                interval=np.percentile(boot[variant,metric]/boot[reference,metric]-1.,[2.5,97.5])
                rows.append(dict(base=base,assay=assay,subset=subset,variant=variant,reference=reference,
                    comparison=comparison,metric=metric,mean_value=value,mean_reference=control,
                    absolute_change=value-control,relative_change=relative,
                    effect='favorable' if relative < -1e-10 else 'adverse' if relative > 1e-10 else 'tie',
                    bootstrap_relative_low=float(interval[0]),bootstrap_relative_high=float(interval[1]),
                    n_test=int(mask.sum()),canonical_clusters=count,n_seeds=5,bootstrap_draws=2000,
                    conditional_exploratory=True))
    return pd.DataFrame(rows)
