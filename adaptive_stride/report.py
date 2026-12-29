"""Generate a portable HTML report and publication-friendly plots from CSVs."""
import base64, html, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render(out):
    out=Path(out); res=out/'results'; figs=out/'figures'; figs.mkdir(exist_ok=True)
    local=pd.read_csv(res/'per_transition_errors.csv'); roll=pd.read_csv(res/'rollout_metrics.csv'); dec=pd.read_csv(res/'selected_strides.csv')
    strides=sorted(int(k) for k in pd.unique(local.k)) if len(local) else sorted(int(k) for k in pd.unique(dec.k)) if len(dec) else [1,2,4,8]
    provenance={}
    if (out/'config.json').exists():
        try: provenance=json.loads((out/'config.json').read_text()).get('provenance',{})
        except Exception: provenance={}
    dataset='DROID' if provenance.get('droid') else 'FourRoom'
    # Pandas reads blank fixed epsilons as NaN; use a sentinel only for grouping.
    roll['epsilon']=roll.epsilon.fillna(-1.)
    # Average random permutations within window, then aggregate within episode.
    cols=['terminal_mse','position_error','calls','actual_calls','actual_eval_ms','selected_ms','candidate_ms','mean_stride','violations']
    win=roll.groupby(['method','epsilon','horizon','episode','start'],as_index=False)[cols].mean()
    ep=win.groupby(['method','epsilon','horizon','episode'],as_index=False)[cols].mean()
    summ=ep.groupby(['method','epsilon','horizon'])[cols].agg(['mean','sem']).reset_index()
    summ.columns=['_'.join(str(v) for v in c if v!='') if isinstance(c,tuple) else c for c in summ.columns]
    counts=ep.groupby(['method','epsilon','horizon']).size().rename('episodes').reset_index()
    summ=summ.merge(counts,on=['method','epsilon','horizon']); summ.to_csv(res/'threshold_sweep.csv',index=False)
    pictures=[]
    def save(fig,name,caption):
        fig.tight_layout(); path=figs/(name+'.png'); fig.savefig(path,dpi=160,bbox_inches='tight'); plt.close(fig); pictures.append((path,caption))
    fig,ax=plt.subplots(); means=local.groupby(['episode','k']).error.mean().groupby('k').agg(['mean','sem']); ax.bar(means.index.astype(str),means['mean'],yerr=means['sem'].fillna(0),capsize=4); ax.set(xlabel='Stride (L1 steps)',ylabel='Teacher-forced latent MSE',title='Individual predictor accuracy'); save(fig,'01_predictor_accuracy','Episode-weighted mean ± standard error; teacher-forced, matched starts.')
    fig,ax=plt.subplots(); example=local[local.episode==local.episode.iloc[0]]
    for k,g in example.groupby('k'): ax.plot(g.t,g.error,label=f'k={k}')
    ax.set(xlabel='L1 timestep',ylabel='Local MSE',title=f'Example held-out episode {example.episode.iloc[0]}'); ax.legend(); save(fig,'02_temporal_error','First recorded test episode, selected without looking at errors.')
    for cost in ['calls','selected_ms']:
        horizons=sorted(summ.horizon.unique()); fig,axs=plt.subplots(1,len(horizons),figsize=(5*len(horizons),4),squeeze=False)
        for h,ax in zip(horizons,axs[0]):
            data=summ[summ.horizon==h]
            for method,g in data.groupby('method'):
                g=g.sort_values(cost+'_mean'); ax.errorbar(g[cost+'_mean'],g.terminal_mse_mean,yerr=g.terminal_mse_sem.fillna(0),marker='o',linestyle='-' if method in ('oracle','random') else 'none',label=method,capsize=2)
            ax.set(xlabel='Selected calls' if cost=='calls' else 'Estimated selected latency (ms)',ylabel='Terminal latent MSE',title=f'Horizon {h} L1 steps'); ax.legend(fontsize=8)
        save(fig,'03_tradeoff_'+cost,'Empirical operating points, not a fitted or guaranteed Pareto frontier. Error bars: episode-level SEM; random repetitions averaged first. Selected cost excludes oracle lookahead.')
    fig,axs=plt.subplots(1,2,figsize=(10,4)); h=max(dec.horizon); d=dec[dec.horizon==h]; dist=pd.crosstab(d.epsilon,d.k,normalize='index').reindex(columns=strides,fill_value=0).sort_index(); x=np.arange(len(dist)); bottom=np.zeros(len(dist))
    for k in dist: axs[0].bar(x,dist[k],bottom=bottom,label=f'k={k}'); bottom+=dist[k].to_numpy()
    labels=['∞' if np.isinf(v) else f'{v:.2g}' for v in dist.index]; axs[0].set(xticks=x,xticklabels=labels,ylabel='Decision fraction',xlabel='Threshold',title=f'Stride distribution (H={h})'); axs[0].tick_params(axis='x',rotation=45); axs[0].legend(); v=d.groupby('epsilon').violation.mean().reindex(dist.index); axs[1].plot(x,v,marker='o'); axs[1].set(xticks=x,xticklabels=labels,ylabel='Fraction of decisions',xlabel='Threshold',title='Threshold violations'); axs[1].tick_params(axis='x',rotation=45); save(fig,'04_threshold_sensitivity','Decision-weighted stride distribution and fallback violations.')
    fig,ax=plt.subplots(); finite=d[np.isfinite(d.epsilon) & np.isfinite(d.x) & np.isfinite(d.y)]
    if len(finite):
        eps=sorted(finite.epsilon.unique())[len(finite.epsilon.unique())//2]; g=finite[finite.epsilon==eps]; sc=ax.scatter(g.x,g.y,c=g.k,s=9,alpha=.55,vmin=min(strides),vmax=max(strides)); fig.colorbar(sc,ax=ax,ticks=strides,label='Selected stride'); ax.set_aspect('equal'); ax.set(xlabel='Agent x',ylabel='Agent y',title=f'Spatial stride choices (ε={eps:.3g})')
    else: ax.text(.5,.5,'Position labels unavailable',ha='center',va='center',transform=ax.transAxes); ax.set_axis_off()
    save(fig,'05_spatial_stride_map','True agent positions at decision starts. Not a map of semantic bottlenecks; wall geometry is not overlaid.')
    if ep.position_error.notna().any():
        fig,ax=plt.subplots(); data=summ[summ.horizon==max(summ.horizon)];
        for method,g in data.groupby('method'):
            g=g.sort_values('calls_mean'); ax.errorbar(g.calls_mean,g.position_error_mean,yerr=g.position_error_sem.fillna(0),marker='o',label=method,linestyle='-' if method in ('oracle','random') else 'none')
        ax.set(xlabel='Selected calls',ylabel='Position error (dataset units)',title='Decoded terminal position error'); ax.legend(); save(fig,'06_position_error','Frozen linear probe trained on training embeddings; accuracy depends on probe quality.')
    info={'horizons':[int(h) for h in summ.horizon.unique()], 'test_episodes':int(roll.episode.nunique()),'windows':int(roll[['episode','start','horizon']].drop_duplicates().shape[0]),'notes':'Offline oracle uses future targets to select, not to update state. Selected cost is counterfactual; not real speedup. Fixed epsilon=-1 in summary only.'}
    (res/'summary.json').write_text(json.dumps(info,indent=2))
    body=[f'<h1>{dataset} — oracle adaptive temporal strides</h1><p>Offline autoregressive evaluation. These results are generated from this run; not planning success or deployable speedup. The oracle has access to future targets solely for selection.</p>', '<pre>'+html.escape(json.dumps(info,indent=2))+'</pre>']
    for path,cap in pictures:
        body.append(f'<figure><img alt="{html.escape(path.stem)}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}"><figcaption>{html.escape(cap)}</figcaption></figure>')
    body.append('<h2>Summary metrics</h2>'+summ[['method','epsilon','horizon','episodes','calls_mean','terminal_mse_mean','terminal_mse_sem','selected_ms_mean','actual_calls_mean','actual_eval_ms_mean']].to_html(index=False,float_format=lambda x:f'{x:.5g}'))
    if (out/'config.json').exists(): body.append('<h2>Run configuration and provenance</h2><pre>'+html.escape((out/'config.json').read_text())+'</pre>')
    (out/'report.html').write_text('<!doctype html><html><meta charset="utf-8"><title>Adaptive H-JEPA report</title><style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:16px;color:#223}img{max-width:100%}figure{margin:30px 0}figcaption{color:#555}table{border-collapse:collapse;font-size:12px}td,th{padding:6px;border:1px solid #ddd}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'+''.join(body)+'</html>')

if __name__=='__main__': render(sys.argv[1])
