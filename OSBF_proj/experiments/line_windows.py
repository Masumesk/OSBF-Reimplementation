from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
from . import thin_structures as base
import matplotlib.pyplot as plt
from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba

cv2.setNumThreads(1)
RADIUS = base.RADIUS
ITERATIONS = base.ITERATIONS
SIGMAS = base.SIGMAS
SEED = base.SEED
TIMING_REPEATS = 3
MARGIN_FACTORS = (0.0, 2.0)
RESULTS_DIR = Path(__file__).resolve().parents[2] / 'results' / 'exp02_line_windows' / f'seed{SEED}'
FAMILIES = {'OSBF': osbf_numba, 'AOSBF': aosbf_numba}


def methods(sigma, t):
    result = {}
    for family, fn in FAMILIES.items():
        result[family] = (lambda im, fn=fn: fn(im, RADIUS, t, robust=False), 0.0)
        for factor in MARGIN_FACTORS:
            # All margins coincide when sigma=0; do not run duplicates.
            if sigma == 0 and factor != 0:
                continue
            margin = factor * sigma
            name = f'L-{family}_k{factor:g}'
            result[name] = (lambda im, fn=fn, margin=margin: fn(im, RADIUS, t, robust=False,
                                     line_windows=True, line_margin=margin), margin)
    return result


def timed_methods(method_map, noisy, rng):
    times = {name: [] for name in method_map}
    outputs = {}
    names = list(method_map)
    for _ in range(TIMING_REPEATS):
        for name in rng.permutation(names):
            fn, _ = method_map[name]
            start = time.perf_counter()
            out = fn(noisy)
            elapsed = time.perf_counter() - start
            times[name].append(elapsed)
            outputs[name] = np.clip(out, 0, 255)
    return {name: (outputs[name], float(np.median(times[name]))) for name in names}


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def variants(family, sigma):
    return [family] + [f'L-{family}_k{k:g}' for k in MARGIN_FACTORS if sigma or k == 0]


def save_visuals(clean, noisy, outputs, case, sigma, angle):
    for family in FAMILIES:
        names = variants(family, sigma)
        fig, axes = plt.subplots(len(names)+1, len(ITERATIONS)+1,
                                 figsize=(3*(len(ITERATIONS)+1), 3*(len(names)+1)), squeeze=False)
        for ax in axes.flat: ax.axis('off')
        def show(ax, im, title):
            ax.imshow(im, cmap='gray', vmin=0, vmax=255, interpolation='nearest'); ax.set_title(title, fontsize=10)
        show(axes[0,0], clean, 'Clean'); show(axes[0,1], noisy, 'Input')
        for row, name in enumerate(names, 1):
            axes[row,0].text(.5,.5,name,ha='center',va='center',transform=axes[row,0].transAxes)
            for col,t in enumerate(ITERATIONS,1):
                show(axes[row,col], outputs[name,t], f't={t}')
        fig.suptitle(f'{case} | sigma={sigma} | {family}')
        save_figure(fig, RESULTS_DIR/'montages'/family/f'sigma_{sigma}'/f'{case}.png')
        if angle not in (0,90): continue
        m=base.ROI_MARGIN; c=base.SIZE//2
        def profile(im):
            return (im[:,m:-m].mean(axis=1) if angle==0 else im[m:-m,:].mean(axis=0))[c-12:c+13]
        fig, axes=plt.subplots(1,len(ITERATIONS),figsize=(4*len(ITERATIONS),4),sharey=True,squeeze=False)
        for ax,t in zip(axes.flat,ITERATIONS):
            ax.plot(range(-12,13),profile(clean),color='black',label='Clean',lw=2)
            for name in names: ax.plot(range(-12,13),profile(outputs[name,t]),label=name)
            ax.set(title=f't={t}',xlabel='Offset (px)',ylabel='Intensity'); ax.grid(alpha=.3); ax.legend(fontsize=8)
        fig.suptitle(f'{case} | sigma={sigma} | {family}')
        save_figure(fig, RESULTS_DIR/'profiles'/family/f'sigma_{sigma}'/f'{case}.png')


def save_plots(f,g):
    for sigma in SIGMAS:
        for family in FAMILIES:
            names=variants(family,sigma)
            for metric,df in [('Contrast_retention_pct',f),('Structure_RMSE',f),('Recall_pct',f),('Flat_RMSE',g),('SSIM',g),('Time_s',g)]:
                fig, axes=plt.subplots(len(base.WIDTHS),len(base.ANGLES),figsize=(4*len(base.ANGLES),2.8*len(base.WIDTHS)),squeeze=False,sharey=True)
                for row,width in enumerate(base.WIDTHS):
                    for col,angle in enumerate(base.ANGLES):
                        ax=axes[row,col]
                        for name in names:
                            q=df[(df.Sigma==sigma)&(df.Width==width)&(df.Angle==angle)&(df.Method==name)].sort_values('Iterations')
                            ax.plot(q.Iterations,q[metric],marker='o',label=name)
                        ax.set_xscale('log'); ax.set_xticks(ITERATIONS,[str(t) for t in ITERATIONS]); ax.set_title(f'{width}px | {angle}deg'); ax.grid(alpha=.3)
                        if col==0: ax.set_ylabel(metric)
                        if row==0 and col==0: ax.legend(fontsize=8)
                fig.suptitle(f'{family} | {metric} | sigma={sigma}')
                save_figure(fig,RESULTS_DIR/'plots'/family/f'{metric}_sigma_{sigma}.png')
            sub=f[(f.Sigma==sigma)&(f.Case=='mixed_details')]
            fig,axes=plt.subplots(1, len(sub.Feature.unique()), figsize=(3.3*len(sub.Feature.unique()),4),squeeze=False,sharey=True)
            for ax,feat in zip(axes.flat,sorted(sub.Feature.unique())):
                for name in names:
                    q=sub[(sub.Feature==feat)&(sub.Method==name)].sort_values('Iterations')
                    ax.plot(q.Iterations,q.Contrast_retention_pct,marker='o',label=name)
                ax.set_xscale('log'); ax.set_xticks(ITERATIONS,[str(t) for t in ITERATIONS]); ax.set_title(feat); ax.grid(alpha=.3)
            axes.flat[0].legend(fontsize=8); axes.flat[0].set_ylabel('Contrast retention (%)')
            save_figure(fig,RESULTS_DIR/'plots'/family/f'Mixed_contrast_sigma_{sigma}.png')


def comparisons(df, metrics, feature=False):
    keys=['Case','Sigma','Iterations'] + (['Feature'] if feature else [])
    records=[]
    for family in FAMILIES:
        orig=df[df.Method==family][keys+metrics]
        for k in MARGIN_FACTORS:
            name=f'L-{family}_k{k:g}'
            new=df[df.Method==name]
            p=new.merge(orig,on=keys,suffixes=('_new','_original'),validate='one_to_one')
            out=p[keys+['Width','Angle','Method','Margin']].copy(); out['Original']=family
            for metric in metrics:
                a=p[metric+'_original']; b=p[metric+'_new']; out[metric+'_original']=a; out[metric+'_new']=b
                delta=np.full(len(p), np.nan)
                valid=np.isfinite(a)&np.isfinite(b); delta[valid]=(b[valid]-a[valid]).to_numpy()
                out[metric+'_delta']=delta
                if metric=='Time_s': out['Time_overhead_pct']=100*(b-a)/a.where(a>0)
            records.append(out)
    return pd.concat(records,ignore_index=True)


def main():
    tables=RESULTS_DIR/'tables'; tables.mkdir(parents=True,exist_ok=True)
    sample=np.full((64,64),base.BACKGROUND,np.float32)
    # Warm up both compiled branches before measuring.
    for fn,_ in methods(25,1).values(): fn(sample)
    baselines=base.baseline_methods()
    for fn in baselines.values(): fn(sample)
    roi=base.make_roi((base.SIZE,base.SIZE)); frows=[]; grows=[]
    timer_rng=np.random.default_rng(SEED+1)
    for case,clean,features,width,angle in base.make_cases():
        flat,regions=base.make_masks(features,roi)
        for sigma in SIGMAS:
            rng=np.random.default_rng(SEED)
            noisy=np.clip(clean+rng.normal(0,sigma,clean.shape).astype(np.float32),0,255)
            outputs={}
            def record(name,t,margin,result,elapsed):
                meta=dict(Case=case,Width=width,Angle=angle,Sigma=sigma,Seed=SEED,Radius=RADIUS,Method=name,Iterations=t,Margin=margin)
                grows.append({**meta,**base.global_metrics(clean,result,flat),'Time_s':elapsed})
                for feature,(mask,ring) in regions.items():
                    frows.append({**meta,'Feature':feature,**base.feature_metrics(clean,result,mask,ring)})
            record('Input',0,np.nan,noisy,0.)
            for name,(result,elapsed) in timed_methods({n:(fn,0.) for n,fn in baselines.items()},noisy,timer_rng).items():
                record(name,1,np.nan,result,elapsed)
            for t in ITERATIONS:
                method_map=methods(sigma,t)
                for name,(result,elapsed) in timed_methods(method_map,noisy,timer_rng).items():
                    record(name,t,method_map[name][1],result,elapsed); outputs[name,t]=result
            save_visuals(clean,noisy,outputs,case,sigma,angle)
            print(f'{case} | sigma={sigma} | saved',flush=True)
    f=pd.DataFrame(frows); g=pd.DataFrame(grows)
    f.to_csv(tables/'structure_results.csv',index=False); g.to_csv(tables/'global_results.csv',index=False)
    comparisons(f,['Contrast_retention_pct','Structure_RMSE','Recall_pct','Near_background_RMSE'],True).to_csv(tables/'structure_vs_original.csv',index=False)
    comparisons(g,['PSNR','SSIM','Flat_RMSE','Time_s']).to_csv(tables/'global_vs_original.csv',index=False)
    save_plots(f,g)
    print('Saved to:',RESULTS_DIR)


if __name__=='__main__':
    main()
