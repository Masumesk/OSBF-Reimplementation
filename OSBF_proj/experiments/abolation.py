import argparse
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from . import exp03_approximation_error as base

RADII = (1, 2, 5)
ITERATIONS = (1, 10, 30, 100)
NOISE_CASES = (('Gaussian', 0), ('Gaussian', 25), ('Gaussian', 50),
               ('Impulse', .05), ('Impulse', .20), ('Impulse', .40))
MODES = {'Original': (False, False, 0.), 'MR': (True, False, 0.),
         'Line_m0': (False, True, 0.), 'Line_m5': (False, True, 5.),
         'MR_Line_m0': (True, True, 0.), 'MR_Line_m5': (True, True, 5.)}
SYN_NAMES = {'line_1px_0deg', 'line_1px_90deg', 'line_2px_90deg',
             'line_3px_45deg', 'line_5px_90deg', 'thin_ring', 'edge_30deg', 'edge_90deg'}
KEYS = ['Dataset','Image','Noise','Level','Radius','Iterations','Seed']
GROUP = ['Dataset','Noise','Level','Radius','Iterations','Mode']
THRESHOLD = 30.
ROOT = base.ROOT / 'results' / 'exp03b_modification_impact'


def timed(fn, im, r, t, mode, repeats):
    robust, line, margin = MODES[mode]
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn(im, r, t, robust=robust, threshold=THRESHOLD,
                 line_windows=line, line_margin=margin)
        times.append(time.perf_counter()-start)
    return out, float(np.median(times))


def save_montage(clean, noisy, outputs, path, title, roi):
    fig, axes = plt.subplots(len(MODES), 5, figsize=(14, 2.55*len(MODES)),
                             squeeze=False, layout='constrained')
    for i,(mode,(a,b)) in enumerate(outputs.items()):
        for j,(label,img) in enumerate(zip(('Original image','Input', 'OSBF','AOSBF','Absolute difference'),
                                           (clean,noisy,a,b,np.abs(a-b)))):
            ax=axes[i,j]
            handle=ax.imshow(img[roi],cmap='magma' if j==4 else 'gray',vmin=0,
                             vmax=base.DIFF_MAX if j==4 else 255,interpolation='nearest')
            ax.set_title(f'{mode} | {label}' if j>=2 else label, fontsize=9)
            ax.axis('off')
    fig.colorbar(handle,ax=axes[:,4].tolist(),shrink=.65,label='Absolute intensity difference (0–30)')
    fig.suptitle(title); path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=130); plt.close(fig)


def save_results(df,root):
    table=root/'tables'; table.mkdir(parents=True,exist_ok=True)
    df.to_csv(table/'detailed_results.csv',index=False)
    metrics=[c for c in df.select_dtypes(include='number').columns if c not in KEYS+['Margin','Threshold']]
    summary=df.groupby(GROUP,as_index=False)[metrics].mean()
    summary.to_csv(table/'summary_results.csv',index=False)
    df.sort_values('Diff_RMSE',ascending=False).to_csv(table/'largest_differences.csv',index=False)
    original=df[df.Mode=='Original'][KEYS+metrics]
    paired=df[df.Mode!='Original'].merge(original,on=KEYS,suffixes=('','_original'),validate='many_to_one')
    for m in metrics:
        # Perfect clean reconstruction can produce infinite PSNR; inf-inf is undefined.
        paired['Delta_'+m]=paired[m]-paired[m+'_original']
    paired.to_csv(table/'paired_vs_original.csv',index=False)
    delta=['Delta_'+m for m in metrics]
    paired.groupby(GROUP,as_index=False)[delta].mean().to_csv(table/'paired_summary.csv',index=False)
    for (dataset,noise,level,r),g in summary.groupby(['Dataset','Noise','Level','Radius']):
        for metric in ('Diff_RMSE','Near_Diff_RMSE','Flat_Diff_RMSE','Diff_gt10_pct','Contrast_gap_abs_pct','OSBF_PSNR','AOSBF_PSNR','OSBF_Flat_RMSE','AOSBF_Flat_RMSE','OSBF_Time_s','AOSBF_Time_s','Speedup'):
            if not g[metric].replace([np.inf,-np.inf],np.nan).notna().any(): continue
            fig,ax=plt.subplots(figsize=(7.6,4.4))
            for mode in MODES:
                p=g[g.Mode==mode].sort_values('Iterations')
                ax.plot(p.Iterations,p[metric].replace([np.inf,-np.inf],np.nan),'o-',label=mode)
            ax.set(xscale='log',xlabel='Iterations',ylabel=metric,title=f'{dataset} | {noise} {level:g} | r={r}')
            ax.set_xticks(sorted(g.Iterations.unique()),labels=[str(x) for x in sorted(g.Iterations.unique())]); ax.grid(alpha=.25); ax.legend(fontsize=8,ncol=2); fig.tight_layout()
            path=root/'plots'/dataset/f'{noise}_{level:g}'/f'r{r}'/f'{metric}.png'; path.parent.mkdir(parents=True,exist_ok=True)
            fig.savefig(path,dpi=130); plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=('synthetic','set12','both'),default='both'); p.add_argument('--quick',action='store_true'); p.add_argument('--repeats',type=int,default=3); p.add_argument('--seed',type=int,default=42); p.add_argument('--no-visuals',action='store_true'); args=p.parse_args()
    if args.repeats<1 or args.seed<0: p.error('repeats must be positive and seed nonnegative')
    root=ROOT/f'seed{args.seed}'/('quick' if args.quick else 'full')/args.dataset
    root.mkdir(parents=True,exist_ok=True)
    test=np.full((32,32),100,np.float32); test[12,12]=255
    for fn in (base.osbf_numba,base.aosbf_numba):
        for robust,line,margin in MODES.values():
            fn(test,2,1,robust=robust,threshold=THRESHOLD,line_windows=line,line_margin=margin)
    records=[]
    for dataset in (('synthetic','set12') if args.dataset=='both' else (args.dataset,)):
        cases=base.synthetic_cases() if dataset=='synthetic' else base.natural_cases()
        for i,(name,clean,feature) in enumerate(cases):
            if dataset=='synthetic' and name not in SYN_NAMES: continue
            if args.quick and ((dataset=='synthetic' and name!='line_5px_90deg') or (dataset=='set12' and i>0)): continue
            near,flat=base.regions(clean); mask=ring=None
            if feature is not None:
                central=np.zeros_like(feature); central[16:-16,16:-16]=True
                dist=cv2.distanceTransform((~feature).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
                mask=feature&central; ring=(~feature)&central&(dist<=4)
            seed=args.seed if dataset=='synthetic' else [args.seed,i]
            gaussian=np.random.default_rng(seed).normal(0,1,clean.shape)
            impulse=np.random.default_rng(seed).random(clean.shape)
            for noise,level in ((('Gaussian',25),('Impulse',.20)) if args.quick else NOISE_CASES):
                if noise=='Gaussian': noisy=np.clip(clean+level*gaussian,0,255).astype(np.float32)
                else:
                    noisy=clean.copy(); noisy[impulse<level/2]=0; noisy[impulse>=1-level/2]=255
                for r in ((2,) if args.quick else RADII):
                    for t in ((10,100) if args.quick else ITERATIONS):
                        outputs={}
                        for mode,(robust,line,margin) in MODES.items():
                            a,ta=timed(base.osbf_numba,noisy,r,t,mode,args.repeats)
                            b,tb=timed(base.aosbf_numba,noisy,r,t,mode,args.repeats)
                            metrics=base.evaluate(clean,a,b,near,flat,mask,ring)
                            metrics.update(OSBF_Near_RMSE=base.rmse(a-clean,near), AOSBF_Near_RMSE=base.rmse(b-clean,near),
                                           OSBF_Flat_RMSE=base.rmse(a-clean,flat), AOSBF_Flat_RMSE=base.rmse(b-clean,flat),
                                           OSBF_RMSE=base.rmse(a-clean),AOSBF_RMSE=base.rmse(b-clean),
                                           Contrast_gap_abs_pct=abs(metrics['OSBF_Contrast_pct']-metrics['AOSBF_Contrast_pct']))
                            records.append(dict(Dataset=dataset,Image=name,Noise=noise,Level=level,Radius=r,Iterations=t,Seed=args.seed,
                                                Mode=mode,Robust=robust,Line_windows=line,Margin=margin,Threshold=THRESHOLD,
                                                OSBF_Time_s=ta,AOSBF_Time_s=tb,Speedup=ta/tb,**metrics))
                            outputs[mode]=(a,b)
                        if not args.no_visuals and r==2 and t in (10,100) and (noise,level) in (('Gaussian',25),('Impulse',.20)):
                            path=Path(dataset)/f'{noise}_{level:g}'/f'r{r}_t{t}'/f'{name}.png'
                            title=f'{name} | {noise} {level:g} | r={r} | t={t}'
                            roi=base.zoom_roi(np.maximum.reduce([np.abs(a-b) for a,b in outputs.values()]))
                            save_montage(clean,noisy,outputs,root/'montages'/path,title,np.s_[:,:])
                            save_montage(clean,noisy,outputs,root/'zoomed'/path,title+' | highest difference ROI',roi)
                    print(f'{dataset} {name} {noise} {level:g} r={r} done',flush=True)
            pd.DataFrame(records).to_csv(root/'partial_results.csv',index=False)
    if not records: raise RuntimeError('No results')
    save_results(pd.DataFrame(records),root); print(f'Results: {root}')

if __name__=='__main__': main()
