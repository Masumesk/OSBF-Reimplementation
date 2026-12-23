from pathlib import Path
import argparse
import json
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity
from skimage.color import rgb2lab, deltaE_ciede2000
from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {'Set12': False, 'BSDS20': True}
RESULTS_DIR = ROOT / 'results' / 'exp03_approximation_extended' / 'seed42'
RADII = (1, 2, 5, 10)
SIGMAS = (0, 10, 25, 50)
ITERATIONS = (1, 10, 30, 100)
VISUAL_RADII = (1, 2, 5, 10)
VISUAL_SIGMAS = (0, 25)
VISUAL_ITERATIONS = ITERATIONS
DIFF_MAX = 30.0
SEED = 42
cv2.setNumThreads(1)


def natural_cases(dataset):
    folder = ROOT / 'datasets' / dataset
    color = DATASETS[dataset]
    paths = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in {'.png','.bmp','.jpg','.jpeg','.tif','.tiff'})
    if not paths: raise FileNotFoundError(folder)
    expected = 20 if color else 12
    if len(paths) != expected: print(f'WARNING: {dataset}: found {len(paths)} images, expected {expected}')
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
        if im is None: raise ValueError(f'Cannot read {p}')
        if color: im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        yield '__'.join(p.relative_to(folder).with_suffix('').parts), im.astype(np.float32)


def rmse(d, mask=None):
    a = d if mask is None else d[mask]
    return float(np.sqrt(np.mean(a.astype(np.float64)**2))) if a.size else np.nan


def psnr(clean, out):
    e = rmse(out-clean)
    return 20*np.log10(255/e) if e else np.inf


def edge_map(clean):
    if clean.ndim == 3:
        return np.logical_or.reduce([edge_map(clean[..., c]) for c in range(3)])
    return cv2.Canny(np.rint(clean).astype(np.uint8),50,100,L2gradient=True)>0


def regions(clean):
    edges = edge_map(clean)
    dist = cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE) if edges.any() else np.full(clean.shape[:2],np.inf)
    mu = cv2.boxFilter(clean,-1,(5,5),borderType=cv2.BORDER_REPLICATE)
    mu2 = cv2.boxFilter(clean**2,-1,(5,5),borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(mu2-mu**2,0))
    if clean.ndim == 3: std = std.max(axis=-1)
    return dist <= 2, (dist > 5)&(std<=5)


def timed(fn, im, r, t, repeats):
    times=[]
    for _ in range(repeats):
        start=time.perf_counter()
        out=fn(im,r,t,robust=False,line_windows=False)
        times.append(time.perf_counter()-start)
    return out, float(np.median(times))


def evaluate(clean,a,b,near,flat,clean_lab=None):
    d=a-b; ad=np.abs(d)
    channel = -1 if clean.ndim == 3 else None
    spatial = ad.max(axis=-1) if channel is not None else ad
    def ssim(x,y): return structural_similarity(x,y,data_range=255,channel_axis=channel)
    scores = dict(Diff_RMSE=rmse(d),Diff_MAE=float(ad.mean()),Diff_Max=float(ad.max()),
                  Diff_SSIM=ssim(a,b), Diff_gt5_pct=100*float((ad>5).mean()),
                  Diff_gt10_pct=100*float((ad>10).mean()),
                  Pixel_gt5_pct=100*float((spatial>5).mean()),Pixel_gt10_pct=100*float((spatial>10).mean()),
                  Near_Diff_RMSE=rmse(d,near),Flat_Diff_RMSE=rmse(d,flat),
                  OSBF_PSNR=psnr(clean,a),AOSBF_PSNR=psnr(clean,b),
                  OSBF_SSIM=ssim(clean,a),AOSBF_SSIM=ssim(clean,b))
    channels = [rmse(d[..., c]) for c in range(3)] if channel is not None else [rmse(d)]
    for label, value in zip(('R','G','B') if channel is not None else ('Gray',), channels):
        scores['Channel_RMSE_'+label] = value
    scores.update(Channel_RMSE_mean=float(np.mean(channels)),
                  Diff_p95=float(np.percentile(ad,95)), Diff_p99=float(np.percentile(ad,99)),
                  Near_Pixel_gt10_pct=100*float((spatial[near]>10).mean()) if near.any() else np.nan,
                  Flat_Pixel_gt10_pct=100*float((spatial[flat]>10).mean()) if flat.any() else np.nan,
                  Near_minus_Flat_RMSE=rmse(d,near)-rmse(d,flat),
                  Near_pixels=int(near.sum()), Flat_pixels=int(flat.sum()),
                  Delta_PSNR=psnr(clean,b)-psnr(clean,a) if np.isfinite(psnr(clean,b)) and np.isfinite(psnr(clean,a)) else np.nan,
                  Delta_SSIM=ssim(clean,b)-ssim(clean,a))
    for label, out in [('OSBF',a),('AOSBF',b)]:
        scores[label+'_Near_RMSE']=rmse(out-clean,near)
        scores[label+'_Flat_RMSE']=rmse(out-clean,flat)
    if clean_lab is not None:
        la,lb = rgb2lab(a/255.),rgb2lab(b/255.)
        for name,x,y in [('Diff',la,lb),('OSBF',clean_lab,la),('AOSBF',clean_lab,lb)]:
            de=deltaE_ciede2000(x,y)
            scores[name+'_DeltaE00_mean']=float(de.mean())
            scores[name+'_DeltaE00_p95']=float(np.percentile(de,95))
    return scores


def difference_map(a,b):
    d=np.abs(a-b)
    return d.mean(axis=-1) if d.ndim==3 else d


def montage(clean,noisy,outputs,roi,path,title):
    fig,axes=plt.subplots(len(outputs)+1,3,figsize=(11,3.2*(len(outputs)+1)),squeeze=False,layout='constrained')
    for ax in axes.flat: ax.axis('off')
    def show(ax,img,label,diff=False):
        img=img[roi]
        if diff: handle=ax.imshow(img,cmap='magma',vmin=0,vmax=DIFF_MAX,interpolation='nearest')
        elif img.ndim==3: handle=ax.imshow(np.clip(img/255.,0,1),interpolation='nearest')
        else: handle=ax.imshow(img,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.set_title(label,fontsize=10)
        return handle
    show(axes[0,0],clean,'Original'); show(axes[0,1],noisy,'Input')
    for row,(t,a,b) in enumerate(outputs,1):
        show(axes[row,0],a,f'OSBF | t={t}')
        show(axes[row,1],b,f'AOSBF | t={t}')
        handle=show(axes[row,2],difference_map(a,b),f'Absolute difference | t={t}',True)
    fig.colorbar(handle,ax=axes[1:,2].tolist(),shrink=.85,label=f'Mean absolute channel difference (clipped at {DIFF_MAX:g})')
    fig.suptitle(title); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=140); plt.close(fig)


def zoom_roi(d,size=80):
    h,w=d.shape; k=min(h,w,size)
    score=cv2.boxFilter(d.astype(np.float32),-1,(k,k),normalize=True,borderType=cv2.BORDER_CONSTANT)
    y,x=np.unravel_index(np.argmax(score),score.shape)
    y=int(np.clip(y-k//2,0,h-k)); x=int(np.clip(x-k//2,0,w-k))
    return slice(y,y+k),slice(x,x+k)


def save_summary(df,root):
    table=root/'tables'; table.mkdir(parents=True,exist_ok=True)
    df.to_csv(table/'detailed_results.csv',index=False)
    metrics=[c for c in df.select_dtypes(include='number').columns if c not in ('Radius','Sigma','Iterations','Seed')]
    summary=df.groupby(['Dataset','Radius','Sigma','Iterations'],as_index=False)[metrics].mean()
    keys=['Dataset','Radius','Sigma','Iterations']
    channel_cols=[c for c in df if c.startswith('Channel_RMSE_') and c!='Channel_RMSE_mean']
    channels=df.melt(id_vars=keys+['Image'],value_vars=channel_cols,var_name='Channel',value_name='RMSE').dropna(subset=['RMSE'])
    channels['Channel']=channels.Channel.str.replace('Channel_RMSE_','',regex=False)
    channels.to_csv(table/'channel_rmse.csv',index=False)
    paper=channels.groupby(keys).RMSE.agg(RMSE_Mean='mean',RMSE_Variance=lambda x:x.var(ddof=0),RMSE_Std=lambda x:x.std(ddof=0),RMSE_Max='max',Channel_count='count').reset_index()
    paper.to_csv(table/'paper_style_statistics.csv',index=False)
    summary=summary.merge(paper,on=keys,validate='one_to_one')
    summary.to_csv(table/'summary_results.csv',index=False)
    paper[paper.Sigma==0].to_csv(table/'paper_style_clean.csv',index=False)
    pair_keys=['Dataset','Image','Radius','Iterations']
    clean=df[df.Sigma==0][pair_keys+['Diff_RMSE','Near_Diff_RMSE','Flat_Diff_RMSE']]
    sensitivity=df.merge(clean,on=pair_keys,suffixes=('','_clean'),validate='many_to_one')
    for m in ['Diff_RMSE','Near_Diff_RMSE','Flat_Diff_RMSE']:
        sensitivity['Noise_delta_'+m]=sensitivity[m]-sensitivity[m+'_clean']
    sensitivity.to_csv(table/'noise_sensitivity.csv',index=False)
    sensitivity.groupby(keys,as_index=False)[[c for c in sensitivity if c.startswith('Noise_delta_')]].mean().to_csv(table/'noise_sensitivity_summary.csv',index=False)
    for metric in ['Diff_Max','Diff_p99','Pixel_gt10_pct','Near_Diff_RMSE']:
        df.sort_values(metric,ascending=False).head(50).to_csv(table/f'worst_{metric}.csv',index=False)
    for (dataset,sigma),g in summary.groupby(['Dataset','Sigma']):
        for metric in ['RMSE_Mean','RMSE_Variance','Near_minus_Flat_RMSE','Pixel_gt10_pct']:
            pivot=g.pivot(index='Radius',columns='Iterations',values=metric)
            fig,ax=plt.subplots(figsize=(7,4)); im=ax.imshow(pivot.values,aspect='auto',cmap='viridis')
            ax.set_xticks(range(len(pivot.columns)),pivot.columns); ax.set_yticks(range(len(pivot.index)),pivot.index)
            ax.set(xlabel='Iterations',ylabel='Radius',title=f'{dataset} | sigma={sigma} | {metric}')
            for y in range(len(pivot.index)):
                for x in range(len(pivot.columns)):
                    v=pivot.iloc[y,x]; ax.text(x,y,f'{v:.2f}',ha='center',va='center',color='white' if im.norm(v)<.5 else 'black')
            fig.colorbar(im,ax=ax); fig.tight_layout(); p=root/'plots'/'heatmaps'/f'{metric}_sigma_{sigma}.png'; p.parent.mkdir(parents=True,exist_ok=True); fig.savefig(p,dpi=140); plt.close(fig)

    df.sort_values('Diff_RMSE',ascending=False).to_csv(table/'largest_differences.csv',index=False)
    plot_metrics = ['RMSE_Mean','RMSE_Variance','Diff_p99','Near_minus_Flat_RMSE','Delta_SSIM','Diff_RMSE','Diff_gt10_pct','Diff_SSIM','Near_Diff_RMSE','Flat_Diff_RMSE','Speedup']
    if 'Diff_DeltaE00_mean' in summary: plot_metrics += ['Diff_DeltaE00_mean','Diff_DeltaE00_p95']
    for (dataset,sigma),g in summary.groupby(['Dataset','Sigma']):
        for metric in plot_metrics:
            fig,ax=plt.subplots(figsize=(7,4))
            for r,part in g.groupby('Radius'):
                part=part.sort_values('Iterations'); ax.plot(part.Iterations,part[metric],'o-',label=f'r={r}')
            ax.set(xscale='log',xlabel='Iterations',ylabel=metric,title=f'{dataset} | sigma={sigma}'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
            p=root/'plots'/dataset/f'{metric}_sigma_{sigma}.png'; p.parent.mkdir(parents=True,exist_ok=True); fig.savefig(p,dpi=140); plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=('set12','bsds20','both'),default='both')
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if args.repeats < 1: parser.error('--repeats must be positive')
    for dataset,color in DATASETS.items():
        if args.dataset not in ('both',dataset.lower()): continue
        root=(RESULTS_DIR/'quick' if args.quick else RESULTS_DIR)/dataset
        root.mkdir(parents=True,exist_ok=True)
        radii=(2,) if args.quick else RADII
        sigmas=(0,25) if args.quick else SIGMAS
        iterations=(10,100) if args.quick else ITERATIONS
        (root/'config.json').write_text(json.dumps(dict(dataset=dataset,color=color,radii=radii,sigmas=sigmas,iterations=iterations,seed=SEED,repeats=args.repeats,robust=False,line_windows=False,difference_threshold_unit='channel samples; Pixel_gt columns use any channel',difference_map='mean absolute channel difference', variance_ddof=0, paper_style='equal weight per image channel', near_definition='distance to clean Canny <= 2', flat_definition='distance > 5 and max local channel std <= 5'),indent=2))
        test=np.full((32,32,3) if color else (32,32),100,np.float32)
        for fn in (osbf_numba,aosbf_numba): fn(test,2,1,robust=False,line_windows=False)
        records=[]
        for i,(name,clean) in enumerate(natural_cases(dataset)):
            if args.quick and i>0: break
            near,flat=regions(clean)
            clean_lab=rgb2lab(clean/255.) if color else None
            noise=np.random.default_rng([SEED,i]).normal(0,1,clean.shape)
            for sigma in sigmas:
                noisy=np.clip(clean+sigma*noise,0,255).astype(np.float32)
                for r in radii:
                    visual=[]
                    for t in iterations:
                        timings=[[],[]]; outputs=[None,None]
                        order_rng=np.random.default_rng([SEED,i,sigma,r,t])
                        fns=(osbf_numba,aosbf_numba)
                        for _ in range(args.repeats):
                            for j in order_rng.permutation(2):
                                outputs[j],elapsed=timed(fns[j],noisy,r,t,1)
                                timings[j].append(elapsed)
                        a,b=outputs; ta,tb=map(np.median,timings)
                        a=np.clip(a,0,255); b=np.clip(b,0,255)
                        records.append(dict(Dataset=dataset,Image=name,Radius=r,Sigma=sigma,Iterations=t,Seed=SEED,OSBF_Time_s=ta,AOSBF_Time_s=tb,Speedup=ta/tb,**evaluate(clean,a,b,near,flat,clean_lab)))
                        if r in VISUAL_RADII and sigma in VISUAL_SIGMAS and t in VISUAL_ITERATIONS: visual.append((t,a,b))
                    if visual:
                        base=Path(f'r{r}_sigma{sigma}')/f'{name}.png'
                        title=f'{dataset} | {name} | r={r} | sigma={sigma}'
                        montage(clean,noisy,visual,np.s_[:,:],root/'montages'/base,title)
                        region=zoom_roi(np.maximum.reduce([difference_map(a,b) for _,a,b in visual]))
                        montage(clean,noisy,visual,region,root/'zoomed'/base,title+' | highest difference ROI')
                    print(f'{dataset}: {name}, sigma={sigma}, r={r} done',flush=True)
            pd.DataFrame(records).to_csv(root/'partial_results.csv',index=False)
        if not records: raise RuntimeError('No results')
        save_summary(pd.DataFrame(records),root)
        print(f'Results: {root}')

if __name__=='__main__': main()
