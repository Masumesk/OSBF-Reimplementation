from pathlib import Path
import argparse
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity
from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / 'datasets' / 'Set12'
RESULTS_DIR = ROOT / 'results' / 'exp03_approximation_error' / 'seed42'
RADII = (1, 2, 5, 10)
SIGMAS = (0, 10, 25, 50)
SYN_ITERATIONS = (1, 10, 30, 100, 1000)
SET_ITERATIONS = (1, 10, 30, 100)
VISUAL_RADII = (2, 5)
VISUAL_SIGMAS = (0, 25)
VISUAL_ITERATIONS = (10, 100, 1000)
DIFF_MAX = 30.0
SEED = 42
cv2.setNumThreads(1)


def synthetic_cases():
    y, x = np.indices((128, 128), dtype=np.float32)
    for angle in (0, 45, 90):
        theta = np.deg2rad(angle)
        d = -(x-64)*np.sin(theta)+(y-64)*np.cos(theta)
        for width in (1, 2, 3, 4, 5, 7):
            mask = (d >= -width/2) & (d < width/2)
            yield f'line_{width}px_{angle}deg', np.where(mask,200,50).astype(np.float32), mask
    for angle in (0, 15, 30, 45, 60, 90):
        theta = np.deg2rad(angle)
        d = -(x-64)*np.sin(theta)+(y-64)*np.cos(theta)
        yield f'edge_{angle}deg', np.where(d >= 0,200,50).astype(np.float32), None
    d = np.hypot(x-64,y-64)
    yield 'circle', np.where(d <= 32,200,50).astype(np.float32), None
    mask = (d >= 30) & (d < 33)
    yield 'thin_ring', np.where(mask,200,50).astype(np.float32), mask
    yield 'linear_gradient', (50+150*x/127).astype(np.float32), None
    yield 'nonlinear_gradient', (50+150*(x/127)**2).astype(np.float32), None


def natural_cases():
    paths = sorted(p for p in DATASET_DIR.rglob('*') if p.suffix.lower() in {'.png','.bmp','.jpg','.jpeg','.tif','.tiff'})
    if not paths: raise FileNotFoundError(DATASET_DIR)
    if len(paths) != 12: print(f'WARNING: found {len(paths)} images instead of 12; check dataset contents.')
    for p in paths:
        im = cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
        if im is None: raise ValueError(f'Cannot read {p}')
        yield '__'.join(p.relative_to(DATASET_DIR).with_suffix('').parts), im.astype(np.float32), None


def rmse(d, mask=None):
    a = d if mask is None else d[mask]
    return float(np.sqrt(np.mean(a.astype(np.float64)**2))) if a.size else np.nan


def psnr(clean, out):
    e = rmse(out-clean)
    return 20*np.log10(255/e) if e else np.inf


def regions(clean):
    edges = cv2.Canny(np.rint(clean).astype(np.uint8),50,100,L2gradient=True)>0
    dist = cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE) if edges.any() else np.full(clean.shape,np.inf)
    mu = cv2.boxFilter(clean,-1,(5,5),borderType=cv2.BORDER_REPLICATE)
    mu2 = cv2.boxFilter(clean**2,-1,(5,5),borderType=cv2.BORDER_REPLICATE)
    return dist <= 2, (dist > 5)&(np.sqrt(np.maximum(mu2-mu**2,0))<=5)


def timed(fn, im, r, t, repeats):
    times=[]
    for _ in range(repeats):
        start=time.perf_counter()
        out=fn(im,r,t,robust=False,line_windows=False)
        times.append(time.perf_counter()-start)
    return out, float(np.median(times))


def contrast(out, mask, ring):
    if mask is None or not mask.any() or not ring.any(): return np.nan
    return float(100*(out[mask].mean()-out[ring].mean())/150)


def evaluate(clean,a,b,near,flat,mask,ring):
    d=a-b; ad=np.abs(d)
    return dict(Diff_RMSE=rmse(d),Diff_MAE=float(ad.mean()),Diff_Max=float(ad.max()),
                Diff_SSIM=structural_similarity(a,b,data_range=255),
                Diff_gt5_pct=100*float((ad>5).mean()),Diff_gt10_pct=100*float((ad>10).mean()),
                Near_Diff_RMSE=rmse(d,near),Flat_Diff_RMSE=rmse(d,flat),
                OSBF_PSNR=psnr(clean,a),AOSBF_PSNR=psnr(clean,b),
                OSBF_SSIM=structural_similarity(clean,a,data_range=255),AOSBF_SSIM=structural_similarity(clean,b,data_range=255),
                OSBF_Contrast_pct=contrast(a,mask,ring),AOSBF_Contrast_pct=contrast(b,mask,ring))


def montage(clean,noisy,outputs,roi,path,title):
    fig, axes=plt.subplots(len(outputs),5,figsize=(15,3.1*len(outputs)),squeeze=False,layout='constrained')
    for row,(t,a,b) in enumerate(outputs):
        for col,(name,img) in enumerate(zip(('Original','Input','OSBF','AOSBF','Absolute difference'),(clean,noisy,a,b,np.abs(a-b)))):
            ax=axes[row,col]; diff=col==4
            handle=ax.imshow(img[roi],cmap='magma' if diff else 'gray',vmin=0,vmax=DIFF_MAX if diff else 255,interpolation='nearest')
            ax.set_title(f'{name} | t={t}' if col>=2 else name,fontsize=10); ax.axis('off')
    fig.colorbar(handle,ax=axes[:,4].tolist(),shrink=.85,label=f'Intensity difference (clipped at {DIFF_MAX:g})')
    fig.suptitle(title); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=140); plt.close(fig)


def zoom_roi(d,size=80):
    h,w=d.shape; k=min(h,w,size)
    score=cv2.boxFilter(d.astype(np.float32),-1,(k,k),normalize=True,borderType=cv2.BORDER_CONSTANT)
    y,x=np.unravel_index(np.argmax(score),score.shape)
    y=int(np.clip(y-k//2,0,h-k)); x=int(np.clip(x-k//2,0,w-k))
    return slice(y,y+k),slice(x,x+k)


def profiles(outputs,clean,noisy,name,path):
    if not name.startswith('line_') or not name.endswith(('0deg','90deg')) or name.endswith('45deg'): return
    # Horizontal line: average over columns; vertical line: average over rows.
    axis=1 if name.endswith('_0deg') else 0
    def p(im): return im[16:-16,16:-16].mean(axis=axis)
    fig,axes=plt.subplots(1,len(outputs),figsize=(5*len(outputs),3.5),squeeze=False,layout='constrained')
    for ax,(t,a,b) in zip(axes[0],outputs):
        for label,im in [('Original',clean),('Input',noisy),('OSBF',a),('AOSBF',b)]: ax.plot(p(im),label=label)
        ax.set(title=f't={t}',xlabel='Position in central ROI',ylabel='Intensity',ylim=(0,255)); ax.legend(fontsize=8); ax.grid(alpha=.2)
    path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=140); plt.close(fig)


def save_summary(df,root):
    table=root/'tables'; table.mkdir(parents=True,exist_ok=True)
    df.to_csv(table/'detailed_results.csv',index=False)
    metrics=[c for c in df.select_dtypes(include='number').columns if c not in ('Radius','Sigma','Iterations','Seed')]
    summary=df.groupby(['Dataset','Radius','Sigma','Iterations'],as_index=False)[metrics].mean()
    summary.to_csv(table/'summary_results.csv',index=False)
    df.sort_values('Diff_RMSE',ascending=False).to_csv(table/'largest_differences.csv',index=False)
    for (dataset,sigma),g in summary.groupby(['Dataset','Sigma']):
        for metric in ('Diff_RMSE','Diff_gt10_pct','Diff_SSIM','Near_Diff_RMSE','Flat_Diff_RMSE','Speedup'):
            fig,ax=plt.subplots(figsize=(7,4))
            for r,part in g.groupby('Radius'):
                part=part.sort_values('Iterations'); ax.plot(part.Iterations,part[metric],'o-',label=f'r={r}')
            ax.set(xscale='log',xlabel='Iterations',ylabel=metric,title=f'{dataset} | sigma={sigma}'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
            p=root/'plots'/dataset/f'{metric}_sigma_{sigma}.png'; p.parent.mkdir(parents=True,exist_ok=True); fig.savefig(p,dpi=140); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--dataset',choices=('synthetic','set12','both'),default='both'); parser.add_argument('--quick',action='store_true'); parser.add_argument('--repeats',type=int,default=3); args=parser.parse_args()
    if args.repeats < 1: parser.error('--repeats must be positive')
    root=RESULTS_DIR/('quick' if args.quick else 'full')/args.dataset
    test=np.full((32,32),100,np.float32)
    for fn in (osbf_numba,aosbf_numba): fn(test,2,1,robust=False,line_windows=False)
    records=[]
    for dataset in (('synthetic','set12') if args.dataset=='both' else (args.dataset,)):
        cases=synthetic_cases() if dataset=='synthetic' else natural_cases()
        for i,(name,clean,feature) in enumerate(cases):
            if args.quick and ((dataset=='synthetic' and name!='line_5px_90deg') or (dataset=='set12' and i>0)): continue
            near,flat=regions(clean); mask=ring=None
            if feature is not None:
                roi=np.zeros_like(feature); roi[16:-16,16:-16]=True
                dist=cv2.distanceTransform((~feature).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
                mask=feature&roi; ring=(~feature)&roi&(dist<=4)
            # Synthetic uses same seed as Experiment 02 to reproduce the earlier line.
            rng=np.random.default_rng(SEED if dataset=='synthetic' else [SEED,i])
            noise=rng.normal(0,1,clean.shape)
            for sigma in ((25,) if args.quick else SIGMAS):
                noisy=np.clip(clean+sigma*noise,0,255).astype(np.float32)
                for r in ((2,) if args.quick else RADII):
                    iterations=SYN_ITERATIONS if dataset=='synthetic' else SET_ITERATIONS
                    if args.quick: iterations=tuple(t for t in iterations if t in (10,100,1000))
                    visual=[]
                    for t in iterations:
                        a,ta=timed(osbf_numba,noisy,r,t,args.repeats); b,tb=timed(aosbf_numba,noisy,r,t,args.repeats)
                        records.append(dict(Dataset=dataset,Image=name,Radius=r,Sigma=sigma,Iterations=t,Seed=SEED,OSBF_Time_s=ta,AOSBF_Time_s=tb,Speedup=ta/tb,**evaluate(clean,a,b,near,flat,mask,ring)))
                        if r in VISUAL_RADII and sigma in VISUAL_SIGMAS and t in VISUAL_ITERATIONS: visual.append((t,a,b))
                    if visual:
                        base=Path(dataset)/f'r{r}_sigma{sigma}'/f'{name}.png'; title=f'{name} | r={r} | sigma={sigma}'
                        montage(clean,noisy,visual,np.s_[:,:],root/'montages'/base,title)
                        region=zoom_roi(np.maximum.reduce([np.abs(a-b) for _,a,b in visual]))
                        montage(clean,noisy,visual,region,root/'zoomed'/base,title+' | highest difference ROI')
                        profiles(visual,clean,noisy,name,root/'profiles'/base)
                    print(f'{dataset}: {name}, sigma={sigma}, r={r} done',flush=True)
            # Preserve completed records if a long run is interrupted.
            root.mkdir(parents=True,exist_ok=True); pd.DataFrame(records).to_csv(root/'partial_results.csv',index=False)
    if not records: raise RuntimeError('No results')
    save_summary(pd.DataFrame(records),root); print(f'Results: {root}')

if __name__=='__main__': main()
