import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba

cv2.setNumThreads(1)
SIZE = 128
RADIUS = 2
WIDTHS = (1, 2, 3, 5)
ANGLES = (0, 45, 90)
ITERATIONS = (1, 10, 100, 1000)
SIGMAS = (0, 25)
SEED = 42
BACKGROUND = 50.0
FOREGROUND = 200.0
TIMING_REPEATS = 3

ROI_MARGIN = 16
ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / 'results' / 'exp02_thin_structures' / f'seed{SEED}'
FAMILIES = {'OSBF': osbf_numba, 'AOSBF': aosbf_numba}


def make_cases():
    y, x = np.indices((SIZE, SIZE), dtype=np.float32)
    center = SIZE // 2
    for angle in ANGLES:
        theta = np.deg2rad(angle)
        distance = -(x-center)*np.sin(theta) + (y-center)*np.cos(theta)
        for width in WIDTHS:
            mask = (distance >= -width/2) & (distance < width/2)
            clean = np.where(mask, FOREGROUND, BACKGROUND).astype(np.float32)
            yield f'line_{width}px_{angle}deg', clean, {'Line': mask}, width, angle

    scale = SIZE / 128
    def pos(x, y):
        return int(round(x*scale)), int(round(y*scale))
    def blank():
        return np.zeros((SIZE, SIZE), np.uint8)
    masks = {}
    m = blank(); cv2.line(m, pos(25, 26), pos(100, 26), 1, 1, cv2.LINE_8); masks['Line_1px'] = m.astype(bool)
    m = blank(); a,b=pos(25, 40); c,d=pos(100,40); m[b:b+2,a:c+1]=1; masks['Line_2px'] = m.astype(bool)
    m = blank()
    for x0 in (30, 45, 60, 75, 90):
        a,b=pos(x0,59); m[b,a]=1
    masks['Dots_1px'] = m.astype(bool)
    m = blank()
    for x0 in (30, 45, 60, 75, 90):
        a,b=pos(x0,73); m[b:b+2,a:a+2]=1
    masks['Dots_2px'] = m.astype(bool)
    m = blank(); cv2.putText(m, 'OSBF', pos(32, 100), cv2.FONT_HERSHEY_SIMPLEX, .45*scale, 1, 1, cv2.LINE_8); masks['Small_text'] = m.astype(bool)
    foreground = np.logical_or.reduce(list(masks.values()))
    clean = np.where(foreground, FOREGROUND, BACKGROUND).astype(np.float32)
    yield 'mixed_details', clean, masks, None, None


def make_roi(shape):
    roi = np.zeros(shape, bool)
    margin = ROI_MARGIN
    if not 0 < margin < min(shape)//2:
        raise ValueError('ROI_MARGIN must leave a nonempty central ROI')
    roi[margin:-margin, margin:-margin] = True
    return roi


def distance_to(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def rmse(clean, result, mask):
    d = (result[mask] - clean[mask]).astype(np.float64)
    return float(np.sqrt(np.mean(d*d))) if d.size else np.nan


def make_masks(features, roi):
    foreground = np.logical_or.reduce(list(features.values()))
    flat = roi & (distance_to(foreground) > 5)
    regions = {}
    for name, mask in features.items():
        # Use the nearby background to detect halos / spreading of a line.
        ring = roi & ~foreground & (distance_to(mask) <= RADIUS + 2)
        regions[name] = (roi & mask, ring)
    return flat, regions


def feature_metrics(clean, result, mask, ring):
    contrast = float(result[mask].mean() - result[ring].mean()) if mask.any() and ring.any() else np.nan
    predicted = result >= (BACKGROUND + FOREGROUND)/2
    tp = int((predicted & mask).sum())
    fp = int((predicted & ring).sum())
    n = int(mask.sum())
    return dict(Feature_pixels=n,
                Contrast_retention_pct=100*contrast/(FOREGROUND-BACKGROUND),
                Structure_RMSE=rmse(clean, result, mask),
                Near_background_RMSE=rmse(clean, result, ring),
                Recall_pct=100*tp/n if n else np.nan,
                Local_precision_pct=100*tp/(tp+fp) if tp+fp else np.nan,
                Local_area_ratio=(tp+fp)/n if n else np.nan)


def global_metrics(clean, result, flat):
    m = ROI_MARGIN
    a = clean[m:-m, m:-m]
    b = result[m:-m, m:-m]
    return dict(PSNR=peak_signal_noise_ratio(a,b,data_range=255) if not np.array_equal(a,b) else np.inf,
                SSIM=structural_similarity(a,b,data_range=255),
                Flat_RMSE=rmse(clean,result,flat))


def baseline_methods():
    k=2*RADIUS+1
    return {
        'Box': lambda im: cv2.boxFilter(im,-1,(k,k),normalize=True,borderType=cv2.BORDER_REPLICATE),
        'Gaussian': lambda im: cv2.GaussianBlur(im,(k,k),1.,borderType=cv2.BORDER_REPLICATE),
        'Median': lambda im: cv2.medianBlur(im,5),
        'Bilateral': lambda im: cv2.bilateralFilter(im,5,40,3,borderType=cv2.BORDER_REPLICATE),
    }


def timed(fn, im):
    times=[]
    for _ in range(TIMING_REPEATS):
        start=time.perf_counter(); out=fn(im); times.append(time.perf_counter()-start)
    return np.clip(out,0,255), float(np.median(times))


def save_montage(clean, noisy, outputs, case, sigma):
    fig, axes = plt.subplots(3, len(ITERATIONS)+1, figsize=(3*(len(ITERATIONS)+1),9), squeeze=False)
    for ax in axes.flat: ax.axis('off')
    panels = [(axes[0,0],'Clean',clean),(axes[0,1],'Input',noisy)]
    for row, family in enumerate(FAMILIES,1):
        panels.append((axes[row,0], 'Input', noisy))
        for col,t in enumerate(ITERATIONS,1):
            panels.append((axes[row,col],f'{family} | t={t}',outputs[family,t]))
    for ax,title,im in panels:
        ax.imshow(im,cmap='gray',vmin=0,vmax=255,interpolation='nearest'); ax.set_title(title)
    fig.suptitle(f'{case} | Gaussian sigma={sigma} | r={RADIUS}')
    fig.tight_layout()
    path=RESULTS_DIR/'montages'/f'sigma_{sigma}'/f'{case}.png'
    path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=150); plt.close(fig)


def save_profile(clean,noisy,outputs,case,sigma,angle):
    if angle not in (0,90): return
    
    m=ROI_MARGIN; c=SIZE//2
    def profile(im):
        return (im[:,m:-m].mean(axis=1) if angle==0 else im[m:-m,:].mean(axis=0))[c-12:c+13]
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True,squeeze=False)
    for ax,family in zip(axes.flat,FAMILIES):
        ax.plot(range(-12,13),profile(clean),label='Clean',color='black',linewidth=2)
        if sigma: ax.plot(range(-12,13),profile(noisy),label='Noisy',alpha=.6)
        for t in ITERATIONS: ax.plot(range(-12,13),profile(outputs[family,t]),label=f't={t}')
        ax.set(title=family,xlabel='Offset across line (px)',ylabel='Intensity'); ax.grid(alpha=.25); ax.legend()
    fig.suptitle(f'{case} | sigma={sigma}'); fig.tight_layout()
    path=RESULTS_DIR/'profiles'/f'sigma_{sigma}'/f'{case}.png'
    path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=150); plt.close(fig)


def save_plots(features, glob):
    path=RESULTS_DIR/'plots'; path.mkdir(parents=True,exist_ok=True)
    fm=features[features.Method.isin(FAMILIES)]
    gm=glob[glob.Method.isin(FAMILIES)]
    for sigma in SIGMAS:
       
        for metric in ('Contrast_retention_pct','Structure_RMSE','Recall_pct','SSIM','Flat_RMSE','Time_s'):
            source=gm if metric in ('SSIM','Flat_RMSE','Time_s') else fm
            subset=source[(source.Sigma==sigma)&source.Width.notna()]
            fig,axes=plt.subplots(2,len(ANGLES),figsize=(4.5*len(ANGLES),7),squeeze=False,sharey=True)
            for row,family in enumerate(FAMILIES):
                for col,angle in enumerate(ANGLES):
                    ax=axes[row,col]
                    for width in WIDTHS:
                        p=subset[(subset.Method==family)&(subset.Angle==angle)&(subset.Width==width)].sort_values('Iterations')
                        ax.plot(p.Iterations,p[metric],marker='o',label=f'{width} px')
                    ax.set_xscale('log'); ax.set_xticks(ITERATIONS, [str(t) for t in ITERATIONS]); ax.set_title(f'{family} | {angle} deg'); ax.grid(alpha=.3)
                    ax.set_xlabel('Iterations'); ax.set_ylabel(metric); ax.legend()
            fig.suptitle(f'{metric} | sigma={sigma} | r={RADIUS}'); fig.tight_layout(); fig.savefig(path/f'{metric}_sigma_{sigma}.png',dpi=180); plt.close(fig)
        subset=fm[(fm.Sigma==sigma)&(fm.Case=='mixed_details')]
        fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True,squeeze=False)
        for ax,family in zip(axes.flat,FAMILIES):
            for name,p in subset[subset.Method==family].groupby('Feature'):
                p=p.sort_values('Iterations'); ax.plot(p.Iterations,p.Contrast_retention_pct,marker='o',label=name)
            ax.set_xscale('log'); ax.set_xticks(ITERATIONS,[str(t) for t in ITERATIONS]); ax.set(title=family,xlabel='Iterations',ylabel='Contrast retention (%)'); ax.grid(alpha=.3); ax.legend()
        fig.suptitle(f'Mixed details | sigma={sigma}'); fig.tight_layout(); fig.savefig(path/f'Mixed_contrast_sigma_{sigma}.png',dpi=180); plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True,exist_ok=True)
    tables=RESULTS_DIR/'tables'; tables.mkdir(exist_ok=True)
    baselines=baseline_methods()
    sample=np.full((64,64),BACKGROUND,np.float32)
    for fn in FAMILIES.values(): fn(sample,RADIUS,1,robust=False) 
    for fn in baselines.values(): fn(sample)
    roi=make_roi((SIZE,SIZE)); feature_rows=[]; global_rows=[]
    for case,clean,features,width,angle in make_cases():
        flat,regions=make_masks(features,roi)
        for sigma in SIGMAS:
            rng=np.random.default_rng(SEED)
            noisy=np.clip(clean+rng.normal(0,sigma,clean.shape).astype(np.float32),0,255)
            outputs={}
            def record(name,t,result,elapsed):
                meta=dict(Case=case,Width=width,Angle=angle,Sigma=sigma,Seed=SEED,Radius=RADIUS,Method=name,Iterations=t)
                global_rows.append({**meta,**global_metrics(clean,result,flat),'Time_s':elapsed})
                for feature,(mask,ring) in regions.items():
                    feature_rows.append({**meta,'Feature':feature,**feature_metrics(clean,result,mask,ring)})
            record('Input',0,noisy,0.)
            for name,fn in baselines.items():
                result,elapsed=timed(fn,noisy); record(name,1,result,elapsed)
            for t in ITERATIONS:
                for family,fn in FAMILIES.items():
                    result,elapsed=timed(lambda im,fn=fn,t=t:fn(im,RADIUS,t,robust=False),noisy)
                    record(family,t,result,elapsed); outputs[family,t]=result
            save_montage(clean,noisy,outputs,case,sigma)
            save_profile(clean,noisy,outputs,case,sigma,angle)
            print(f'{case} | sigma={sigma} | saved',flush=True)
    f=pd.DataFrame(feature_rows); g=pd.DataFrame(global_rows)
    f.to_csv(tables/'structure_results.csv',index=False); g.to_csv(tables/'global_results.csv',index=False)
    save_plots(f,g)
    focus=f[(f.Sigma==0)&(f.Angle==90)&(f.Method.isin(FAMILIES))]
    print('\nClean vertical lines: contrast retention (%)')
    print(focus.pivot(index=['Method','Width'],columns='Iterations',values='Contrast_retention_pct').round(2).to_string())
    print('\nSaved to:',RESULTS_DIR)


if __name__=='__main__':
    main()
