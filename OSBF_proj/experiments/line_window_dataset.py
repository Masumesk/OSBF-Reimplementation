from pathlib import Path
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
RESULTS_DIR = ROOT / 'results' / 'exp02_line_set12_fixed_margin' / 'seed42'
RADIUS = 2
SIGMAS = (0, 10, 25, 50)
ITERATIONS = (1, 10, 30, 100)
MARGIN_VALUES = (0.0, 5.0) 
SEED = 42
REPEATS = 3
VISUAL_SIGMAS = (0, 25)
VISUAL_ITERATIONS = (10, 100)
VISUAL_MARGIN_VALUES = MARGIN_VALUES
FAMILIES = {'OSBF': osbf_numba, 'AOSBF': aosbf_numba}
EXTENSIONS = {'.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff'}
cv2.setNumThreads(1)


def edge_map(im):
    return cv2.Canny(np.rint(np.clip(im, 0, 255)).astype(np.uint8), 50, 100, L2gradient=True) > 0


def masks_from_clean(clean):
    edge = edge_map(clean)
    distance = (cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2,
                cv2.DIST_MASK_PRECISE) if edge.any()
                else np.full(clean.shape, np.inf))
    mu = cv2.boxFilter(clean, -1, (5, 5), borderType=cv2.BORDER_REPLICATE)
    mu2 = cv2.boxFilter(clean**2, -1, (5, 5), borderType=cv2.BORDER_REPLICATE)
    flat = (distance > 5) & (np.sqrt(np.maximum(mu2 - mu**2, 0)) <= 5)
    return edge, distance <= 2, flat


def rmse(clean, out, mask=None):
    d = out.astype(np.float64) - clean
    if mask is not None:
        d = d[mask]
    return float(np.sqrt(np.mean(d*d))) if d.size else np.nan


def edge_f1(gt, out):
    pred = edge_map(out)
    if not gt.any():
        return np.nan
    if not pred.any():
        return 0.0
    kernel = np.ones((3, 3), np.uint8)
    p = (pred & (cv2.dilate(gt.astype(np.uint8), kernel) > 0)).sum() / pred.sum()
    r = (gt & (cv2.dilate(pred.astype(np.uint8), kernel) > 0)).sum() / gt.sum()
    return float(2*p*r/(p+r)) if p+r else 0.0


def evaluate(clean, out, masks):
    edge, near, flat = masks
    error = rmse(clean, out)
    return {'PSNR': 20*np.log10(255/error) if error else np.inf,
            'SSIM': structural_similarity(clean, out, data_range=255),
            'RMSE': error, 'Near_edge_RMSE': rmse(clean, out, near),
            'Flat_RMSE': rmse(clean, out, flat), 'Edge_F1_tol1': edge_f1(edge, out),
            'Near_pixels': int(near.sum()), 'Flat_pixels': int(flat.sum())}


def methods():
    for family, fn in FAMILIES.items():
        yield family, family, fn, False, 0.0
        for margin in MARGIN_VALUES:
            yield f'L-{family}_m{margin:g}', family, fn, True, margin


def timed(fn, im, t, line, margin):
    ts = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        out = fn(im, RADIUS, t, robust=False, line_windows=line, line_margin=margin)
        ts.append(time.perf_counter()-start)
    return np.clip(out, 0, 255), float(np.median(ts))


def zoom_roi(clean, edge, size=96):
    h,w = clean.shape
    k = min(size, h, w)
    score = cv2.boxFilter(edge.astype(np.float32), -1, (k,k), normalize=False,
                          borderType=cv2.BORDER_CONSTANT)
    cy,cx = np.unravel_index(np.argmax(score), score.shape)
    y = int(np.clip(cy-k//2, 0, h-k)); x = int(np.clip(cx-k//2, 0, w-k))
    return slice(y,y+k), slice(x,x+k)


def save_montage(by_iteration, family, sigma, roi, path, title):
    keys = ['Clean', family] + [f'L-{family}_m{m:g}' for m in VISUAL_MARGIN_VALUES]
    labels = ['Original image', family] + [f'L-{family} | margin={m:g}' for m in VISUAL_MARGIN_VALUES]
    rows, cols = len(VISUAL_ITERATIONS), len(keys)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6*cols, 3.8*rows), squeeze=False,
                             layout='constrained')
    for row, t in enumerate(VISUAL_ITERATIONS):
        for col, (key, label) in enumerate(zip(keys, labels)):
            ax = axes[row, col]
            ax.imshow(by_iteration[t][key][roi], cmap='gray', vmin=0, vmax=255,
                      interpolation='nearest')
            ax.set_title(label if key == 'Clean' else f'{label}\nt={t}', fontsize=11, pad=8)
            ax.axis('off')
    fig.suptitle(title, fontsize=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


def save_tables_and_plots(df):
    table = RESULTS_DIR/'tables'; table.mkdir(parents=True, exist_ok=True)
    df.to_csv(table/'detailed_results.csv', index=False)
    metrics = ['PSNR','SSIM','RMSE','Near_edge_RMSE','Flat_RMSE','Edge_F1_tol1','Time_s']
    data = df[df.Method != 'Input'].copy()
    
    summary = data.groupby(['Family','Method','Sigma','Iterations'],as_index=False)[metrics].mean()
    summary.to_csv(table/'summary_results.csv', index=False)
    baseline = data[data.Method==data.Family][['Image','Sigma','Iterations','Family']+metrics]
    improved = data[data.Method!=data.Family].merge(baseline,
        on=['Image','Sigma','Iterations','Family'],suffixes=('','_original'),validate='many_to_one')
    for m in metrics:
        improved['Delta_'+m] = improved[m]-improved[m+'_original']
    improved['Runtime_overhead_pct'] = 100*(improved.Time_s/improved.Time_s_original-1)
    improved.to_csv(table/'paired_vs_original.csv',index=False)
    delta_cols = ['Delta_'+m for m in metrics]+['Runtime_overhead_pct']
    improved.groupby(['Family','Method','Sigma','Iterations'],as_index=False)[delta_cols].mean().to_csv(table/'paired_summary.csv',index=False)
    for family in FAMILIES:
        for sigma in SIGMAS:
            sub = summary[(summary.Family==family)&(summary.Sigma==sigma)]
            for metric in metrics:
                if sigma==0 and metric=='PSNR': continue
                fig,ax=plt.subplots(figsize=(7,4))
                for name,g in sub.groupby('Method',sort=False):
                    g=g.sort_values('Iterations'); val=g[metric].replace([np.inf,-np.inf],np.nan)
                    ax.plot(g.Iterations,val,'o-',label=name)
                ax.set(title=f'{family} | Gaussian sigma={sigma}',xlabel='Iterations',ylabel=metric)
                ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
                path=RESULTS_DIR/'plots'/family/f'{metric}_sigma_{sigma}.png'
                path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=140); plt.close(fig)


def main():
    paths = sorted(p for p in DATASET_DIR.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths: raise FileNotFoundError(f'No images in {DATASET_DIR}')
    if len(paths)!=12: print(f'Warning: found {len(paths)} images, expected 12')
    
    test=np.full((32,32),100,np.float32)
    for fn in FAMILIES.values():
        for line in (False, True): fn(test,RADIUS,1,robust=False,line_windows=line)
    records=[]
    for i,path in enumerate(paths):
        clean=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if clean is None: raise ValueError(f'Cannot read {path}')
        clean=clean.astype(np.float32); masks=masks_from_clean(clean)
        roi=zoom_roi(clean,masks[0]); full=(slice(None),slice(None))
        name=str(path.relative_to(DATASET_DIR).with_suffix('')).replace('\\','__').replace('/','__')
        noise=np.random.default_rng([SEED,i]).standard_normal(clean.shape).astype(np.float32)
        for sigma in SIGMAS:
            noisy=np.clip(clean+sigma*noise,0,255).astype(np.float32)
            common={'Image':name,'Sigma':sigma,'Seed':SEED,'Radius':RADIUS}
            records.append(dict(common,Method='Input',Family='Input',Iterations=0,Margin=np.nan,
                                Time_s=0.,**evaluate(clean,noisy,masks)))
            visual_outputs = {}
            for t in ITERATIONS:
                panels={'Clean':clean}
                for method,family,fn,line,margin in methods():
                    out,elapsed=timed(fn,noisy,t,line,margin)
                    records.append(dict(common,Method=method,Family=family,Iterations=t,Margin=margin if line else np.nan,
                                        Time_s=elapsed,**evaluate(clean,out,masks)))
                    if sigma in VISUAL_SIGMAS and t in VISUAL_ITERATIONS:
                        if not line or margin in VISUAL_MARGIN_VALUES:
                            panels[method]=out
                if sigma in VISUAL_SIGMAS and t in VISUAL_ITERATIONS:
                    visual_outputs[t] = panels
            if sigma in VISUAL_SIGMAS:
                for family in FAMILIES:
                    for kind, region in [('montages',full),('zoomed',roi)]:
                        save_montage(visual_outputs, family, sigma, region,
                                     RESULTS_DIR/kind/family/f'sigma_{sigma}'/f'{name}_t10_vs_t100.png',
                                     f'{name} | {family} | sigma={sigma} | r={RADIUS}')
            print(f'{i+1}/{len(paths)} {name} sigma={sigma} done',flush=True)
    save_tables_and_plots(pd.DataFrame(records))
    print(f'Results: {RESULTS_DIR}')

if __name__=='__main__': main()
