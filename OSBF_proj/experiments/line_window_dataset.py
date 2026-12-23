from pathlib import Path
import time
import argparse
import json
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
RESULTS_ROOT = ROOT / 'results' / 'exp02_line_natural_compact' / 'seed42'
RADIUS = 2
SIGMAS = (0, 10, 25, 50)
ITERATIONS = (1, 10, 30, 100)
MARGIN_VALUES = (0.0, 5.0) 
SEED = 42
REPEATS = 3
VISUAL_SIGMAS = (0, 25)
VISUAL_ITERATIONS = ITERATIONS
VISUAL_MARGIN_VALUES = MARGIN_VALUES
FAMILIES = {'OSBF': osbf_numba, 'AOSBF': aosbf_numba}
EXTENSIONS = {'.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff'}
cv2.setNumThreads(1)


def edge_map(im):
    if im.ndim == 3:
        return np.logical_or.reduce([edge_map(im[..., c]) for c in range(3)])
    return cv2.Canny(np.rint(np.clip(im, 0, 255)).astype(np.uint8), 50, 100,
                     L2gradient=True) > 0


def masks_from_clean(clean):
    edge = edge_map(clean)
    distance = (cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2,
                                      cv2.DIST_MASK_PRECISE) if edge.any()
                else np.full(clean.shape[:2], np.inf))
    mu = cv2.boxFilter(clean, -1, (5, 5), borderType=cv2.BORDER_REPLICATE)
    mu2 = cv2.boxFilter(clean**2, -1, (5, 5), borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(mu2 - mu**2, 0))
    if clean.ndim == 3:
        std = std.max(axis=-1)
    flat = (distance > 5) & (std <= 5)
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


def evaluate(clean, out, masks, clean_lab=None):
    edge, near, flat = masks
    error = rmse(clean, out)
    scores = {'PSNR': 20*np.log10(255/error) if error else np.inf,
            'SSIM': structural_similarity(clean, out, data_range=255, channel_axis=-1 if clean.ndim == 3 else None),
            'RMSE': error, 'Near_edge_RMSE': rmse(clean, out, near),
            'Flat_RMSE': rmse(clean, out, flat), 'Edge_F1_tol1': edge_f1(edge, out),
            'Near_pixels': int(near.sum()), 'Flat_pixels': int(flat.sum())}
    if clean_lab is not None:
        de = deltaE_ciede2000(clean_lab, rgb2lab(out / 255.0))
        scores.update(DeltaE00_mean=float(de.mean()), DeltaE00_p95=float(np.percentile(de, 95)))
    return scores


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
    h,w = clean.shape[:2]
    k = min(size, h, w)
    score = cv2.boxFilter(edge.astype(np.float32), -1, (k,k), normalize=False,
                          borderType=cv2.BORDER_CONSTANT)
    cy,cx = np.unravel_index(np.argmax(score), score.shape)
    y = int(np.clip(cy-k//2, 0, h-k)); x = int(np.clip(cx-k//2, 0, w-k))
    return slice(y,y+k), slice(x,x+k)


def save_montage(by_iteration, family, sigma, roi, path, title):
    keys = [family] + [f'L-{family}_m{m:g}' for m in VISUAL_MARGIN_VALUES]
    labels = [family] + [f'L-{family} | margin={m:g}' for m in VISUAL_MARGIN_VALUES]
    rows, cols = len(VISUAL_ITERATIONS)+1, len(keys)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6*cols, 3.8*rows),
                             squeeze=False, layout='constrained')
    for ax in axes.flat:
        ax.axis('off')
    def show(ax, im, label):
        im = im[roi]
        if im.ndim == 3:
            ax.imshow(np.clip(im / 255.0, 0, 1), interpolation='nearest')
        else:
            ax.imshow(im, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(label, fontsize=11, pad=8)
    first = by_iteration[VISUAL_ITERATIONS[0]]
    show(axes[0, 0], first['Clean'], 'Original image')
    show(axes[0, 1], first['Input'], 'Input')
    for row, t in enumerate(VISUAL_ITERATIONS, 1):
        for col, (key, label) in enumerate(zip(keys, labels)):
            show(axes[row, col], by_iteration[t][key], f'{label} | t={t}')
    fig.suptitle(title, fontsize=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


def save_tables_and_plots(df, RESULTS_DIR, dataset):
    table = RESULTS_DIR/'tables'; table.mkdir(parents=True, exist_ok=True)
    df.to_csv(table/'detailed_results.csv', index=False)
    metrics = ['PSNR','SSIM','RMSE','Near_edge_RMSE','Flat_RMSE','Edge_F1_tol1','Time_s']
    if dataset == 'BSDS20':
        metrics += ['DeltaE00_mean', 'DeltaE00_p95']
    data = df[df.Method != 'Input'].copy()
    summary = data.groupby(['Family','Method','Sigma','Iterations'],as_index=False)[metrics].mean()
    summary.to_csv(table/'summary_results.csv', index=False)
    baseline = data[data.Method==data.Family][['Image','Sigma','Iterations','Family']+metrics]
    improved = data[data.Method!=data.Family].merge(baseline,
        on=['Image','Sigma','Iterations','Family'],suffixes=('','_original'),validate='many_to_one')
    for m in metrics:
        improved['Delta_'+m] = improved[m].where(np.isfinite(improved[m]))-improved[m+'_original'].where(np.isfinite(improved[m+'_original']))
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
                ax.set(title=f'{dataset} | {family} | Gaussian sigma={sigma}',xlabel='Iterations',ylabel=metric)
                ax.set_xscale('log'); ax.set_xticks(ITERATIONS, [str(t) for t in ITERATIONS])
                ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
                path=RESULTS_DIR/'plots'/family/f'{metric}_sigma_{sigma}.png'
                path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=140); plt.close(fig)


def run_dataset(dataset, quick=False):
    color = DATASETS[dataset]
    DATASET_DIR = ROOT / 'datasets' / dataset
    RESULTS_DIR = (RESULTS_ROOT / 'quick' if quick else RESULTS_ROOT) / dataset
    paths = sorted(p for p in DATASET_DIR.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths: raise FileNotFoundError(f'No images in {DATASET_DIR}')
    expected = 20 if color else 12
    if len(paths)!=expected: print(f'Warning: found {len(paths)} images, expected {expected}')
    if quick: paths = paths[:1]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / 'config.json').write_text(json.dumps(dict(dataset=dataset, color=color, radius=RADIUS, sigmas=SIGMAS, iterations=ITERATIONS, margins=MARGIN_VALUES, seed=SEED, repeats=REPEATS, visual_sigmas=VISUAL_SIGMAS, visual_iterations=VISUAL_ITERATIONS, images=[str(p.relative_to(DATASET_DIR)) for p in paths], edge_definition='union of channel Canny' if color else 'grayscale Canny', flat_definition='distance > 5 and maximum channel local std <= 5', noise='independent Gaussian samples per channel, shared across methods and scaled across sigma'), indent=2), encoding='utf-8')
    test=np.full((32,32,3) if color else (32,32),100,np.float32)
    for fn in FAMILIES.values():
        for line in (False, True): fn(test,RADIUS,1,robust=False,line_windows=line)
    records=[]
    for i,path in enumerate(paths):
        clean=cv2.imread(str(path),cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
        if clean is None: raise ValueError(f'Cannot read {path}')
        if color: clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        clean=clean.astype(np.float32); masks=masks_from_clean(clean)
        clean_lab = rgb2lab(clean / 255.0) if color else None
        roi=zoom_roi(clean,masks[0]); full=(slice(None),slice(None))
        name=str(path.relative_to(DATASET_DIR).with_suffix('')).replace('\\','__').replace('/','__')
        # Same standardized noise realization across levels and methods.
        noise=np.random.default_rng([SEED,i]).standard_normal(clean.shape).astype(np.float32)
        for sigma in SIGMAS:
            noisy=np.clip(clean+sigma*noise,0,255).astype(np.float32)
            common={'Dataset':dataset,'Image':name,'Sigma':sigma,'Seed':SEED,'Radius':RADIUS}
            records.append(dict(common,Method='Input',Family='Input',Iterations=0,Margin=np.nan,
                                Time_s=0.,**evaluate(clean,noisy,masks,clean_lab)))
            visual_outputs = {}
            for t in ITERATIONS:
                panels={'Clean':clean, 'Input':noisy}
                for method,family,fn,line,margin in methods():
                    out,elapsed=timed(fn,noisy,t,line,margin)
                    records.append(dict(common,Method=method,Family=family,Iterations=t,Margin=margin if line else np.nan,
                                        Time_s=elapsed,**evaluate(clean,out,masks,clean_lab)))
                    if sigma in VISUAL_SIGMAS and t in VISUAL_ITERATIONS:
                        if not line or margin in VISUAL_MARGIN_VALUES:
                            panels[method]=out
                if sigma in VISUAL_SIGMAS and t in VISUAL_ITERATIONS:
                    visual_outputs[t] = panels
            if sigma in VISUAL_SIGMAS:
                for family in FAMILIES:
                    for kind, region in [('montages',full),('zoomed',roi)]:
                        save_montage(visual_outputs, family, sigma, region,
                                     RESULTS_DIR/kind/family/f'sigma_{sigma}'/f'{name}_all_iterations.png',
                                     f'{dataset} | {name} | {family} | sigma={sigma} | r={RADIUS}')
            print(f'{i+1}/{len(paths)} {name} sigma={sigma} done',flush=True)
    save_tables_and_plots(pd.DataFrame(records), RESULTS_DIR, dataset)
    print(f'Results: {RESULTS_DIR}')

def main():
    parser = argparse.ArgumentParser(description='Line windows on natural grayscale and RGB images')
    parser.add_argument('--dataset', choices=['set12', 'bsds20', 'both'], default='both')
    parser.add_argument('--quick', action='store_true', help='First image per dataset; separate output')
    args = parser.parse_args()
    for dataset in DATASETS:
        if args.dataset in ('both', dataset.lower()):
            run_dataset(dataset, args.quick)

if __name__=='__main__': main()
