import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.color import rgb2lab, deltaE_ciede2000
from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba

cv2.setNumThreads(1)
RADIUS = 2
ITERATIONS = (1, 10, 30)
SEED = 42
REPEATS = 3
ROOT = Path(__file__).resolve().parents[2]
NOISE_SETTINGS = [('Gaussian', s) for s in (10, 25, 50)] + [('Impulse', p) for p in (.05, .20, .40)]
DATASETS = {'Set12': (ROOT/'datasets'/'Set12', False, 12),
            'BSDS20': (ROOT/'datasets'/'BSDS20', True, 20)}
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
RESULTS_ROOT = ROOT/'results'/'exp01_noise_baseline_v2'/f'seed{SEED}'
ZOOM_REGIONS = {'Set12': {'01': (.25, .75, .15, .75)}, 'BSDS20': {}}
MONTAGE_ORDER = ['Clean', 'Noisy', 'Box', 'Gaussian', 'Median', 'Bilateral',
                 'OSBF_1', 'AOSBF_1', 'OSBF_10', 'AOSBF_10', 'OSBF_30', 'AOSBF_30']
PLOT_GROUPS = {
    'comparison': ['Noisy', 'Box', 'Gaussian', 'Median', 'Bilateral', 'OSBF_10', 'AOSBF_10'],
    'iterations_OSBF': ['Noisy', 'OSBF_1', 'OSBF_10', 'OSBF_30'],
    'iterations_AOSBF': ['Noisy', 'AOSBF_1', 'AOSBF_10', 'AOSBF_30'],
}
STYLES = {
    'Noisy': dict(color='0.45', marker='x', linestyle=':'),
    'Box': dict(color='tab:purple', marker='s'),
    'Gaussian': dict(color='tab:brown', marker='^'),
    'Median': dict(color='tab:green', marker='D'),
    'Bilateral': dict(color='tab:red', marker='v'),
}
for t, color in zip(ITERATIONS, ['tab:orange', 'tab:blue', 'tab:cyan']):
    STYLES[f'OSBF_{t}'] = dict(color=color, marker='o', linestyle='-')
    STYLES[f'AOSBF_{t}'] = dict(color=color, marker='s', linestyle='--', markerfacecolor='none')
LABELS = {'Clean': 'Original'}
for family in ('OSBF', 'AOSBF'):
    for t in ITERATIONS:
        LABELS[f'{family}_{t}'] = f'{family} | t={t}'


def add_noise(image, noise_type, level, rng):
    if noise_type == 'Gaussian':
        noise = rng.normal(0, level, image.shape).astype(np.float32)
        return np.clip(image + noise, 0, 255)
    if noise_type != 'Impulse':
        raise ValueError(noise_type)
    random_map = rng.random(image.shape[:2])
    noisy = image.copy()
    noisy[random_map < level / 2] = 0
    noisy[random_map >= 1 - level / 2] = 255
    return noisy


def read_image(path, color):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(f'Cannot read {path}')
    if color:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return im.astype(np.float32)


def evaluate(clean, result, clean_lab=None):
    result = np.clip(result, 0, 255)
    color = clean.ndim == 3
    error = clean.astype(np.float64) - result.astype(np.float64)
    scores = {'PSNR': float(peak_signal_noise_ratio(clean, result, data_range=255)),
              'SSIM': float(structural_similarity(clean, result, data_range=255,
                                                   channel_axis=-1 if color else None)),
              'RMSE': float(np.sqrt(np.mean(error**2)))}
    if color:
        if clean_lab is None:
            clean_lab = rgb2lab(clean / 255.0)
        de = deltaE_ciede2000(clean_lab, rgb2lab(result / 255.0))
        scores['DeltaE00_mean'] = float(np.mean(de))
        scores['DeltaE00_p95'] = float(np.percentile(de, 95))
    return scores


def get_methods():
    k = 2*RADIUS+1
    methods = {
        'Box': lambda im: cv2.boxFilter(im, -1, (k,k), normalize=True, borderType=cv2.BORDER_REPLICATE),
        'Gaussian': lambda im: cv2.GaussianBlur(im, (k,k), sigmaX=1., borderType=cv2.BORDER_REPLICATE),
        'Median': lambda im: cv2.medianBlur(im, 5),
        'Bilateral': lambda im: cv2.bilateralFilter(im, d=5, sigmaColor=40, sigmaSpace=3, borderType=cv2.BORDER_REPLICATE),
    }
    for t in ITERATIONS:
        methods[f'OSBF_{t}'] = lambda im,t=t: osbf_numba(im, RADIUS, t, robust=False, line_windows=False)
        methods[f'AOSBF_{t}'] = lambda im,t=t: aosbf_numba(im, RADIUS, t, robust=False, line_windows=False)
    return methods


def timed(method, image, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = method(image)
        times.append(time.perf_counter()-start)
    return result, float(np.median(times))


def choose_crop(clean, dataset, stem):
    if stem in ZOOM_REGIONS[dataset]:
        a,b,c,d = ZOOM_REGIONS[dataset][stem]
        h,w = clean.shape[:2]
        return (slice(int(a*h),int(b*h)), slice(int(c*w),int(d*w)))
    gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY) if clean.ndim == 3 else clean
    edge = cv2.Canny(np.rint(gray).astype(np.uint8), 50, 100, L2gradient=True)
    h,w = gray.shape
    k = min(96,h,w)
    score = cv2.boxFilter((edge>0).astype(np.float32), -1, (k,k), normalize=False,
                          borderType=cv2.BORDER_CONSTANT)
    y,x = np.unravel_index(np.argmax(score), score.shape)
    y=int(np.clip(y-k//2,0,h-k)); x=int(np.clip(x-k//2,0,w-k))
    return (slice(y,y+k),slice(x,x+k))


def save_montage(images, title, path, crop=None):
    fig, axes = plt.subplots(3, 4, figsize=(15, 11), layout='constrained')
    fig.suptitle(title, fontsize=15)
    for ax, name in zip(axes.flat, MONTAGE_ORDER):
        image = np.clip(images[name], 0, 255)
        if crop is not None:
            image = image[crop]
        if image.ndim == 3:
            ax.imshow(image / 255., interpolation='nearest')
        else:
            ax.imshow(image, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(LABELS.get(name, name), fontsize=12)
        ax.axis('off')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_plots(summary, out, dataset, metrics):
    for folder, names in PLOT_GROUPS.items():
        directory = out/'plots'/folder
        directory.mkdir(parents=True, exist_ok=True)
        for noise_type in ('Gaussian','Impulse'):
            sub = summary[summary.Noise == noise_type]
            for metric in metrics:
                fig, ax = plt.subplots(figsize=(9,5.5))
                for name in names:
                    if name == 'Noisy' and metric == 'Time':
                        continue
                    g = sub[sub.Method == name].sort_values('Level')
                    values = g[metric].replace([np.inf,-np.inf],np.nan)
                    if metric == 'Time':
                        values = values*1000
                    ax.plot(g.Level, values, label=LABELS.get(name,name), linewidth=1.7, **STYLES[name])
                levels=sorted(sub.Level.unique())
                ax.set_xticks(levels)
                ax.set_xticklabels([f'{v:g}' if noise_type=='Gaussian' else f'{v:.0%}' for v in levels])
                ax.set_xlabel('Noise sigma' if noise_type=='Gaussian' else 'Impulse noise probability')
                ax.set_ylabel({'PSNR':'PSNR (dB)','Time':'Runtime (ms)', 'DeltaE00_mean':'Mean CIEDE2000'}.get(metric,metric))
                ax.set_title(f'{dataset} | {noise_type} | {metric} | r={RADIUS}')
                ax.grid(alpha=.3); ax.legend(ncol=2); fig.tight_layout()
                fig.savefig(directory/f'{noise_type}_{metric}.png',dpi=180)
                plt.close(fig)


def run_dataset(dataset, repeats, visuals=True, limit=None):
    directory,color,expected = DATASETS[dataset]
    paths=sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f'No images in {directory}')
    if len(paths)!=expected:
        print(f'WARNING: {dataset} has {len(paths)} images, expected {expected}. All are included.')
    if limit is not None:
        paths=paths[:limit]
    out=RESULTS_ROOT/dataset if limit is None else RESULTS_ROOT/'quick'/dataset
    tables=out/'tables'; tables.mkdir(parents=True,exist_ok=True)
    methods=get_methods(); records=[]; rois=[]
    sample=np.full((64,64,3) if color else (64,64),100,np.float32)
    for method in methods.values():
        method(sample)
    config={'dataset':dataset,'color_mode':'RGB' if color else 'grayscale','images':[p.name for p in paths],
            'radius':RADIUS,'iterations':ITERATIONS,'seed':SEED,'repeats':repeats,
            'noise_settings':NOISE_SETTINGS,'impulse_mask':'shared across RGB channels',
            'gaussian_noise':'independent across channels','robust':False,'line_windows':False,
            'opencv_threads':cv2.getNumThreads(),'visuals':visuals,
            'timing':'median seconds; filter only; excludes metrics and rendering'}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    for index,path in enumerate(paths):
        clean=read_image(path,color); lab=rgb2lab(clean/255.) if color else None
        crop=choose_crop(clean,dataset,path.stem)
        rois.append({'Image':path.name,'y0':crop[0].start,'y1':crop[0].stop,'x0':crop[1].start,'x1':crop[1].stop})
        for noise_type,level in NOISE_SETTINGS:
            rng=np.random.default_rng([SEED,index])
            noisy=add_noise(clean,noise_type,level,rng)
            images={'Clean':clean,'Noisy':noisy}
            meta={'Dataset':dataset,'Color_mode':'RGB' if color else 'Gray','Image':path.name,
                  'Height':clean.shape[0],'Width':clean.shape[1],'Noise':noise_type,'Level':level,'Seed':SEED,'Radius':RADIUS}
            records.append(dict(meta,Method='Noisy',Iterations=0,**evaluate(clean,noisy,lab),Time=0.))
            for name,method in methods.items():
                result,elapsed=timed(method,noisy,repeats)
                images[name]=result
                t=int(name.split('_')[-1]) if name.startswith(('OSBF_','AOSBF_')) else 1
                records.append(dict(meta,Method=name,Iterations=t,**evaluate(clean,result,lab),Time=elapsed))
            level_name=f'sigma_{level:g}' if noise_type=='Gaussian' else f'p_{round(level*100)}pct'
            title=f'{dataset} | {path.name} | {noise_type} | {level_name} | r={RADIUS}'
            if visuals:
                save_montage(images,title,out/'montages'/noise_type/level_name/f'{path.stem}.png')
                save_montage(images,title+' | Detail crop',out/'zoomed'/noise_type/level_name/f'{path.stem}.png',crop)
            print(f'{dataset} {index+1}/{len(paths)} | {path.name} | {level_name}',flush=True)
    df=pd.DataFrame(records)
    metrics=['PSNR','SSIM','RMSE','Time']+(['DeltaE00_mean','DeltaE00_p95'] if color else [])
    df.to_csv(tables/'detailed_results.csv',index=False)
    summary=df.groupby(['Dataset','Color_mode','Noise','Level','Method','Iterations'],as_index=False)[metrics].mean()
    summary.to_csv(tables/'summary_results.csv',index=False)
    pd.DataFrame(rois).to_csv(tables/'zoom_regions.csv',index=False)
    save_plots(summary,out,dataset,metrics)
    print(f'Results: {out}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['both','set12','bsds20'],default='both')
    parser.add_argument('--repeats',type=int,default=REPEATS)
    parser.add_argument('--no-images',action='store_true',help='Skip montages and zoomed images')
    parser.add_argument('--quick',action='store_true',help='Only first image of each selected dataset; separate folder')
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('--repeats must be >= 1')
    selected=list(DATASETS) if args.dataset=='both' else [{'set12':'Set12','bsds20':'BSDS20'}[args.dataset]]
    for dataset in selected:
        run_dataset(dataset,args.repeats,not args.no_images,1 if args.quick else None)


if __name__=='__main__':
    main()
