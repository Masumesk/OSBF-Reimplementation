from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
import argparse
import json
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from skimage.color import rgb2lab, deltaE_ciede2000
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
ROI_MARGIN = 16
TIMING_REPEATS = 3
MARGIN_FACTORS = (0.0, 2.0)
RESULTS_ROOT = Path(__file__).resolve().parents[2] / 'results' / 'exp02_line_windows_gray_rgb' / f'seed{SEED}'
RESULTS_DIR = RESULTS_ROOT
RGB_BACKGROUND = np.array([50, 200, 50], dtype=np.float32)
RGB_FOREGROUND = np.array([200, 50, 200], dtype=np.float32)


def make_cases():
    y, x = np.indices((SIZE, SIZE), dtype=np.float32)
    center = SIZE // 2
    for angle in ANGLES:
        theta = np.deg2rad(angle)
        distance = -(x-center)*np.sin(theta) + (y-center)*np.cos(theta)
        for width in WIDTHS:
            # Half-open band; exact width on axis-aligned lines, nominal on diagonals.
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
        ring = roi & ~foreground & (distance_to(mask) <= RADIUS + 2)
        regions[name] = (roi & mask, ring)
    return flat, regions


def grayscale_feature_metrics(clean, result, mask, ring):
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


def grayscale_global_metrics(clean, result, flat):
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



def project_rgb(im):
    direction = RGB_FOREGROUND - RGB_BACKGROUND
    return BACKGROUND + (FOREGROUND - BACKGROUND) * ((im - RGB_BACKGROUND) @ direction) / (direction @ direction)


def feature_metrics(clean, result, mask, ring):
    if clean.ndim == 2:
        return grayscale_feature_metrics(clean, result, mask, ring)
    scores = grayscale_feature_metrics(project_rgb(clean), project_rgb(result), mask, ring)
    scores['Structure_RMSE'] = rmse(clean, result, mask)
    scores['Near_background_RMSE'] = rmse(clean, result, ring)
    return scores


def global_metrics(clean, result, flat):
    if clean.ndim == 2:
        return grayscale_global_metrics(clean, result, flat)
    m = ROI_MARGIN
    a, b = clean[m:-m, m:-m], result[m:-m, m:-m]
    de = deltaE_ciede2000(rgb2lab(a / 255), rgb2lab(b / 255))
    return dict(PSNR=peak_signal_noise_ratio(a,b,data_range=255) if not np.array_equal(a,b) else np.inf,
                SSIM=structural_similarity(a,b,data_range=255,channel_axis=-1),
                Flat_RMSE=rmse(clean,result,flat), DeltaE00_mean=float(de.mean()))
FAMILIES = {'OSBF': osbf_numba, 'AOSBF': aosbf_numba}


def methods(sigma, t):
    result = {}
    for family, fn in FAMILIES.items():
        result[family] = (lambda im, fn=fn: fn(im, RADIUS, t, robust=False, line_windows=False), 0.0)
        for factor in MARGIN_FACTORS:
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
            ax.imshow(np.clip(im / 255, 0, 1) if im.ndim == 3 else im, cmap='gray', vmin=0, vmax=255, interpolation='nearest'); ax.set_title(title, fontsize=10)
        show(axes[0,0], clean, 'Clean'); show(axes[0,1], noisy, 'Input')
        for row, name in enumerate(names, 1):
            axes[row,0].text(.5,.5,name,ha='center',va='center',transform=axes[row,0].transAxes)
            for col,t in enumerate(ITERATIONS,1):
                show(axes[row,col], outputs[name,t], f't={t}')
        fig.suptitle(f'{case} | sigma={sigma} | {family}')
        save_figure(fig, RESULTS_DIR/'montages'/family/f'sigma_{sigma}'/f'{case}.png')
        if angle not in (0,90): continue
        m=ROI_MARGIN; c=SIZE//2
        def profile(im):
            if im.ndim == 3: im = project_rgb(im)
            return (im[:,m:-m].mean(axis=1) if angle==0 else im[m:-m,:].mean(axis=0))[c-12:c+13]
        fig, axes=plt.subplots(1,len(ITERATIONS),figsize=(4*len(ITERATIONS),4),sharey=True,squeeze=False)
        for ax,t in zip(axes.flat,ITERATIONS):
            ax.plot(range(-12,13),profile(clean),color='black',label='Clean',lw=2)
            for name in names: ax.plot(range(-12,13),profile(outputs[name,t]),label=name)
            ax.set(title=f't={t}',xlabel='Offset (px)',ylabel='Projected intensity' if clean.ndim == 3 else 'Intensity'); ax.grid(alpha=.3); ax.legend(fontsize=8)
        fig.suptitle(f'{case} | sigma={sigma} | {family}')
        save_figure(fig, RESULTS_DIR/'profiles'/family/f'sigma_{sigma}'/f'{case}.png')


def save_plots(f,g):
    for sigma in SIGMAS:
        for family in FAMILIES:
            names=variants(family,sigma)
            for metric,df in [('Contrast_retention_pct',f),('Structure_RMSE',f),('Recall_pct',f),('Flat_RMSE',g),('SSIM',g),('Time_s',g)] + ([('DeltaE00_mean',g)] if 'DeltaE00_mean' in g.columns else []):
                fig, axes=plt.subplots(len(WIDTHS),len(ANGLES),figsize=(4*len(ANGLES),2.8*len(WIDTHS)),squeeze=False,sharey=True)
                for row,width in enumerate(WIDTHS):
                    for col,angle in enumerate(ANGLES):
                        ax=axes[row,col]
                        for name in names:
                            q=df[(df.Sigma==sigma)&(df.Width==width)&(df.Angle==angle)&(df.Method==name)].sort_values('Iterations')
                            ax.plot(q.Iterations,q[metric],marker='o',label=name)
                        ax.set_xscale('log'); ax.set_xticks(ITERATIONS,[str(t) for t in ITERATIONS]); ax.set_title(f'{width}px | {angle}deg'); ax.grid(alpha=.3)
                        if col==0: ax.set_ylabel(metric)
                        if row==0 and col==0: ax.legend(fontsize=8)
                fig.suptitle(f'{family} | {metric} | sigma={sigma}')
                save_figure(fig,RESULTS_DIR/'plots'/'lines'/family/f'{metric}_sigma_{sigma}.png')
            sub=f[(f.Sigma==sigma)&(f.Case=='mixed_details')]
            fig,axes=plt.subplots(1, len(sub.Feature.unique()), figsize=(3.3*len(sub.Feature.unique()),4),squeeze=False,sharey=True)
            for ax,feat in zip(axes.flat,sorted(sub.Feature.unique())):
                for name in names:
                    q=sub[(sub.Feature==feat)&(sub.Method==name)].sort_values('Iterations')
                    ax.plot(q.Iterations,q.Contrast_retention_pct,marker='o',label=name)
                ax.set_xscale('log'); ax.set_xticks(ITERATIONS,[str(t) for t in ITERATIONS]); ax.set_title(feat); ax.grid(alpha=.3)
            axes.flat[0].legend(fontsize=8); axes.flat[0].set_ylabel('Contrast retention (%)')
            save_figure(fig,RESULTS_DIR/'plots'/'mixed'/family/f'Mixed_contrast_sigma_{sigma}.png')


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


def run_dataset(color, quick=False):
    global RESULTS_DIR
    dataset = 'RGB' if color else 'Grayscale'
    RESULTS_DIR = (RESULTS_ROOT / 'quick' if quick else RESULTS_ROOT) / dataset
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / 'config.json').write_text(json.dumps(dict(dataset=dataset, radius=RADIUS, iterations=ITERATIONS, sigmas=SIGMAS, seed=SEED, margin_factors=MARGIN_FACTORS, timing_repeats=TIMING_REPEATS, rgb_background=RGB_BACKGROUND.tolist(), rgb_foreground=RGB_FOREGROUND.tolist()), indent=2))
    tables=RESULTS_DIR/'tables'; tables.mkdir(parents=True,exist_ok=True)
    sample = np.empty((64,64,3), np.float32) if color else np.full((64,64), BACKGROUND, np.float32)
    if color: sample[:] = RGB_BACKGROUND
    for fn,_ in methods(25,1).values(): fn(sample)
    baselines=baseline_methods()
    for fn in baselines.values(): fn(sample)
    roi=make_roi((SIZE,SIZE)); frows=[]; grows=[]
    timer_rng=np.random.default_rng(SEED+1)
    for case_index,(case,clean,features,width,angle) in enumerate(make_cases()):
        if color:
            foreground = np.logical_or.reduce(list(features.values()))
            clean = np.where(foreground[..., None], RGB_FOREGROUND, RGB_BACKGROUND).astype(np.float32)
        flat,regions=make_masks(features,roi)
        for sigma in SIGMAS:
            rng=np.random.default_rng(SEED)
            noisy=np.clip(clean+rng.normal(0,sigma,clean.shape).astype(np.float32),0,255)
            outputs={}
            def record(name,t,margin,result,elapsed):
                meta=dict(Case=case,Width=width,Angle=angle,Sigma=sigma,Seed=SEED,Radius=RADIUS,Method=name,Iterations=t,Margin=margin)
                grows.append({**meta,**global_metrics(clean,result,flat),'Time_s':elapsed})
                for feature,(mask,ring) in regions.items():
                    frows.append({**meta,'Feature':feature,**feature_metrics(clean,result,mask,ring)})
            record('Input',0,np.nan,noisy,0.)
            for name,(result,elapsed) in timed_methods({n:(fn,0.) for n,fn in baselines.items()},noisy,timer_rng).items():
                record(name,1,np.nan,result,elapsed)
            for t in ITERATIONS:
                method_map=methods(sigma,t)
                for name,(result,elapsed) in timed_methods(method_map,noisy,timer_rng).items():
                    record(name,t,method_map[name][1],result,elapsed); outputs[name,t]=result
            save_visuals(clean,noisy,outputs,case,sigma,angle)
            print(f'{dataset} | {case} | sigma={sigma} | saved',flush=True)
        if quick: break
    f=pd.DataFrame(frows); g=pd.DataFrame(grows)
    f.to_csv(tables/'structure_results.csv',index=False); g.to_csv(tables/'global_results.csv',index=False)
    comparisons(f,['Contrast_retention_pct','Structure_RMSE','Recall_pct','Near_background_RMSE'],True).to_csv(tables/'structure_vs_original.csv',index=False)
    comparisons(g,['PSNR','SSIM','Flat_RMSE','Time_s'] + (['DeltaE00_mean'] if color else [])).to_csv(tables/'global_vs_original.csv',index=False)
    if not quick: save_plots(f,g)
    print('Saved to:',RESULTS_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['grayscale','rgb','both'], default='both')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    for color in (False, True):
        if args.dataset in ('both', 'rgb' if color else 'grayscale'):
            run_dataset(color, args.quick)


if __name__=='__main__':
    main()
