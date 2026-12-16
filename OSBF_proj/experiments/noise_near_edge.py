import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba
from statistics import median as median_time

cv2.setNumThreads(1)
SEED = 42
RADIUS = 2
ITERATIONS = (1, 10, 30)
LEVELS = (0.05, 0.20, 0.40)
CANNY_LOW, CANNY_HIGH = 50, 100
ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / 'datasets' / 'Set12'
RESULTS_DIR = ROOT / 'results' / 'exp01_noise_mr' / f'seed{SEED}'
THRESHOLD = 30.0
TIMING_REPEATS = 3
VISUAL_ITERATION = 10
FAMILIES = {'OSBF': osbf_numba, 'AOSBF': aosbf_numba}
GROUPS = ('On edge', '0 < d <= 2', '2 < d <= 5', 'd > 5')

def family_methods(family, t):
    return [f'{family}_{t}', f'MR-{family}_{t}']

VISUAL_METHODS = tuple(name for family in FAMILIES
                       for name in family_methods(family, VISUAL_ITERATION)) + ('Median',)


def edge_map(image):
    image8 = np.rint(np.clip(image, 0, 255)).astype(np.uint8)
    return cv2.Canny(image8, CANNY_LOW, CANNY_HIGH, L2gradient=True) > 0


def get_regions(clean):
    edges = edge_map(clean)
    if edges.any():
        distance = cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    else:
        distance = np.full(clean.shape, np.inf, dtype=np.float32)
    regions = {
        'On edge': edges,
        '0 < d <= 2': (distance > 0) & (distance <= 2),
        '2 < d <= 5': (distance > 2) & (distance <= 5),
        'd > 5': distance > 5,
        'Near (d <= 2)': distance <= 2,
    }
    mu = cv2.boxFilter(clean, -1, (5, 5), borderType=cv2.BORDER_REPLICATE)
    mu2 = cv2.boxFilter(clean * clean, -1, (5, 5), borderType=cv2.BORDER_REPLICATE)
    local_std = np.sqrt(np.maximum(mu2 - mu * mu, 0))
    flat = (distance > 5) & (local_std <= 5.0)
    return edges, distance, regions, flat


def add_impulse_noise(clean, probability, image_index):
    rng = np.random.default_rng([SEED, image_index])
    random_map = rng.random(clean.shape)
    selected = (random_map < probability / 2) | (random_map >= 1 - probability / 2)
    noisy = clean.copy()
    noisy[random_map < probability / 2] = 0
    noisy[random_map >= 1 - probability / 2] = 255
    changed = noisy != clean
    return noisy, selected, changed


def get_methods():
    k = 2 * RADIUS + 1
    methods = {
        'Box': lambda im: cv2.boxFilter(im, -1, (k, k), normalize=True, borderType=cv2.BORDER_REPLICATE),
        'Gaussian': lambda im: cv2.GaussianBlur(im, (k, k), 1.0, borderType=cv2.BORDER_REPLICATE),
        'Median': lambda im: cv2.medianBlur(im, 5),  # previous 5x5 baseline
        'Bilateral': lambda im: cv2.bilateralFilter(im, 5, 40, 3, borderType=cv2.BORDER_REPLICATE),
    }
    for family, fn in FAMILIES.items():
        for t in ITERATIONS:
            original, robust = family_methods(family, t)
            methods[original] = lambda im, fn=fn, t=t: fn(im, RADIUS, t, robust=False)
            methods[robust] = lambda im, fn=fn, t=t: fn(im, RADIUS, t, robust=True, threshold=THRESHOLD)
    return methods


def timed_methods(noisy, methods, image_index, level):
    # Interleave methods to reduce systematic order effects. Preprocessing
    # is included in each timed call. Metrics and plots are excluded.
    rng = np.random.default_rng([SEED, image_index, round(level * 100), 991])
    names = list(methods)
    times = {name: [] for name in names}
    outputs = {}
    for _ in range(TIMING_REPEATS):
        for idx in rng.permutation(len(names)):
            name = names[idx]
            start = time.perf_counter()
            result = methods[name](noisy)
            times[name].append(time.perf_counter() - start)
            outputs[name] = result
    return {'Noisy': (noisy, 0.0), **{
        name: (outputs[name], median_time(times[name])) for name in names}}


from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio
)


def region_metrics(clean, noisy, result, mask):
    n = int(mask.sum())

    if n == 0:
        return dict(
            Pixels=0,
            Input_SSE=0.,
            Output_SSE=0.,
            Input_RMSE=np.nan,
            RMSE=np.nan,
            Reduction_pct=np.nan,
            PSNR=np.nan
        )

    clean_region = clean[mask].astype(np.float64)
    noisy_region = noisy[mask].astype(np.float64)
    result_region = result[mask].astype(np.float64)

    mse_input = mean_squared_error(clean_region, noisy_region)
    mse_output = mean_squared_error(clean_region, result_region)

    s0 = mse_input * n
    s1 = mse_output * n

    r0 = np.sqrt(mse_input)
    r1 = np.sqrt(mse_output)

    reduction = 100 * (1 - r1 / r0) if r0 else np.nan

    psnr = peak_signal_noise_ratio(clean_region, result_region, data_range=255) if r1 else np.inf

    return dict(
        Pixels=n,
        Input_SSE=s0,
        Output_SSE=s1,
        Input_RMSE=r0,
        RMSE=r1,
        Reduction_pct=reduction,
        PSNR=psnr
    )
 

def edge_f1(clean_edges, result):
    predicted = edge_map(result)

    if not clean_edges.any() or not predicted.any():
        return np.nan if not clean_edges.any() else 0.0
   
    kernel = np.ones((3, 3), np.uint8)
    gt_band = cv2.dilate(clean_edges.astype(np.uint8), kernel) > 0
    pred_band = cv2.dilate(predicted.astype(np.uint8), kernel) > 0
    precision = (predicted & gt_band).sum() / predicted.sum()
    recall = (clean_edges & pred_band).sum() / clean_edges.sum()
    return 2 * precision * recall / (precision + recall) if precision + recall else 0


def save_montage(clean, noisy, edges, distance, changed, outputs, path, title, family):
    names = [*family_methods(family, VISUAL_ITERATION), 'Median']
    fig, axes = plt.subplots(3, 3, figsize=(12, 11), squeeze=False)
    fig.suptitle(title)
    band = np.zeros((*clean.shape, 3), dtype=np.float32)
    band[distance > 5] = (0.15, 0.35, 0.65)
    band[(distance > 2) & (distance <= 5)] = (0.45, 0.45, 0.45)
    band[distance <= 2] = (0.95, 0.65, 0.12)
    band[edges] = (1., 1., 1.)
    band[changed & (distance <= 2)] = (1., 0.2, 0.1)
    panels = [('Clean', clean, 'gray'), ('Noisy', noisy, 'gray'),
              ('Distance bands / red: changed near', band, None)]
    for name in names:
        result = outputs[name]
        psnr = peak_signal_noise_ratio(clean, result, data_range=255)
        ssim = structural_similarity(clean, result, data_range=255)
        panels.append((f'{name}\nPSNR {psnr:.2f} | SSIM {ssim:.3f}', result, 'gray'))
    for name in names:
        panels.append((f'{name} absolute error', np.abs(outputs[name] - clean), 'magma'))
    error_artist = None
    for ax, (name, im, cmap) in zip(axes.flat, panels):
        artist = ax.imshow(im, cmap=cmap, vmin=0 if cmap else None,
                           vmax=255 if cmap else None, interpolation='nearest')
        if cmap == 'magma':
            error_artist = artist
        ax.set_title(name, fontsize=9)
        ax.axis('off')
    fig.subplots_adjust(left=.02, right=.91, top=.92, bottom=.03, wspace=.08, hspace=.2)
    cax = fig.add_axes([.925, .08, .013, .24])
    fig.colorbar(error_artist, cax=cax, label='Absolute error (0–255)')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summarize_regions(df):
    summary = df.groupby(['Level', 'Method', 'Population', 'Region'], as_index=False)[ ['Pixels', 'Input_SSE', 'Output_SSE']].sum()
    n = summary.Pixels.replace(0, np.nan)
    summary['Input_RMSE'] = np.sqrt(summary.Input_SSE / n)
    summary['RMSE'] = np.sqrt(summary.Output_SSE / n)
    summary['Reduction_pct'] = 100 * (1 - summary.RMSE / summary.Input_RMSE.replace(0, np.nan))
    with np.errstate(divide='ignore', invalid='ignore'):
        summary['PSNR'] = 20 * np.log10(255 / summary.RMSE)
    return summary


def save_plots(summary, global_summary):
    plot_dir = RESULTS_DIR / 'plots'
    for family in FAMILIES:
        folder = plot_dir / family
        folder.mkdir(parents=True, exist_ok=True)
        for level in LEVELS:
            for population, metric in [('Changed', 'RMSE'), ('Changed', 'Reduction_pct'),
                                       ('Unchanged', 'RMSE')]:
                part = summary[(summary.Level == level) & (summary.Population == population)]
                fig, axes = plt.subplots(1, len(ITERATIONS), figsize=(17, 5), sharey=True, squeeze=False)
                for ax, t in zip(axes.flat, ITERATIONS):
                    names = ['Median', *family_methods(family, t)]
                    for name in names:
                        series = part[part.Method == name].set_index('Region').reindex(GROUPS)
                        ax.plot(range(len(GROUPS)), series[metric], marker='o', label=name)
                    ax.set_xticks(range(len(GROUPS)), GROUPS, rotation=20)
                    ax.set_title(f'{t} iteration(s)')
                    ax.grid(alpha=.3)
                    ax.legend(fontsize=8)
                axes[0, 0].set_ylabel(metric)
                fig.supxlabel('Distance to clean Canny edge (pixels)')
                fig.suptitle(f'{family} | {population} pixels | Salt & Pepper {level:.0%}')
                fig.tight_layout()
                fig.savefig(folder / f'{population}_{metric}_{round(100*level)}pct.png', dpi=160)
                plt.close(fig)
        for metric in ('PSNR', 'SSIM', 'Edge_F1_tol1', 'Flat_RMSE', 'Time_s'):
            fig, axes = plt.subplots(1, len(ITERATIONS), figsize=(16, 4.8), sharey=True, squeeze=False)
            for ax, t in zip(axes.flat, ITERATIONS):
                for name in ['Median', *family_methods(family, t)]:
                    part = global_summary[global_summary.Method == name].sort_values('Level')
                    ax.plot(part.Level * 100, part[metric], marker='o', label=name)
                ax.set_title(f'{t} iteration(s)')
                ax.set_xticks([p * 100 for p in LEVELS])
                ax.grid(alpha=.3)
                ax.legend(fontsize=8)
            axes[0, 0].set_ylabel(metric)
            fig.supxlabel('Impulse probability (%)')
            fig.suptitle(f'{family} | {metric}')
            fig.tight_layout()
            fig.savefig(folder / f'Global_{metric}.png', dpi=160)
            plt.close(fig)


def save_comparison(summary, glob):
    # Matched original vs MR, with pooled regional RMSE and mean global scores.
    rows = []
    gs = glob.groupby(['Level', 'Method']).mean(numeric_only=True)
    rs = summary.set_index(['Level', 'Method', 'Population', 'Region'])
    for level in LEVELS:
        for family in FAMILIES:
            for t in ITERATIONS:
                base, *variants = family_methods(family, t)
                for variant in variants:
                    row = dict(Level=level, Family=family, Iterations=t, Baseline=base, Method=variant)
                    for label, pop, region in [('Near_changed', 'Changed', 'Near (d <= 2)'),
                                                ('Far_changed', 'Changed', 'd > 5'),
                                                ('Near_unchanged', 'Unchanged', 'Near (d <= 2)')]:
                        before = rs.loc[(level, base, pop, region), 'RMSE']
                        after = rs.loc[(level, variant, pop, region), 'RMSE']
                        row[f'{label}_RMSE_base'] = before
                        row[f'{label}_RMSE_new'] = after
                        row[f'{label}_RMSE_improvement_pct'] = 100*(1-after/before) if before > 0 else np.nan
                    for metric in ('PSNR', 'SSIM', 'Edge_F1_tol1', 'Flat_RMSE', 'Time_s'):
                        before, after = gs.loc[(level, base), metric], gs.loc[(level, variant), metric]
                        row[f'{metric}_base'] = before
                        row[f'{metric}_new'] = after
                        row[f'{metric}_delta'] = after-before
                    before, after = row['Time_s_base'], row['Time_s_new']
                    row['Time_overhead_pct'] = 100*(after/before-1) if before > 0 else np.nan
                    rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS_DIR / 'comparison_vs_original.csv', index=False)
    return comparison


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    paths = sorted(p for p in DATASET_DIR.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not paths:
        raise FileNotFoundError(f'No images in {DATASET_DIR}')
    methods = get_methods()
    sample = np.random.default_rng(SEED).integers(0, 256, (64, 64)).astype(np.float32)
    sample[::4, ::4] = 255
    sample[1::4, 1::4] = 0
    for method in methods.values():
        method(sample)  # warm-up / Numba compilation outside timing
    records, global_records = [], []
    for image_index, path in enumerate(paths):
        clean = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if clean is None:
            raise ValueError(f'Cannot read {path}')
        clean = clean.astype(np.float32)
        edges, distance, regions, flat = get_regions(clean)
        for level in LEVELS:
            noisy, selected, changed = add_impulse_noise(clean, level, image_index)
            outputs = {}
            metadata = dict(Image=path.name, Level=level, Seed=SEED,
                            Selected_pixels=int(selected.sum()), Changed_pixels=int(changed.sum()))
            measured = timed_methods(noisy, methods, image_index, level)
            for name, (result, elapsed) in measured.items():
                result = np.clip(result, 0, 255)
                if name in VISUAL_METHODS:
                    outputs[name] = result.copy()
                for population, pmask in [('Changed', changed), ('Unchanged', ~changed)]:
                    for region, rmask in regions.items():
                        records.append({**metadata, 'Method': name, 'Population': population,
                                        'Region': region, **region_metrics(clean, noisy, result, pmask & rmask)})
                residual = (result - clean)[flat].astype(np.float64)
                g = region_metrics(clean, noisy, result, np.ones(clean.shape, dtype=bool))
                global_records.append({**metadata, 'Method': name, 'RMSE': g['RMSE'],
                    'PSNR': g['PSNR'], 'SSIM': structural_similarity(clean, result, data_range=255),
                    'Edge_F1_tol1': edge_f1(edges, result), 'Flat_pixels': int(flat.sum()),
                    'Flat_residual_std': float(residual.std()) if residual.size else np.nan,
                    'Flat_residual_bias': float(residual.mean()) if residual.size else np.nan,
                    'Flat_RMSE': float(np.sqrt(np.mean(residual**2))) if residual.size else np.nan,
                    'Time_s': elapsed})
            for family in FAMILIES:
                save_montage(clean, noisy, edges, distance, changed, outputs,
                             RESULTS_DIR / 'montages' / family / path.stem / f'Impulse_{round(level*100)}pct.png',
                             f'{path.name} | {family} | t={VISUAL_ITERATION} | Impulse {level:.0%} | Seed {SEED}', family)
            print(f'{path.name} | {level:.0%} | changed={changed.sum()} | saved')
    df = pd.DataFrame(records)
    df.to_csv(RESULTS_DIR / 'regional_detailed.csv', index=False)
    summary = summarize_regions(df)
    summary.to_csv(RESULTS_DIR / 'regional_summary.csv', index=False)
    glob = pd.DataFrame(global_records)
    glob.to_csv(RESULTS_DIR / 'global_detailed.csv', index=False)
    global_summary = glob.groupby(['Level', 'Method'], as_index=False)[
         ['RMSE', 'PSNR', 'SSIM', 'Edge_F1_tol1', 'Flat_residual_std',
          'Flat_residual_bias', 'Flat_RMSE', 'Time_s']].mean()
    global_summary.to_csv(RESULTS_DIR / 'global_summary.csv', index=False)
    comparison = save_comparison(summary, glob)
    save_plots(summary, global_summary)

    subset = df[(df.Population == 'Changed') & df.Region.isin(['Near (d <= 2)', 'd > 5'])]
    paired = subset.pivot(index=['Image', 'Level', 'Method'], columns='Region',
                          values=['RMSE', 'Input_RMSE', 'Reduction_pct', 'Pixels'])
    paired.columns = [f'{metric}_{"Near" if region.startswith("Near") else "Far"}'
                      for metric, region in paired.columns]
    paired = paired.reset_index()
    paired['RMSE_Near_minus_Far'] = paired.RMSE_Near - paired.RMSE_Far
    paired['Reduction_Near_minus_Far'] = paired.Reduction_pct_Near - paired.Reduction_pct_Far
    paired.to_csv(RESULTS_DIR / 'paired_near_far.csv', index=False)
    print('\nMR vs original (positive RMSE improvement is better):')
    focus = comparison[comparison.Method.str.startswith('MR-')]
    print(focus[['Level', 'Method', 'Near_changed_RMSE_improvement_pct',
                 'Near_unchanged_RMSE_improvement_pct', 'PSNR_delta', 'SSIM_delta',
                 'Edge_F1_tol1_delta', 'Time_overhead_pct']].round(3).to_string(index=False))
    print('\nSaved to:', RESULTS_DIR)


if __name__ == '__main__':
    main()
