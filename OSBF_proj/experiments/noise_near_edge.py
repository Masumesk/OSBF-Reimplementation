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
from skimage.metrics import structural_similarity
from skimage.color import rgb2lab, deltaE_ciede2000

from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba
from statistics import median as median_time

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio
)


cv2.setNumThreads(1)
SEED = 42
RADIUS = 2
ITERATIONS = (1, 10, 30)
LEVELS = (0.20,)
CANNY_LOW, CANNY_HIGH = 50, 100
ROOT = Path(__file__).resolve().parents[2]
DATASETS = {'Set12': False, 'BSDS20': True}
RESULTS_ROOT = ROOT / 'results' / 'exp01_noise_mr_p20_r2_all_iterations' / f'seed{SEED}'
THRESHOLD = 30.0
TIMING_REPEATS = 3
VISUAL_ITERATIONS = ITERATIONS
FAMILIES = {'OSBF': osbf_numba, 'AOSBF': aosbf_numba}
GROUPS = ('On edge', '0 < d <= 2', '2 < d <= 5', 'd > 5')

def family_methods(family, t):
    return [f'{family}_{t}', f'MR-{family}_{t}']

VISUAL_METHODS = tuple(
    name for family in FAMILIES
    for t in VISUAL_ITERATIONS
    for name in family_methods(family, t)
) + ('Median',)


def edge_map(image):
    if image.ndim == 3:
        return np.logical_or.reduce([edge_map(image[..., c]) for c in range(3)])
    image8 = np.rint(np.clip(image, 0, 255)).astype(np.uint8)
    return cv2.Canny(image8, CANNY_LOW, CANNY_HIGH, L2gradient=True) > 0


def get_regions(clean):
    edges = edge_map(clean)
    if edges.any():
        distance = cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    else:
        distance = np.full(clean.shape[:2], np.inf, dtype=np.float32)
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
    if clean.ndim == 3:
        local_std = local_std.max(axis=-1)
    flat = (distance > 5) & (local_std <= 5.0)
    return edges, distance, regions, flat


def add_impulse_noise(clean, probability, image_index):
    rng = np.random.default_rng([SEED, image_index])
    random_map = rng.random(clean.shape[:2])
    selected = (random_map < probability / 2) | (random_map >= 1 - probability / 2)
    noisy = clean.copy()
    noisy[random_map < probability / 2] = 0
    noisy[random_map >= 1 - probability / 2] = 255
    changed = noisy != clean
    if clean.ndim == 3:
        changed = np.any(changed, axis=-1)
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
            methods[original] = lambda im, fn=fn, t=t: fn(im, RADIUS, t, robust=False, line_windows=False)
            methods[robust] = lambda im, fn=fn, t=t: fn(im, RADIUS, t, robust=True, threshold=THRESHOLD, line_windows=False)
    return methods


def timed_methods(noisy, methods, image_index, level):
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
    rows = 1 + len(VISUAL_ITERATIONS)
    fig, axes = plt.subplots(rows, 4, figsize=(16, 3.8 * rows), squeeze=False)
    fig.suptitle(title, fontsize=15)

    band = np.zeros((*clean.shape[:2], 3), dtype=np.float32)
    band[distance > 5] = (0.15, 0.35, 0.65)
    band[(distance > 2) & (distance <= 5)] = (0.45, 0.45, 0.45)
    band[distance <= 2] = (0.95, 0.65, 0.12)
    band[edges] = (1., 1., 1.)
    band[changed & (distance <= 2)] = (1., 0.2, 0.1)

    def show(ax, image, label, mode='image'):
        if mode == 'error':
            error = np.abs(image - clean)
            if clean.ndim == 3:
                error = error.mean(axis=-1)
            artist = ax.imshow(error, cmap='magma', vmin=0, vmax=255,
                               interpolation='nearest')
        elif mode == 'band':
            artist = ax.imshow(band, interpolation='nearest')
        elif image.ndim == 3:
            artist = ax.imshow(np.clip(image / 255.0, 0, 1),
                               interpolation='nearest')
        else:
            artist = ax.imshow(image, cmap='gray', vmin=0, vmax=255,
                               interpolation='nearest')
        ax.set_title(label, fontsize=11)
        ax.axis('off')
        return artist

    show(axes[0, 0], clean, 'Clean')
    show(axes[0, 1], noisy, 'Noisy')
    show(axes[0, 2], band, 'Distance bands / red: changed near', mode='band')
    show(axes[0, 3], outputs['Median'], 'Median | 5x5')

    for row, t in enumerate(VISUAL_ITERATIONS, start=1):
        base, mr = family_methods(family, t)
        show(axes[row, 0], outputs[base], f'{family} | t={t}')
        show(axes[row, 1], outputs[mr], f'MR-{family} | t={t}')
        show(axes[row, 2], outputs[base], f'{family} | t={t} | Error', mode='error')
        error_artist = show(axes[row, 3], outputs[mr],
                            f'MR-{family} | t={t} | Error', mode='error')

    fig.subplots_adjust(left=.025, right=.92, top=.94, bottom=.025,
                        wspace=.06, hspace=.16)
    cax = fig.add_axes([.94, .08, .015, .62])
    label = ('Mean absolute RGB error (0–255)' if clean.ndim == 3
             else 'Absolute error (0–255)')
    fig.colorbar(error_artist, cax=cax, label=label)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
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


def save_plots(summary, global_summary, results_dir, dataset):
    plot_dir = results_dir / 'plots'
    for family in FAMILIES:
        regional_folder = plot_dir / 'regional' / family
        comparison_folder = plot_dir / 'comparison' / family
        regional_folder.mkdir(parents=True, exist_ok=True)
        comparison_folder.mkdir(parents=True, exist_ok=True)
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
                fig.suptitle(f'{dataset} | {family} | {population} pixels | Salt & Pepper {level:.0%} | r={RADIUS}')
                fig.tight_layout()
                fig.savefig(regional_folder / f'{population}_{metric}_{round(100*level)}pct.png', dpi=160)
                plt.close(fig)
        metrics = ['PSNR', 'SSIM', 'RMSE', 'Edge_F1_tol1', 'Flat_RMSE', 'Time_s']
        if dataset == 'BSDS20':
            metrics += ['DeltaE00_mean', 'DeltaE00_p95']
        for metric in metrics:
            fig, ax = plt.subplots(figsize=(8, 5))
            data = global_summary.set_index('Method')[metric]
            x = np.arange(len(ITERATIONS))
            width = 0.24
            for j, (label, color) in enumerate([(family, 'tab:blue'), ('MR-'+family, 'tab:orange'), ('Median', 'tab:green')]):
                values = [data['Median' if label == 'Median' else f'{label}_{t}'] for t in ITERATIONS]
                ax.bar(x+(j-1)*width, values, width, label=label, color=color)
            ax.set_xticks(x, ITERATIONS)
            ax.set_xlabel('Iterations (Median: fixed 5x5 reference)')
            ax.set_ylabel(metric)
            ax.set_title(f'{dataset} | {family} | Salt & Pepper 20% | r={RADIUS}')
            ax.grid(axis='y', alpha=.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(comparison_folder / f'Global_{metric}.png', dpi=180)
            plt.close(fig)


def save_comparison(summary, glob, tables_dir):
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
                    for metric in ['PSNR', 'SSIM', 'Edge_F1_tol1', 'Flat_RMSE', 'Time_s'] + (['DeltaE00_mean', 'DeltaE00_p95'] if 'DeltaE00_mean' in gs.columns else []):
                        before, after = gs.loc[(level, base), metric], gs.loc[(level, variant), metric]
                        row[f'{metric}_base'] = before
                        row[f'{metric}_new'] = after
                        row[f'{metric}_delta'] = after-before
                    before, after = row['Time_s_base'], row['Time_s_new']
                    row['Time_overhead_pct'] = 100*(after/before-1) if before > 0 else np.nan
                    rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(tables_dir / 'comparison_vs_original.csv', index=False)
    return comparison


def run_dataset(dataset, quick=False):
    color = DATASETS[dataset]
    DATASET_DIR = ROOT / 'datasets' / dataset
    RESULTS_DIR = (RESULTS_ROOT / 'quick' if quick else RESULTS_ROOT) / dataset
    tables_dir = RESULTS_DIR / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    paths = sorted(p for p in DATASET_DIR.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not paths:
        raise FileNotFoundError(f'No images in {DATASET_DIR}')
    if quick:
        paths = paths[:1]
    (RESULTS_DIR / 'config.json').write_text(json.dumps(dict(dataset=dataset, radius=RADIUS, probability=LEVELS[0], iterations=ITERATIONS, seed=SEED, threshold=THRESHOLD, timing_repeats=TIMING_REPEATS, visual_iterations=VISUAL_ITERATIONS, line_windows=False, images=[p.name for p in paths], color=color, edge_definition='union of per-channel Canny' if color else 'grayscale Canny', flat_definition='distance > 5 and max channel local std <= 5', regional_rmse='pooled over spatial pixels and channels'), indent=2), encoding='utf-8')
    methods = get_methods()
    sample = np.random.default_rng(SEED).integers(0, 256, (64, 64, 3) if color else (64, 64)).astype(np.float32)
    sample[::4, ::4] = 255
    sample[1::4, 1::4] = 0
    for method in methods.values():
        method(sample)  
    records, global_records = [], []
    for image_index, path in enumerate(paths):
        clean = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
        if clean is None:
            raise ValueError(f'Cannot read {path}')
        if color:
            clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        clean = clean.astype(np.float32)
        clean_lab = rgb2lab(clean / 255.0) if color else None
        edges, distance, regions, flat = get_regions(clean)
        for level in LEVELS:
            noisy, selected, changed = add_impulse_noise(clean, level, image_index)
            outputs = {}
            metadata = dict(Dataset=dataset, Image=path.name, Level=level, Seed=SEED,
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
                g = region_metrics(clean, noisy, result, np.ones(clean.shape[:2], dtype=bool))
                color_scores = {}
                if color:
                    de = deltaE_ciede2000(clean_lab, rgb2lab(result / 255.0))
                    color_scores = dict(DeltaE00_mean=float(de.mean()), DeltaE00_p95=float(np.percentile(de, 95)))
                global_records.append({**metadata, **color_scores, 'Method': name, 'RMSE': g['RMSE'],
                    'PSNR': g['PSNR'], 'SSIM': structural_similarity(clean, result, data_range=255, channel_axis=-1 if color else None),
                    'Edge_F1_tol1': edge_f1(edges, result), 'Flat_pixels': int(flat.sum()),
                    'Flat_residual_std': float(residual.std()) if residual.size else np.nan,
                    'Flat_residual_bias': float(residual.mean()) if residual.size else np.nan,
                    'Flat_RMSE': float(np.sqrt(np.mean(residual**2))) if residual.size else np.nan,
                    'Time_s': elapsed})
            for family in FAMILIES:
                save_montage(clean, noisy, edges, distance, changed, outputs,
                             RESULTS_DIR / 'montages' / 'Impulse' / f'p_{round(level*100)}pct' / family / f'{path.stem}.png',
                             f'{dataset} | {path.name} | {family} | Salt & Pepper {level:.0%} | r={RADIUS}', family)
            print(f'{path.name} | {level:.0%} | changed={changed.sum()} | saved')
    df = pd.DataFrame(records)
    df.to_csv(tables_dir / 'regional_detailed.csv', index=False)
    summary = summarize_regions(df)
    summary.to_csv(tables_dir / 'regional_summary.csv', index=False)
    glob = pd.DataFrame(global_records)
    glob.to_csv(tables_dir / 'global_detailed.csv', index=False)
    global_summary = glob.groupby(['Level', 'Method'], as_index=False)[
         ['RMSE', 'PSNR', 'SSIM', 'Edge_F1_tol1', 'Flat_residual_std',
          'Flat_residual_bias', 'Flat_RMSE', 'Time_s'] + (['DeltaE00_mean', 'DeltaE00_p95'] if color else [])].mean()
    global_summary.to_csv(tables_dir / 'global_summary.csv', index=False)
    comparison = save_comparison(summary, glob, tables_dir)
    save_plots(summary, global_summary, RESULTS_DIR, dataset)

    subset = df[(df.Population == 'Changed') & df.Region.isin(['Near (d <= 2)', 'd > 5'])]
    paired = subset.pivot(index=['Image', 'Level', 'Method'], columns='Region',
                          values=['RMSE', 'Input_RMSE', 'Reduction_pct', 'Pixels'])
    paired.columns = [f'{metric}_{"Near" if region.startswith("Near") else "Far"}'
                      for metric, region in paired.columns]
    paired = paired.reset_index()
    paired['RMSE_Near_minus_Far'] = paired.RMSE_Near - paired.RMSE_Far
    paired['Reduction_Near_minus_Far'] = paired.Reduction_pct_Near - paired.Reduction_pct_Far
    paired.to_csv(tables_dir / 'paired_near_far.csv', index=False)
    print('\nMR vs original (positive RMSE improvement is better):')
    focus = comparison[comparison.Method.str.startswith('MR-')]
    print(focus[['Level', 'Method', 'Near_changed_RMSE_improvement_pct',
                 'Near_unchanged_RMSE_improvement_pct', 'PSNR_delta', 'SSIM_delta',
                 'Edge_F1_tol1_delta', 'Time_overhead_pct']].round(3).to_string(index=False))
    print('\nSaved to:', RESULTS_DIR)


def main():
    parser = argparse.ArgumentParser(description='MR experiment: impulse 20%, radius 2')
    parser.add_argument('--dataset', choices=['set12', 'bsds20', 'both'], default='both')
    parser.add_argument('--quick', action='store_true', help='First image per dataset; separate output folder')
    args = parser.parse_args()
    for dataset in DATASETS:
        if args.dataset in ('both', dataset.lower()):
            run_dataset(dataset, args.quick)


if __name__ == '__main__':
    main()
