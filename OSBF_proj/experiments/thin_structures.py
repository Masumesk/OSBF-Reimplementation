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
SIZE = 128
RADIUS = 2
WIDTHS = (1, 2, 3, 5)
ANGLES = (0, 45, 90)
ITERATIONS = (1, 10, 100, 1000)
SIGMAS = (0, 25)
SEED = 42
TIMING_REPEATS = 3
ROI_MARGIN = 16


PALETTES = {
    'Grayscale': (50.0, 200.0),
    'RGB': ((50., 100., 160.), (200., 160., 50.)),
}
ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = ROOT / 'results' / 'exp02_thin_structures_gray_rgb' / f'seed{SEED}'
FAMILIES = {'OSBF': osbf_numba, 'AOSBF': aosbf_numba}


def render_clean(features, mode):
    mask = np.logical_or.reduce(list(features.values()))
    background, foreground = PALETTES[mode]
    if mode == 'RGB':
        mask = mask[..., None]
    return np.where(mask, foreground, background).astype(np.float32)


def make_cases(mode):
    y, x = np.indices((SIZE, SIZE), dtype=np.float32)
    center = SIZE // 2

    for angle in ANGLES:
        theta = np.deg2rad(angle)
        sin_t = round(float(np.sin(theta)), 12)
        cos_t = round(float(np.cos(theta)), 12)
        distance = -(x - center) * sin_t + (y - center) * cos_t
        for width in WIDTHS:
            mask = (distance >= -width / 2) & (distance < width / 2)
            features = {'Line': mask}
            yield f'line_{width}px_{angle}deg', render_clean(features, mode), features, width, angle

    scale = SIZE / 128

    def pos(x, y):
        return int(round(x * scale)), int(round(y * scale))

    def blank():
        return np.zeros((SIZE, SIZE), np.uint8)

    masks = {}
    m = blank()
    cv2.line(m, pos(25, 26), pos(100, 26), 1, 1, cv2.LINE_8)
    masks['Line_1px'] = m.astype(bool)

    m = blank()
    a, b = pos(25, 40)
    c, _ = pos(100, 40)
    m[b:b + 2, a:c + 1] = 1
    masks['Line_2px'] = m.astype(bool)

    m = blank()
    for x0 in (30, 45, 60, 75, 90):
        a, b = pos(x0, 59)
        m[b, a] = 1
    masks['Dots_1px'] = m.astype(bool)

    m = blank()
    for x0 in (30, 45, 60, 75, 90):
        a, b = pos(x0, 73)
        m[b:b + 2, a:a + 2] = 1
    masks['Dots_2px'] = m.astype(bool)

    m = blank()
    cv2.putText(m, 'OSBF', pos(32, 100), cv2.FONT_HERSHEY_SIMPLEX,
                .45 * scale, 1, 1, cv2.LINE_8)
    masks['Small_text'] = m.astype(bool)
    yield 'mixed_details', render_clean(masks, mode), masks, None, None


def make_roi():
    if not 0 < ROI_MARGIN < SIZE // 2:
        raise ValueError('ROI_MARGIN must leave a nonempty central ROI')
    roi = np.zeros((SIZE, SIZE), dtype=bool)
    roi[ROI_MARGIN:-ROI_MARGIN, ROI_MARGIN:-ROI_MARGIN] = True
    return roi


def distance_to(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8),
                                 cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def make_masks(features, roi):
    foreground = np.logical_or.reduce(list(features.values()))
    flat = roi & (distance_to(foreground) > 5)
    regions = {}
    for name, mask in features.items():
        ring = roi & ~foreground & (distance_to(mask) <= RADIUS + 2)
        regions[name] = (roi & mask, ring)
    return flat, regions


def rmse(clean, result, mask):
    d = (result[mask] - clean[mask]).astype(np.float64)
    return float(np.sqrt(np.mean(d * d))) if d.size else np.nan


def foreground_coordinate(image, mode):
    background, foreground = (np.asarray(v, dtype=np.float64) for v in PALETTES[mode])
    delta = foreground - background
    residual = image.astype(np.float64) - background
    if mode == 'RGB':
        return np.sum(residual * delta, axis=-1) / np.sum(delta * delta)
    return residual / delta


def feature_metrics(clean, result, projected, mask, ring):
    contrast = (float(projected[mask].mean() - projected[ring].mean())
                if mask.any() and ring.any() else np.nan)
    predicted = projected >= 0.5
    tp = int((predicted & mask).sum())
    fp = int((predicted & ring).sum())
    n = int(mask.sum())
    return dict(
        Feature_pixels=n,
        Contrast_retention_pct=100 * contrast,
        Structure_RMSE=rmse(clean, result, mask),
        Near_background_RMSE=rmse(clean, result, ring),
        Recall_pct=100 * tp / n if n else np.nan,
        Local_precision_pct=100 * tp / (tp + fp) if tp + fp else np.nan,
        Local_area_ratio=(tp + fp) / n if n else np.nan,
    )


def global_metrics(clean, result, flat, mode, clean_lab=None):
    a = clean[ROI_MARGIN:-ROI_MARGIN, ROI_MARGIN:-ROI_MARGIN]
    b = result[ROI_MARGIN:-ROI_MARGIN, ROI_MARGIN:-ROI_MARGIN]
    scores = dict(
        PSNR=peak_signal_noise_ratio(a, b, data_range=255)
             if not np.array_equal(a, b) else np.inf,
        SSIM=structural_similarity(a, b, data_range=255,
                                   channel_axis=-1 if mode == 'RGB' else None),
        Flat_RMSE=rmse(clean, result, flat),
    )
    if mode == 'RGB':
        de = deltaE_ciede2000(clean_lab, rgb2lab(b / 255.0))
        scores.update(DeltaE00_mean=float(de.mean()),
                      DeltaE00_p95=float(np.percentile(de, 95)))
    return scores


def baseline_methods():
    k = 2 * RADIUS + 1
    return {
        'Box': lambda im: cv2.boxFilter(im, -1, (k, k), normalize=True,
                                       borderType=cv2.BORDER_REPLICATE),
        'Gaussian': lambda im: cv2.GaussianBlur(im, (k, k), 1.,
                                               borderType=cv2.BORDER_REPLICATE),
        'Median': lambda im: cv2.medianBlur(im, 5),
        'Bilateral': lambda im: cv2.bilateralFilter(im, 5, 40, 3,
                                                    borderType=cv2.BORDER_REPLICATE),
    }


def filter_methods():
    methods = {(name, 1): fn for name, fn in baseline_methods().items()}
    for family, fn in FAMILIES.items():
        for t in ITERATIONS:
            methods[family, t] = (
                lambda im, fn=fn, t=t:
                fn(im, RADIUS, t, robust=False, line_windows=False)
            )
    return methods


def timed_methods(noisy, methods, case_index, sigma):
    order_rng = np.random.default_rng([SEED, case_index, int(sigma), 991])
    keys = list(methods)
    samples = {key: [] for key in keys}
    outputs = {}
    for _ in range(TIMING_REPEATS):
        for index in order_rng.permutation(len(keys)):
            key = keys[index]
            start = time.perf_counter()
            result = methods[key](noisy)
            samples[key].append(time.perf_counter() - start)
            outputs[key] = np.clip(result, 0, 255)
    return {key: (outputs[key], float(np.median(samples[key]))) for key in keys}


def show_image(ax, im, title):
    if im.ndim == 3:
        ax.imshow(np.clip(im / 255.0, 0, 1), interpolation='nearest')
    else:
        ax.imshow(im, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    ax.set_title(title, fontsize=11)
    ax.axis('off')


def save_montage(clean, noisy, outputs, case, sigma, mode, results_dir):
    fig, axes = plt.subplots(3, len(ITERATIONS), figsize=(12, 9), squeeze=False)
    references = [
        ('Clean', clean),
        ('Input' if sigma == 0 else 'Noisy', noisy),
        ('Gaussian | 5x5', outputs['Gaussian', 1]),
        ('Median | 5x5', outputs['Median', 1]),
    ]
    for ax, (title, im) in zip(axes[0], references):
        show_image(ax, im, title)
    for row, family in enumerate(FAMILIES, start=1):
        for col, t in enumerate(ITERATIONS):
            show_image(axes[row, col], outputs[family, t], f'{family} | t={t}')
    fig.suptitle(f'{mode} | {case} | Gaussian sigma={sigma} | r={RADIUS}',
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .95))
    path = results_dir / 'montages' / f'sigma_{sigma}' / f'{case}.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_profile(clean, noisy, outputs, case, sigma, angle, mode, results_dir):
    if angle not in (0, 90):
        return

    c = SIZE // 2
    m = ROI_MARGIN

    def profile(im):
        if mode == 'RGB':
            im = 100 * foreground_coordinate(im, mode)
        p = im[:, m:-m].mean(axis=1) if angle == 0 else im[m:-m, :].mean(axis=0)
        return p[c - 12:c + 13]

    ylabel = 'Intensity' if mode == 'Grayscale' else 'Foreground coordinate (%)'
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, squeeze=False)
    for ax, family in zip(axes.flat, FAMILIES):
        ax.plot(range(-12, 13), profile(clean), label='Clean',
                color='black', linewidth=2)
        if sigma:
            ax.plot(range(-12, 13), profile(noisy), label='Noisy', alpha=.6)
        for t in ITERATIONS:
            ax.plot(range(-12, 13), profile(outputs[family, t]), label=f't={t}')
        ax.set(title=family, xlabel='Offset across line (px)', ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle(f'{mode} | {case} | sigma={sigma}')
    fig.tight_layout()
    path = results_dir / 'profiles' / f'sigma_{sigma}' / f'{case}.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_plots(features, glob, mode, results_dir):
    plot_dir = results_dir / 'plots'
    line_dir = plot_dir / 'lines'
    mixed_dir = plot_dir / 'mixed'
    line_dir.mkdir(parents=True, exist_ok=True)
    mixed_dir.mkdir(parents=True, exist_ok=True)
    fm = features[features.Method.isin(FAMILIES)]
    gm = glob[glob.Method.isin(FAMILIES)]

    feature_metrics_to_plot = ('Contrast_retention_pct', 'Structure_RMSE', 'Recall_pct')
    global_metrics_to_plot = ['SSIM', 'Flat_RMSE', 'Time_s']
    if mode == 'RGB':
        global_metrics_to_plot.append('DeltaE00_mean')

    for sigma in SIGMAS:
        for metric in (*feature_metrics_to_plot, *global_metrics_to_plot):
            source = gm if metric in global_metrics_to_plot else fm
            subset = source[(source.Sigma == sigma) & source.Width.notna()]
            if subset.empty:
                continue
            fig, axes = plt.subplots(2, len(ANGLES),
                                     figsize=(4.5 * len(ANGLES), 7),
                                     squeeze=False, sharey=True)
            for row, family in enumerate(FAMILIES):
                for col, angle in enumerate(ANGLES):
                    ax = axes[row, col]
                    for width in WIDTHS:
                        p = subset[(subset.Method == family) &
                                   (subset.Angle == angle) &
                                   (subset.Width == width)].sort_values('Iterations')
                        if not p.empty:
                            ax.plot(p.Iterations, p[metric], marker='o',
                                    label=f'{width} px')
                    ax.set_xscale('log')
                    ax.set_xticks(ITERATIONS, [str(t) for t in ITERATIONS])
                    ax.set_title(f'{family} | {angle} deg')
                    ax.grid(alpha=.3)
                    ax.set_xlabel('Iterations')
                    if col == 0:
                        ax.set_ylabel(metric)
                    if ax.has_data():
                        ax.legend()
            fig.suptitle(f'{mode} | {metric} | sigma={sigma} | r={RADIUS}')
            fig.tight_layout()
            fig.savefig(line_dir / f'{metric}_sigma_{sigma}.png', dpi=180)
            plt.close(fig)

        subset = fm[(fm.Sigma == sigma) & (fm.Case == 'mixed_details')]
        if subset.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, squeeze=False)
        for ax, family in zip(axes.flat, FAMILIES):
            for name, p in subset[subset.Method == family].groupby('Feature'):
                p = p.sort_values('Iterations')
                ax.plot(p.Iterations, p.Contrast_retention_pct, marker='o', label=name)
            ax.set_xscale('log')
            ax.set_xticks(ITERATIONS, [str(t) for t in ITERATIONS])
            ax.set(title=family, xlabel='Iterations', ylabel='Contrast retention (%)')
            ax.grid(alpha=.3)
            ax.legend()
        fig.suptitle(f'{mode} | Mixed details | sigma={sigma}')
        fig.tight_layout()
        fig.savefig(mixed_dir / f'Mixed_contrast_sigma_{sigma}.png', dpi=180)
        plt.close(fig)


def run_mode(mode, quick=False):
    results_dir = (RESULTS_ROOT / 'quick' if quick else RESULTS_ROOT) / mode
    tables = results_dir / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    config = dict(mode=mode, seed=SEED, size=SIZE, radius=RADIUS, widths=WIDTHS,
                  angles=ANGLES, iterations=ITERATIONS, sigmas=SIGMAS,
                  background=PALETTES[mode][0], foreground=PALETTES[mode][1],
                  roi_margin=ROI_MARGIN, timing_repeats=TIMING_REPEATS,
                  opencv_threads=1, robust=False, line_windows=False,
                  synthetic=True, quick=quick,
                  noise='Gaussian, independent per channel, clipped to [0,255]',
                  rgb_feature_metric='projection on foreground minus background',
                  conventional_filters='one application, same as previous baseline')
    (results_dir / 'config.json').write_text(json.dumps(config, indent=2),
                                            encoding='utf-8')

    methods = filter_methods()
    sample = np.zeros((SIZE, SIZE, 3) if mode == 'RGB' else (SIZE, SIZE),
                      dtype=np.float32)
    for (name, t), fn in methods.items():
        if t == 1:
            fn(sample)  

    roi = make_roi()
    feature_rows, global_rows = [], []

    for case_index, (case, clean, features, width, angle) in enumerate(make_cases(mode)):
        flat, regions = make_masks(features, roi)
        clean_lab = (rgb2lab(clean[ROI_MARGIN:-ROI_MARGIN,
                                  ROI_MARGIN:-ROI_MARGIN] / 255.0)
                     if mode == 'RGB' else None)
        for sigma in SIGMAS:
            rng = np.random.default_rng(SEED)
            noisy = np.clip(clean + rng.normal(0, sigma, clean.shape).astype(np.float32),
                            0, 255)
            measured = timed_methods(noisy, methods, case_index, sigma)
            outputs = {key: result for key, (result, elapsed) in measured.items()}

            def record(name, t, result, elapsed):
                meta = dict(Mode=mode, Case=case, Width=width, Angle=angle,
                            Sigma=sigma, Seed=SEED, Radius=RADIUS, Method=name,
                            Iterations=t)
                global_rows.append({**meta,
                                    **global_metrics(clean, result, flat, mode, clean_lab),
                                    'Time_s': elapsed})
                projected = foreground_coordinate(result, mode)
                for feature, (mask, ring) in regions.items():
                    feature_rows.append({
                        **meta, 'Feature': feature,
                        **feature_metrics(clean, result, projected, mask, ring),
                    })

            record('Input', 0, noisy, 0.)
            for (name, t), (result, elapsed) in measured.items():
                record(name, t, result, elapsed)

            save_montage(clean, noisy, outputs, case, sigma, mode, results_dir)
            save_profile(clean, noisy, outputs, case, sigma, angle, mode, results_dir)
            print(f'{mode} | {case} | sigma={sigma} | saved', flush=True)

        if quick:
            break

    f = pd.DataFrame(feature_rows)
    g = pd.DataFrame(global_rows)
    f.to_csv(tables / 'structure_results.csv', index=False)
    g.to_csv(tables / 'global_results.csv', index=False)
    save_plots(f, g, mode, results_dir)
    focus = f[(f.Sigma == 0) & (f.Angle == 90) & f.Method.isin(FAMILIES)]
    if not focus.empty:
        print('\nClean vertical lines: contrast retention (%)')
        print(focus.pivot(index=['Method', 'Width'], columns='Iterations',
                          values='Contrast_retention_pct').round(2).to_string())
    print('\nSaved to:', results_dir)


def main():
    parser = argparse.ArgumentParser(description='Experiment 02a: synthetic thin structures')
    parser.add_argument('--mode', choices=['grayscale', 'rgb', 'both'], default='both')
    parser.add_argument('--quick', action='store_true',
                        help='First synthetic case in a separate output folder')
    args = parser.parse_args()
    for mode in PALETTES:
        if args.mode in ('both', mode.lower()):
            run_mode(mode, quick=args.quick)


if __name__ == '__main__':
    main()
