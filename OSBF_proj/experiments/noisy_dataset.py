import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba

cv2.setNumThreads(1)

RADIUS = 2
ITERATIONS = [1, 10, 30]
SEED = 42
NOISE_SETTINGS = [("Gaussian", s) for s in (10, 25, 50)] + [("Impulse", p) for p in (0.05, 0.20, 0.40)]
ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "datasets" / "Set12"
RESULTS_DIR = ROOT / "results" / "exp01_noise_baseline" / f"seed{SEED}"
TABLES_DIR = RESULTS_DIR / "tables"
PLOTS_DIR = RESULTS_DIR / "plots"
MONTAGES_DIR = RESULTS_DIR / "montages"

ZOOM_REGIONS = {"01": (0.25, 0.75, 0.15, 0.75)}

COMPARISON_METHODS = ["Noisy", "Box", "Gaussian", "Median", "Bilateral", "OSBF_10", "AOSBF_10"]
ITERATION_METHODS = ["Noisy", "OSBF_1", "OSBF_10", "OSBF_30"]
MONTAGE_ORDER = ["Clean", "Noisy", "Box", "Gaussian", "Median", "Bilateral",
                 "OSBF_1", "AOSBF_1", "OSBF_10", "AOSBF_10", "OSBF_30", "AOSBF_30"]

STYLES = {
    "Noisy": dict(color="0.45", marker="x", linestyle=":"),
    "Box": dict(color="tab:purple", marker="s"),
    "Gaussian": dict(color="tab:brown", marker="^"),
    "Median": dict(color="tab:green", marker="D"),
    "Bilateral": dict(color="tab:red", marker="v"),
    "OSBF_1": dict(color="tab:orange", marker="o"),
    "OSBF_10": dict(color="tab:blue", marker="o"),
    "OSBF_30": dict(color="tab:cyan", marker="o"),
    "AOSBF_10": dict(color="tab:blue", marker="s", linestyle="--",markerfacecolor="none"),
}


def add_noise(image, noise_type, level, rng):
    if noise_type == "Gaussian":
        noise = rng.normal(0, level, image.shape).astype(np.float32)
        return np.clip(image + noise, 0, 255)
    noisy = image.copy()
    random_map = rng.random(image.shape)
    noisy[random_map < level / 2] = 0
    noisy[random_map >= 1 - level / 2] = 255
    return noisy


def evaluate(clean, result):
    result = np.clip(result, 0, 255)
    return {
        "PSNR": peak_signal_noise_ratio(clean, result, data_range=255),
        "SSIM": structural_similarity(clean, result, data_range=255),
        "RMSE": float(np.sqrt(np.mean((clean - result) ** 2)))
    }


def get_methods():
    k = 2 * RADIUS + 1
    methods = {
        "Box": lambda im: cv2.boxFilter(im, -1, (k, k), normalize=True, borderType=cv2.BORDER_REPLICATE),
        "Gaussian": lambda im: cv2.GaussianBlur(im, (k, k), sigmaX=1.0, borderType=cv2.BORDER_REPLICATE),
        "Median": lambda im: cv2.medianBlur(im, 5),
        "Bilateral": lambda im: cv2.bilateralFilter(im, d=5, sigmaColor=40, sigmaSpace=3, borderType=cv2.BORDER_REPLICATE)
    }
    for t in ITERATIONS:
        methods[f"OSBF_{t}"] = lambda im, t=t: osbf_numba(im, RADIUS, t)
    for t in ITERATIONS:
        methods[f"AOSBF_{t}"] = lambda im, t=t: aosbf_numba(im, RADIUS, t)
    return methods


def save_montage(images, scores, title, path, crop=None):
    images = {name: images[name] for name in MONTAGE_ORDER if name in images}
    cols = 4
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows), squeeze=False, layout="constrained")
    fig.suptitle(title, fontsize=15)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, image) in zip(axes.flat, images.items()):
        if crop is not None:
            y0, y1, x0, x1 = crop
            h, w = image.shape
            image = image[int(y0*h):int(y1*h), int(x0*w):int(x1*w)]
        ax.imshow(image, cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest")
        if name in scores and crop is None:
            s = scores[name]
            name += f'\nPSNR: {s["PSNR"]:.2f} dB | SSIM: {s["SSIM"]:.3f}'
        ax.set_title(name, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_plots(summary):
    plot_groups = {"comparison": COMPARISON_METHODS, "iterations": ITERATION_METHODS,}

    for folder, selected_methods in plot_groups.items():
        plot_dir = PLOTS_DIR / folder
        plot_dir.mkdir(parents=True, exist_ok=True)

        for noise_type in ("Gaussian", "Impulse"):
            subset = summary[summary["Noise"] == noise_type]

            for metric in ("PSNR", "SSIM"):
                fig, ax = plt.subplots(figsize=(10, 6))

                for name in selected_methods:
                    group = subset[subset["Method"] == name].sort_values("Level")
                    if group.empty:
                        continue
                    ax.plot(group["Level"], group[metric],
                            label=name, linewidth=1.8, **STYLES[name])

                levels = sorted(subset["Level"].unique())
                ax.set_xticks(levels)
                if noise_type == "Gaussian":
                    ax.set_xlabel("Noise sigma")
                    ax.set_xticklabels([f"{v:g}" for v in levels])
                else:
                    ax.set_xlabel("Impulse noise probability")
                    ax.set_xticklabels([f"{v:.0%}" for v in levels])

                ax.set_ylabel("PSNR (dB)" if metric == "PSNR" else metric)
                description = ("Filter comparison" if folder == "comparison"
                               else "Effect of OSBF iterations")
                ax.set_title(f"{description} | {noise_type} | {metric}\n"
                             f"Set12 | r={RADIUS} | seed={SEED}")
                ax.grid(True, alpha=0.3)
                ax.legend(ncol=2)
                fig.tight_layout()
                fig.savefig(plot_dir / f"{noise_type}_{metric}.png", dpi=200)
                plt.close(fig)


def main():
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    image_paths = sorted(p for p in DATASET_DIR.iterdir()
                         if p.is_file() and p.suffix.lower() in extensions)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {DATASET_DIR}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    methods = get_methods()
    records = []

   
    sample = np.zeros((64, 64), dtype=np.float32)
    for method in methods.values():
        method(sample)

    print(f"Images: {len(image_paths)} | Seed: {SEED}")
    for image_index, path in enumerate(image_paths):
        clean = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if clean is None:
            raise ValueError(f"Cannot read {path}")
        clean = clean.astype(np.float32)

        for noise_type, level in NOISE_SETTINGS:
           
            rng = np.random.default_rng([SEED, image_index])
            noisy = add_noise(clean, noise_type, level, rng)
            images = {"Clean": clean, "Noisy": noisy}
            scores = {"Noisy": evaluate(clean, noisy)}
            metadata = {"Image": path.name, "Noise": noise_type, "Level": level, "Seed": SEED}
            records.append({**metadata, "Method": "Noisy", **scores["Noisy"], "Time": 0.0})

            for name, method in methods.items():
                start = time.perf_counter()
                result = method(noisy)
                elapsed = time.perf_counter() - start
                scores[name] = evaluate(clean, result)
                images[name] = result
                records.append({**metadata, "Method": name,
                                **scores[name], "Time": elapsed})

            level_name = (f"sigma_{int(level)}" if noise_type == "Gaussian"
                          else f"p_{round(level * 100)}pct")
            title = f"{path.name} | {noise_type} | {level_name} | Seed {SEED}"
            save_path = MONTAGES_DIR / noise_type / level_name / f"{path.stem}.png"
            save_montage(images, scores, title, save_path)

            if path.stem in ZOOM_REGIONS:
                zoom_path = (RESULTS_DIR / "zoomed" / noise_type / level_name / f"{path.stem}.png")
                save_montage(images, scores, title + " | Detail crop", zoom_path, crop=ZOOM_REGIONS[path.stem])

            print(f"Saved: {noise_type} / {level_name} / {path.name}")

    df = pd.DataFrame(records)
    df.to_csv(TABLES_DIR / "detailed_results.csv", index=False)
    summary = (df.groupby(["Noise", "Level", "Method"], as_index=False) [["PSNR", "SSIM", "RMSE", "Time"]].mean())
    summary.to_csv(TABLES_DIR / "summary_results.csv", index=False)
    save_plots(summary)
    print(summary.round(4).to_string(index=False))
    print("\nResults saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
