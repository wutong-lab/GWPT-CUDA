"""Dependency-light corner plot for the cold PT posterior.

A lower-triangle plot built directly with Matplotlib. It shows 1-D densities on the diagonal,
2-D histograms with 50%/90% contours below, and median +/- 16/84 titles.
"""
from __future__ import annotations

import numpy as np


PRIMARY_LABELS = (
    r"$M_c$",
    r"$q$",
    r"$\chi_{\rm eff}$",
    r"$\chi_p$",
    r"$d_L$",
    r"$\cos\theta_{jn}$",
)


def primary_columns(physical):
    """physical shape [draw, group, walker, 55] -> [N, 6] primary parameters."""
    p = np.asarray(physical, dtype=np.float64)
    if p.ndim == 4:
        p = p.reshape(-1, p.shape[-1])
    q = p[:, 1]
    a1 = p[:, 2]
    a2 = p[:, 3]
    t1 = p[:, 4]
    t2 = p[:, 5]
    chi_eff = (a1 * np.cos(t1) + q * a2 * np.cos(t2)) / (1.0 + q)
    chi_p = np.maximum(a1 * np.sin(t1), q * (4 * q + 3) / (4 + 3 * q) * a2 * np.sin(t2))
    columns = np.column_stack(
        (p[:, 0], q, chi_eff, chi_p, p[:, 10], np.cos(p[:, 8]))
    )
    return columns


def make_corner(physical, out_path, title, max_samples=30000, seed=7):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = primary_columns(physical)
    finite = np.all(np.isfinite(samples), axis=1)
    samples = samples[finite]
    if samples.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        index = rng.choice(samples.shape[0], size=max_samples, replace=False)
        samples = samples[index]

    dim = samples.shape[1]
    fig, axes = plt.subplots(dim, dim, figsize=(13, 13))
    for i in range(dim):
        for j in range(dim):
            ax = axes[i, j]
            if i == j:
                values = samples[:, i]
                ax.hist(values, bins=50, density=True, color="#2374ab", alpha=0.8)
                q16, q50, q84 = np.quantile(values, [0.16, 0.50, 0.84])
                for q in (q16, q50, q84):
                    ax.axvline(q, color="k", lw=0.7, ls="--" if q != q50 else "-")
                ax.set_title(
                    f"{PRIMARY_LABELS[i]}\n{q50:.4g} +{q84 - q50:.2g} -{q50 - q16:.2g}",
                    fontsize=9,
                )
            elif i > j:
                x = samples[:, j]
                y = samples[:, i]
                hist, xedges, yedges = np.histogram2d(x, y, bins=40)
                xc = 0.5 * (xedges[:-1] + xedges[1:])
                yc = 0.5 * (yedges[:-1] + yedges[1:])
                ax.hist2d(x, y, bins=40, cmap="Blues", cmin=1)
                flat = np.sort(hist.ravel())[::-1]
                cumulative = np.cumsum(flat) / flat.sum()
                levels = []
                for fraction in (0.5, 0.9):
                    value = flat[min(np.searchsorted(cumulative, fraction), len(flat) - 1)]
                    if value > 0:
                        levels.append(value)
                levels = sorted(set(levels))
                if levels:
                    ax.contour(xc, yc, hist.T, levels=levels,
                               colors=["#08306b", "#4292c6"][: len(levels)], linewidths=0.8)
            else:
                ax.axis("off")
            if i == dim - 1:
                ax.set_xlabel(PRIMARY_LABELS[j], fontsize=9)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(PRIMARY_LABELS[i], fontsize=9)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=12)
    fig.subplots_adjust(left=0.08, bottom=0.06, right=0.98, top=0.94, wspace=0.05, hspace=0.05)
    out_path = str(out_path)
    fig.savefig(out_path, dpi=140)
    if out_path.endswith(".png"):
        fig.savefig(out_path[:-4] + ".pdf")
    plt.close(fig)
    return out_path
