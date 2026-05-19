import os
import logging

import matplotlib.pyplot as plt
import matplotlib
import pandas as pd

logger = logging.getLogger("traffictext.visualization")


def setup_matplotlib(config):
    vis_cfg = config.get("visualization", {})
    font_path = vis_cfg.get("font_path")
    font_family = vis_cfg.get("font_family", "Arial")
    dpi = vis_cfg.get("figure_dpi", 300)

    matplotlib.rcParams["figure.dpi"] = dpi
    matplotlib.rcParams["axes.unicode_minus"] = False

    if font_path and os.path.isfile(font_path):
        from matplotlib import font_manager
        font_manager.fontManager.addfont(font_path)
        matplotlib.rcParams["font.family"] = font_family
        logger.info("Matplotlib font set to %s from %s", font_family, font_path)
    else:
        logger.info("Using default matplotlib font settings.")


def plot_keyword_frequency(keyword_df, output_path, top_n=20):
    df = keyword_df.sort_values("Count", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(df["Category_en"], df["Count"], color="#4e79a7")
    ax.set_xlabel("Frequency", fontsize=12)
    ax.set_title("Top Keyword Categories (Transportation Policy)", fontsize=14)
    ax.tick_params(axis="y", labelsize=10)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Keyword frequency chart saved to %s", output_path)


def plot_spatial_distribution(gdf, china_boundary_path, output_path):
    import geopandas as gpd

    china = gpd.read_file(china_boundary_path)

    fig, ax = plt.subplots(figsize=(12, 10))
    china.plot(ax=ax, color="lightgrey", edgecolor="white")
    gdf.plot(
        ax=ax,
        column="count",
        cmap="OrRd",
        legend=True,
        markersize=gdf["count"] * 3,
        alpha=0.7,
    )
    ax.set_title("Spatial Distribution of Transportation Policy News", fontsize=14)
    ax.set_axis_off()
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Spatial distribution map saved to %s", output_path)


def plot_similarity_heatmap(sim_matrix, labels, output_path, top_n=50):
    import numpy as np

    mat = sim_matrix
    if hasattr(mat, "cpu"):
        mat = mat.cpu().numpy()

    n = min(top_n, len(labels))
    mat = mat[:n, :n]
    labels = labels[:n]

    fig, ax = plt.subplots(figsize=(12, 10))
    cax = ax.imshow(mat, cmap="YlOrRd", interpolation="nearest")
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_title("Causal Node Similarity Matrix", fontsize=14)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Similarity heatmap saved to %s", output_path)
