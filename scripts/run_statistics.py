import argparse
import glob
import json
import os
import sys
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config, setup_logging
from src.data_manager import ensure_directories
from src.statistics import (
    compute_keyword_frequency,
    aggregate_keyword_stats,
    compute_location_frequency,
    geocode_locations,
    build_geodataframe,
    extract_causal_nodes,
    compute_similarity_matrix,
)
from src.visualization import (
    setup_matplotlib,
    plot_keyword_frequency,
    plot_similarity_heatmap,
)

logger = logging.getLogger("traffictext.statistics_runner")


def _load_extracted_data(config):
    output_dir = config["data"]["output_dir"]
    pattern = os.path.join(output_dir, "corpus_*.json")
    files = sorted(glob.glob(pattern))
    data = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data.append(json.load(f))
    logger.info("Loaded %d extracted result files.", len(data))
    return data


def main(config=None):
    if config is None:
        parser = argparse.ArgumentParser(
            description="Statistical Analysis"
        )
        parser.add_argument(
            "--config", default="config/settings.yaml",
            help="Path to YAML config file",
        )
        args = parser.parse_args()
        config = load_config(args.config)
        setup_logging()

    ensure_directories(config)
    setup_matplotlib(config)

    extracted_data = _load_extracted_data(config)
    if not extracted_data:
        logger.warning("No extracted data found. Run the LLM stage first.")
        return

    output_dir = config["data"]["output_dir"]

    logger.info("--- Keyword Frequency Analysis ---")
    kw_freq = compute_keyword_frequency(extracted_data)

    translate_dict = config.get("analysis", {}).get("translate_dict", {})
    import pandas as pd
    cat_rows = []
    for kw, count in kw_freq.items():
        cat_en = translate_dict.get(kw, kw)
        cat_rows.append({"Category": kw, "Category_en": cat_en, "Count": count})
    cat_df = pd.DataFrame(cat_rows)
    agg_df = aggregate_keyword_stats(cat_df)

    plot_keyword_frequency(
        agg_df,
        os.path.join(output_dir, "keyword_frequency.png"),
    )

    logger.info("--- Location Analysis ---")
    loc_freq = compute_location_frequency(extracted_data)
    if loc_freq:
        geocoded = geocode_locations(loc_freq, config)
        if geocoded:
            gdf = build_geodataframe(geocoded)
            from src.data_manager import save_geojson
            save_geojson(gdf, os.path.join(output_dir, "locations.geojson"))

    logger.info("--- Causal Node Similarity ---")
    word_list = extract_causal_nodes(extracted_data)
    if word_list:
        try:
            sim_matrix = compute_similarity_matrix(word_list, config)
            plot_similarity_heatmap(
                sim_matrix,
                word_list,
                os.path.join(output_dir, "similarity_heatmap.png"),
            )
        except Exception as exc:
            logger.error("Similarity analysis failed: %s", exc)

    logger.info("Statistical analysis complete.")


if __name__ == "__main__":
    main()
