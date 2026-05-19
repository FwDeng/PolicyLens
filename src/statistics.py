import os
import logging
import requests

import torch
import torch.nn.functional as F
import pandas as pd

from src.text_processor import causal_variable_process

logger = logging.getLogger("traffictext.statistics")


def compute_keyword_frequency(extracted_data_list):
    freq = {}
    for record in extracted_data_list:
        kw = record.get("key_word", "").strip()
        if kw:
            freq[kw] = freq.get(kw, 0) + 1
    logger.info("Computed keyword frequency for %d unique keywords.", len(freq))
    return freq


def map_keywords_to_categories(keyword_freq, mapping_df, translate_dict):
    rows = []
    for kw, count in keyword_freq.items():
        match = mapping_df[mapping_df["Key_word"] == kw]
        if not match.empty:
            cat = match.iloc[0]["Category"]
            cat_en = translate_dict.get(cat, cat)
            rows.append({"Category": cat, "Category_en": cat_en, "Count": count})
        else:
            rows.append({"Category": kw, "Category_en": kw, "Count": count})

    df = pd.DataFrame(rows)
    logger.info("Mapped %d keywords to categories.", len(df))
    return df


def aggregate_keyword_stats(category_df):
    agg = (
        category_df.groupby(["Category", "Category_en"])["Count"]
        .sum()
        .reset_index()
        .sort_values("Count", ascending=False)
    )
    return agg


def compute_location_frequency(extracted_data_list):
    freq = {}
    for record in extracted_data_list:
        loc = record.get("location", "").strip()
        if loc:
            freq[loc] = freq.get(loc, 0) + 1
    logger.info("Computed location frequency for %d unique locations.", len(freq))
    return freq


def geocode_location(location_name, config):
    geo_cfg = config["geocoding"]
    params = {
        "key": geo_cfg["api_key"],
        "address": location_name,
    }
    try:
        resp = requests.get(geo_cfg["api_url"], params=params, timeout=10)
        data = resp.json()
        if data.get("status") == "1" and data.get("geocodes"):
            coords = data["geocodes"][0]["location"].split(",")
            return float(coords[0]), float(coords[1])
    except Exception as exc:
        logger.error("Geocoding failed for '%s': %s", location_name, exc)
    return None


def geocode_locations(location_freq, config):
    results = []
    for name, count in location_freq.items():
        coords = geocode_location(name, config)
        if coords:
            results.append({
                "name": name,
                "count": count,
                "longitude": coords[0],
                "latitude": coords[1],
            })
        else:
            logger.warning("Skipping un-geocodable location: %s", name)
    logger.info("Geocoded %d / %d locations.", len(results), len(location_freq))
    return results


def build_geodataframe(geocoded_locations):
    import geopandas as gpd
    from shapely.geometry import Point

    df = pd.DataFrame(geocoded_locations)
    geometry = [Point(row["longitude"], row["latitude"]) for _, row in df.iterrows()]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    logger.info("Built GeoDataFrame with %d records.", len(gdf))
    return gdf


def extract_causal_nodes(extracted_data_list):
    word_list = []
    for record in extracted_data_list:
        causal_variables = record.get("causal_variables_en", {})
        causal_variables = causal_variable_process(causal_variables)
        for value in causal_variables.values():
            if isinstance(value, list):
                word_list.extend(v.replace("_", " ") for v in value)
            elif isinstance(value, str):
                word_list.append(value.replace("_", " "))
    unique = list(set(word_list))
    logger.info("Extracted %d unique causal node names.", len(unique))
    return unique


def fast_cosine_similarity(embeddings):
    if not isinstance(embeddings, torch.Tensor):
        embeddings = torch.tensor(embeddings, device="cuda")
    elif not embeddings.is_cuda:
        embeddings = embeddings.cuda()

    # L2-normalise
    embeddings = F.normalize(embeddings, p=2, dim=1)

    sim_matrix = torch.mm(embeddings, embeddings.T)
    return sim_matrix.clamp(-1, 1)


def compute_similarity_matrix(word_list, config):
    from sentence_transformers import SentenceTransformer

    emb_cfg = config["embedding"]
    logger.info(
        "Loading sentence-transformer '%s' on %s ...",
        emb_cfg["model_name"],
        emb_cfg["device"],
    )
    model = SentenceTransformer(
        emb_cfg["model_name"],
        device=emb_cfg["device"],
    )
    embeddings = model.encode(word_list, batch_size=emb_cfg["batch_size"])
    sim_matrix = fast_cosine_similarity(embeddings)
    logger.info("Similarity matrix shape: %s", sim_matrix.shape)
    return sim_matrix
