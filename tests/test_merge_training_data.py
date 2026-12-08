from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point

from merge_training_data import (
    OUTPUT_COLUMNS,
    map_label_to_class_id,
    merge_training_files,
    normalize_label_text,
)


def test_label_normalization_and_mapping():
    assert normalize_label_text("  (Rain_tree) ") == "rain tree"
    assert normalize_label_text("Yaka / Tagitagi") == "yaka/tagitagi"
    assert map_label_to_class_id("African_Tulip") == 2
    assert map_label_to_class_id("Spathodea_campanulata") == 2
    assert map_label_to_class_id("Cordia_Alliodora") == 3
    assert map_label_to_class_id("Mongkey jack") == 8
    assert map_label_to_class_id("InlandWater/Wetland") == 10
    assert map_label_to_class_id("Pinnacle Forest") == 11
    assert map_label_to_class_id("Pinncle Forest") == 11
    assert map_label_to_class_id("Mining/Rock") == 11
    assert map_label_to_class_id("unknown_species_xyz") is None


def test_merge_training_files_priority_dedup_nauru_and_fallbacks(tmp_path: Path):
    # Higher-priority file: PineFocus.geojson (with Z coordinate to verify 2D stripping)
    pf = gpd.GeoDataFrame(
        {
            "Species": ["African Tulip", "Forest"],
            "Random Forest": [2, 8],
            "Date": ["2025-05-01", None],
            "geometry": [Point(178.4, -17.7, 10.0), Point(178.5, -17.8, 20.0)],
        },
        crs="EPSG:4326",
    )
    pf.to_file(tmp_path / "PineFocus.geojson", driver="GeoJSON")

    # Lower-priority file: overlapping point with conflicting class + unique point + RF fallback
    ic6 = gpd.GeoDataFrame(
        {
            "Invasive": ["Cordia_Salmwood", None, "Merremia_Peltata"],
            "randomforest": [1, 8, 3],
            "geometry": [
                Point(178.4, -17.7),  # duplicate of PineFocus -> PineFocus should win
                Point(
                    168.3, -17.6
                ),  # Vanuatu point with null text, code 8 -> Settlements (9)
                Point(-175.2, -21.2),  # Tonga point -> Merremia Peltata (4)
            ],
        },
        crs="EPSG:4326",
    )
    ic6.to_file(tmp_path / "InvasiveClean6.geojson", driver="GeoJSON")

    # Nauru file: included by default, pinnacle/mining -> Other (11), Forest -> Native Forest (8)
    nauru = gpd.GeoDataFrame(
        {
            "LULC": ["Pinnacle Forest", "Mining/Rock", "Forest"],
            "geometry": [
                Point(166.91, -0.51),
                Point(166.92, -0.52),
                Point(166.93, -0.53),
            ],
        },
        crs="EPSG:4326",
    )
    nauru.to_file(tmp_path / "LULCNauru.geojson", driver="GeoJSON")

    out_path = tmp_path / "out" / "merged.geojson"
    gdf, stats = merge_training_files(tmp_path, out_path)

    assert out_path.exists()
    assert list(gdf.columns) == OUTPUT_COLUMNS
    assert not gdf.geometry.has_z.any()
    assert stats.files_processed == 3
    assert stats.files_excluded == 0
    assert stats.duplicates_removed == 1
    assert stats.label_conflicts_resolved == 1
    assert stats.final_rows == 7

    # Duplicate at (178.4, -17.7) came from PineFocus (class 2, Fiji)
    row_dup = gdf.loc[gdf["source_file"] == "PineFocus.geojson"].iloc[0]
    assert row_dup["class_id"] == 2
    assert row_dup["country"] == "Fiji"
    assert row_dup["date"].startswith("2025-05-01")

    # InvasiveClean6 fallback code 8 -> Settlements (9) in Vanuatu
    row_van = gdf.loc[gdf["country"] == "Vanuatu"].iloc[0]
    assert row_van["class_id"] == 9
    assert row_van["class_name"] == "Settlements"

    # Tonga point
    row_ton = gdf.loc[gdf["country"] == "Tonga"].iloc[0]
    assert row_ton["class_id"] == 4
    assert row_ton["class_name"] == "Merremia Peltata"

    # Nauru points: Pinnacle Forest & Mining/Rock -> 11 (Other), Forest -> 8 (Native Forest)
    nauru_rows = gdf.loc[gdf["country"] == "Nauru"].reset_index(drop=True)
    assert list(nauru_rows["class_id"]) == [11, 11, 8]
    assert list(nauru_rows["class_name"]) == ["Other", "Other", "Native Forest"]

    # Explicit exclude still works when requested
    gdf_excl, stats_excl = merge_training_files(
        tmp_path, tmp_path / "out" / "no_nauru.geojson", exclude={"LULCNauru.geojson"}
    )
    assert stats_excl.files_processed == 2
    assert stats_excl.files_excluded == 1
    assert "Nauru" not in set(gdf_excl["country"])


def test_merge_training_files_raises_on_unmapped_label(tmp_path: Path):
    bad = gpd.GeoDataFrame(
        {"Species": ["Totally Unknown Plant"], "geometry": [Point(178.0, -17.5)]},
        crs="EPSG:4326",
    )
    bad.to_file(tmp_path / "bad.geojson", driver="GeoJSON")

    with pytest.raises(ValueError, match="Unmapped label"):
        merge_training_files(tmp_path, tmp_path / "out.geojson")
