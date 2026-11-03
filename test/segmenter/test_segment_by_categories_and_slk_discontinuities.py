




def test_segment_by_categories_and_slk_discontinuities():
    import pandas as pd
    from pyroads.segmenter import segment_by_categories_and_slk_discontinuities
    
    
    data_to_segment = pd.DataFrame(
        columns=["road_no", "carriageway", "xsp", "slk_from", "slk_to", "true_from", "true_to", "value"],
        data=[
            ["H001", "L", "L1", 0.010, 0.050, 0.010, 0.050, "a"], # SLK discontinuity (gap)
            ["H001", "L", "L1", 0.050, 0.070, 0.050, 0.070, "b"],
            ["H001", "L", "L1", 0.080, 0.100, 0.070, 0.090, "c"],
            ["H001", "L", "L1", 0.100, 0.120, 0.090, 0.110, "d"],

            ["H001", "L", "L2", 0.010, 0.050, 0.010, 0.050, "a"], # TRUE discontinuity (gap, overlaps not permitted for true)
            ["H001", "L", "L2", 0.050, 0.070, 0.050, 0.070, "b"],
            ["H001", "L", "L2", 0.070, 0.080, 0.070, 0.080, "c"],
            ["H001", "L", "L2", 0.080, 0.090, 0.090, 0.110, "d"],
            ["H001", "L", "L2", 0.090, 0.100, 0.110, 0.120, "e"],

            ["H001", "L", "L3", 0.080, 0.100, 0.070, 0.090, "e"], # XSP discontinuity
            ["H001", "L", "L3", 0.100, 0.120, 0.090, 0.110, "f"],

            ["H001", "R", "L3", 0.010, 0.050, 0.010, 0.050, "a"], # SLK discontinuity (overlap)
            ["H001", "R", "L3", 0.050, 0.070, 0.050, 0.070, "b"],
            ["H001", "R", "L3", 0.050, 0.060, 0.070, 0.080, "c"],
            ["H001", "R", "L3", 0.060, 0.070, 0.080, 0.100, "d"],
            ["H001", "R", "L3", 0.070, 0.090, 0.100, 0.110, "e"],
        ]
    )

    actual_result = data_to_segment.copy()
    actual_result["seg.ctg"] = segment_by_categories_and_slk_discontinuities(
        data_to_segment,
        ["road_no", "carriageway", "xsp"],
        measure_slk =("slk_from", "slk_to"),
    )
    
    expected_result = pd.DataFrame(
        columns=["road_no", "carriageway", "xsp", "slk_from", "slk_to", "true_from", "true_to", "value" , "seg.ctg"],
        data=[
            ["H001", "L", "L1", 0.010, 0.050, 0.010, 0.050, "a", 0], # SLK discontinuity (gap)
            ["H001", "L", "L1", 0.050, 0.070, 0.050, 0.070, "b", 0],
            ["H001", "L", "L1", 0.080, 0.100, 0.070, 0.090, "c", 1],
            ["H001", "L", "L1", 0.100, 0.120, 0.090, 0.110, "d", 1],

            ["H001", "L", "L2", 0.010, 0.050, 0.010, 0.050, "a", 2], # TRUE discontinuity (gap, overlaps not permitted for true)
            ["H001", "L", "L2", 0.050, 0.070, 0.050, 0.070, "b", 2],
            ["H001", "L", "L2", 0.070, 0.080, 0.070, 0.080, "c", 2],
            ["H001", "L", "L2", 0.080, 0.090, 0.090, 0.110, "d", 2],
            ["H001", "L", "L2", 0.090, 0.100, 0.110, 0.120, "e", 2],

            ["H001", "L", "L3", 0.080, 0.100, 0.070, 0.090, "e", 3], # XSP discontinuity
            ["H001", "L", "L3", 0.100, 0.120, 0.090, 0.110, "f", 3],

            ["H001", "R", "L3", 0.010, 0.050, 0.010, 0.050, "a", 4], # SLK discontinuity (overlap)
            ["H001", "R", "L3", 0.050, 0.070, 0.050, 0.070, "b", 4],
            ["H001", "R", "L3", 0.050, 0.060, 0.070, 0.080, "c", 5],
            ["H001", "R", "L3", 0.060, 0.070, 0.080, 0.100, "d", 5],
            ["H001", "R", "L3", 0.070, 0.090, 0.100, 0.110, "e", 5],
        ]
    )

    assert actual_result.compare(expected_result).empty

def test_segment_order_matches_pandas_sort_with_many_high_cardinality_categories():
    import numpy as np
    import pandas as pd
    from pyroads.segmenter import segment_by_categories_and_slk_discontinuities

    rng = np.random.default_rng(0)
    rows = 200_000
    # The product of the category cardinalities overflows int64, which
    # exercises the re-ranking of the combined key.
    data = pd.DataFrame({name: rng.integers(0, 60_000, rows) for name in ("a", "b", "c", "d")})
    data["d"] = data["d"].astype(str)
    data.loc[::97, "b"] = None
    data["slk_from"] = rng.integers(0, 50, rows) * 0.1
    data["slk_to"] = data["slk_from"] + 0.1
    result = segment_by_categories_and_slk_discontinuities(data, ["a", "b", "c", "d"], ("slk_from", "slk_to"))
    expected_order = data.sort_values(by=["a", "b", "c", "d", "slk_from"]).index
    assert result.index.equals(expected_order)
