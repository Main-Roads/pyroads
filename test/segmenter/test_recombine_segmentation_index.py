import pandas as pd


def test_recombine_segmentation_index():
    from pyroads.segmenter._util.split_rows_by_category_to_max_measure_length import _recombine_segmentation_index


    original_data = pd.DataFrame(
        columns = ["from","to","value"],
        data=[
            [ 0,15,"a"],
            [15,24,"b"],
            [24,30,"c"],
            [35,50,"d"],
        ]
    )

    segmentation = pd.DataFrame(
        columns = [
            "from",
            "to",
            "segment_index",
            "index_from",
            "index_to"
        ],
        data = [
            [ 0,10,1,0,1],
            [10,15,1,0,1],
            [15,20,1,1,2],
            [20,30,1,1,2],
            [35,45,2,3,4],
        ]
    )

    result = segmentation.copy()
    result["recombination_index"] = _recombine_segmentation_index(
        segmentation   = segmentation,
        original_data  = original_data,
        measure        = ("from", "to"),
        grouping_id    = "segment_index",
        grouping_range = ("index_from", "index_to")
    )

    expected_result = pd.DataFrame(
        columns = [
            "from",
            "to",
            "segment_index",
            "index_from",
            "index_to",
            "recombination_index"
        ],
        data = [
            [ 0, 10, 1, 0, 1, 0],
            [10, 15, 1, 0, 1, 0],
            [15, 20, 1, 1, 2, 1],
            [20, 30, 1, 1, 2, 1],
            [35, 45, 2, 3, 4, 3],
        ]
    )

    pd.testing.assert_frame_equal(
        result,
        expected_result,
        check_like=False # ignore column and row order
    )



def test_recombine_segmentation_index_leaves_unmatched_rows_empty():
    import numpy as np
    from pyroads.segmenter._util.split_rows_by_category_to_max_measure_length import _recombine_segmentation_index

    original_data = pd.DataFrame({"from": [0, 15, 35], "to": [15, 30, 50]}, index=["a", "b", "c"])
    segmentation = pd.DataFrame({
        "from": [0, 35, 50],
        "to": [15, 50, 50],
        "segment_index": [1, 2, 2],
        "index_from": [0, 2, 2],
        "index_to": [1, 2, 2],
    })
    result = _recombine_segmentation_index(
        segmentation=segmentation,
        original_data=original_data,
        measure=("from", "to"),
        grouping_id="segment_index",
        grouping_range=("index_from", "index_to"),
    )
    # The zero-length row overlaps nothing; it used to get the label of the
    # row before its group ("b").
    assert result.tolist()[:2] == ["a", "c"]
    assert result.isna().tolist() == [False, False, True]
    assert np.all(result.index == segmentation.index)


def test_longest_overlap_positions_grouped_matches_a_plain_scan():
    import numpy as np
    from pyroads.segmenter._util import _kernels

    rng = np.random.default_rng(0)
    source_from = np.sort(rng.uniform(0, 100, 300))
    source_to = source_from + rng.uniform(0.01, 1, 300)
    output_from = np.sort(rng.uniform(0, 100, 500))
    output_to = output_from + rng.uniform(0, 1, 500)
    arguments = (
        output_from, output_to, np.array([0, 200, 200, 500]),
        source_from, source_to, np.array([0, 50, 100]), np.array([150, 50, 300]),
    )
    expected = np.full(len(output_from), -1, dtype=np.int64)
    offsets, starts, ends = arguments[2], arguments[5], arguments[6]
    for group in range(len(starts)):
        for output in range(offsets[group], offsets[group + 1]):
            best = 0.0
            for source in range(starts[group], ends[group]):
                overlap = min(output_to[output], source_to[source]) - max(output_from[output], source_from[source])
                if overlap > best:
                    best, expected[output] = overlap, source
    np.testing.assert_array_equal(_kernels.longest_overlap_positions_grouped(*arguments), expected)
