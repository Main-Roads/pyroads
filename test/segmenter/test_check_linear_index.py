

import pytest


def test_check_linear_index():
    import pandas as pd
    import numpy as np
    from pyroads.segmenter._util.check_segmentation import check_linear_index

    # passing test
    df = pd.DataFrame(
        columns=["slk_from", "slk_to"],
        data=[
            [0,1],
            [1,2],
        ],
    )
    check_linear_index(df)


    with pytest.raises(ValueError, match="exactly two"):
        df = pd.DataFrame(
            columns=["slk_from", "slk_to","slk"],
            data=[
                [0,1,0],
                [1,2,0],
            ],
        )
        check_linear_index(df)
    
    with pytest.raises(TypeError, match="not a numeric"):
        df = pd.DataFrame(
            columns=["slk_from", "slk_to"],
            data=[
                ["0",1.0],
                ["1",2.0],
            ],
        )
        check_linear_index(df)

    with pytest.raises(TypeError, match="not a numeric"):
        df = pd.DataFrame(
            columns=["slk_from", "slk_to"],
            data=[
                [0,"1.0"],
                [1,2.0],
            ],
        )
        check_linear_index(df)
    
    with pytest.raises(ValueError, match="NaN"):
        df = pd.DataFrame(
            columns=["slk_from", "slk_to"],
            data=[
                [0,1],
                [1,np.nan],
            ],
        )
        check_linear_index(df)

    with pytest.raises(ValueError, match="first column is greater"):
        df = pd.DataFrame(
            columns=["slk_from", "slk_to"],
            data=[
                [0,1],
                [3,1],
            ],
        )
        check_linear_index(df)

    with pytest.raises(ValueError, match="zero length"):
        df = pd.DataFrame(
            columns=["slk_from", "slk_to"],
            data=[
                [0,1],
                [3,3],
            ],
        )
        check_linear_index(df)

def test_check_linear_index_is_ordered_and_disjoint():
    import pandas as pd
    from pyroads.segmenter._util.check_segmentation import check_linear_index, check_linear_index_is_ordered_and_disjoint
    
    # passing test
    df = pd.DataFrame(
        columns=["group_categories","slk_from", "slk_to"],
        data=[
            ["a",1,2],
            ["a",2,3],
            ["b",5,6],
            ["b",6,7],
        ],
    )
    # confirm passes regular test
    check_linear_index(df[["slk_from", "slk_to"]])
    # confirm fails disjoint test
    check_linear_index_is_ordered_and_disjoint(df, measure=("slk_from", "slk_to"),categories=["group_categories"])



    with pytest.raises(ValueError, match="monotonic increasing"):
        df = pd.DataFrame(
            columns=["group_categories","slk_from", "slk_to"],
            data=[
                ["a",1,2],
                ["a",0,3],
                ["b",5,6],
                ["b",6,7],
            ],
        )
        # confirm passes regular test
        check_linear_index(df[["slk_from", "slk_to"]])
        # confirm fails disjoint test
        check_linear_index_is_ordered_and_disjoint(df, measure=("slk_from", "slk_to"),categories=["group_categories"])
    
    
    with pytest.raises(ValueError, match="monotonic increasing"):
        df = pd.DataFrame(
            columns=["group_categories","slk_from", "slk_to"],
            data=[
                ["a",1,2],
                ["a",2,3],
                ["b",5,7],
                ["b",6,6.5],
            ],
        )
        # confirm passes regular test
        check_linear_index(df[["slk_from", "slk_to"]])
        # confirm fails disjoint test
        check_linear_index_is_ordered_and_disjoint(df, measure=("slk_from", "slk_to"),categories=["group_categories"])
    
    with pytest.raises(ValueError, match="not disjoint"):
        df = pd.DataFrame(
            columns=["group_categories","slk_from", "slk_to"],
            data=[
                ["a",1,3],
                ["a",3,5],
                ["b",5,7],
                ["b",6,8],
            ],
        )
        # confirm passes regular test
        check_linear_index(df[["slk_from", "slk_to"]])
        # confirm fails disjoint test
        check_linear_index_is_ordered_and_disjoint(df, measure=("slk_from", "slk_to"),categories=["group_categories"])

def test_check_linear_index_is_ordered_and_disjoint_checks_adjacent_rows():
    import pandas as pd
    import pytest
    from pyroads.segmenter._util.check_segmentation import check_linear_index_is_ordered_and_disjoint

    # The third row overlaps the second; earlier versions only compared
    # every row against the first row of the group.
    df = pd.DataFrame({"road": ["H001"] * 3, "slk_from": [0, 10, 15], "slk_to": [10, 20, 30]})
    with pytest.raises(ValueError, match=r"not disjoint intervals for the group \['road'\]:H001"):
        check_linear_index_is_ordered_and_disjoint(df, measure=("slk_from", "slk_to"), categories=["road"])


def test_check_linear_index_is_ordered_and_disjoint_reports_first_failing_group():
    import pandas as pd
    import pytest
    from pyroads.segmenter._util.check_segmentation import check_linear_index_is_ordered_and_disjoint

    df = pd.DataFrame({
        "road": ["H002", "H001", "H002", "H001", None, None],
        "cwy": ["L", "L", "L", "L", "L", "L"],
        "slk_from": [5, 0, 1, 2, 9, 0],
        "slk_to": [6, 2, 2, 4, 10, 1],
    })
    with pytest.raises(ValueError, match=r"slk_from is not monotonic increasing for the group \['road', 'cwy'\]:\('H002', 'L'\)"):
        check_linear_index_is_ordered_and_disjoint(df, measure=("slk_from", "slk_to"), categories=["road", "cwy"])
    # Rows with missing keys are not checked.
    valid = df[df["road"] != "H002"]
    check_linear_index_is_ordered_and_disjoint(valid, measure=("slk_from", "slk_to"), categories=["road", "cwy"])
