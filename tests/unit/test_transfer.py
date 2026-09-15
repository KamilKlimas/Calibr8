import pandas as pd

from winprob.seq.transfer import evaluation_scopes


def test_scopes_split_rows_around_the_full_5v5():
    df = pd.DataFrame(
        {"players_alive_att": [5, 5, 4], "players_alive_def": [5, 4, 5]},
        index=[10, 11, 12],
    )
    scopes = evaluation_scopes(df)
    assert list(scopes) == ["full", "5v5", "without_5v5"]
    assert scopes["full"].tolist() == [True, True, True]
    assert scopes["5v5"].tolist() == [True, False, False]
    assert scopes["without_5v5"].tolist() == [False, True, True]
    assert all(mask.index.equals(df.index) for mask in scopes.values())
