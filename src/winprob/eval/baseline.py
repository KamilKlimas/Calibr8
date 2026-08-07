def fit_baseline(df):
    adv = df["players_alive_att"] - df["players_alive_def"]  # -5 - 5
    table = df.groupby(adv)["attackers_won"].mean()
    fallback = df["attackers_won"].mean()

    return table, fallback


def predict_baseline(df, table, fallback):
    adv = df["players_alive_att"] - df["players_alive_def"]

    probs = adv.map(table)
    probs = probs.fillna(fallback)

    return probs
