import io

import numpy as np
import pandas as pd
import pytest

import analytics as an
from loader import read_csv
from mapping import standardize, to_number


# ------------------------------------------------------------- loading and amounts

def test_to_number_handles_currency_text_and_brackets():
    s = pd.Series(["$1,200.50", "(150.00)", "2,310.75", "R$ 980.00"])
    assert to_number(s).tolist() == pytest.approx([1200.50, -150.00, 2310.75, 980.00])

def test_to_number_european_style():
    s = pd.Series(["1.234,50", "980,00", "15,5"])
    assert to_number(s).tolist() == pytest.approx([1234.50, 980.00, 15.5])

def test_messy_csv_total():
    raw = ('Order Date;Region;Revenue\n'
           '05/01/2026;North;"$1,200.50"\n'
           '12/01/2026;South;"$980.00"\n'
           '19/01/2026;North;"(150.00)"\n'
           '02/02/2026;East;"$2,310.75"\n').encode()
    df = read_csv(io.BytesIO(raw))
    assert list(df.columns) == ["Order Date", "Region", "Revenue"]
    mapping = {"date": "Order Date", "amount": "Revenue", "category": None,
               "group": "Region", "id": None, "status": None, "dayfirst": True,
               "exclude": [], "currency": "$"}
    std, unreadable, excluded = standardize(df, mapping)
    assert unreadable == 0 and excluded == 0
    assert std["price"].sum() == pytest.approx(4341.25)


# ------------------------------------------------------------------- prepare()

CORE = {"date": "d", "amount": "amt", "id": None, "status": "status",
        "exclude": ["canceled"], "dayfirst": True, "category": None,
        "group": None, "currency": "$"}

def test_prepare_cleans_amounts_and_excludes_status():
    df = pd.DataFrame({
        "d": ["05/01/2026", "12/01/2026", "19/01/2026", "02/02/2026", "not a date"],
        "amt": ["$1,200.50", "$980.00", "(150.00)", "2,310.75", "10"],
        "status": ["ok", "ok", "canceled", "ok", "ok"]})
    work, info = an.prepare(df, CORE, {})
    assert info["excluded_status"] == 1
    assert info["unreadable"] == 1
    assert work["amount"].sum() == pytest.approx(1200.50 + 980.00 + 2310.75)


# ------------------------------------------------------------------------- RFM

def _rfm_work():
    rows = [
        ("A", "o1", "2026-01-01", 100.0),
        ("A", "o1", "2026-01-01", 20.0),    # second item of the same order
        ("A", "o2", "2026-01-10", 50.0),
        ("B", "o3", "2026-01-05", 200.0),
        ("C", "o4", "2025-12-01", 30.0),
    ]
    return pd.DataFrame(rows, columns=["customer", "order_id", "date", "amount"]
                        ).assign(date=lambda d: pd.to_datetime(d["date"]))

def test_rfm_counts_orders_not_rows():
    cust, _ = an.rfm_table(_rfm_work())
    a = cust.loc["A"]
    assert a["frequency"] == 2            # 3 rows but 2 orders
    assert a["monetary"] == pytest.approx(170.0)
    assert a["recency"] == 1              # snapshot is the day after 2026-01-10
    assert cust.loc["B", "recency"] == 6
    assert cust.loc["C", "recency"] == 41

def test_rfm_scores_and_segments():
    cust, method = an.rfm_table(_rfm_work())
    assert "fixed bins" in method          # most customers bought only once
    assert cust.loc["A", "R"] == 5 and cust.loc["B", "R"] == 4 and cust.loc["C", "R"] == 2
    assert cust.loc["A", "F"] == 2 and cust.loc["B", "F"] == 1
    assert cust.loc["A", "segment"] == "Potential loyalists"
    assert cust.loc["B", "segment"] == "New customers"
    assert cust.loc["C", "segment"] == "Hibernating"

@pytest.mark.parametrize("r,f,expected", [
    (5, 5, "Champions"), (4, 4, "Champions"), (3, 3, "Loyal customers"),
    (5, 3, "Loyal customers"), (4, 1, "New customers"), (4, 2, "Potential loyalists"),
    (3, 1, "Need attention"), (3, 2, "Need attention"), (2, 3, "At risk"),
    (1, 5, "At risk"), (2, 1, "Hibernating"), (1, 1, "Lost"), (1, 2, "Lost")])
def test_assign_segment(r, f, expected):
    assert an.assign_segment([r], [f])[0] == expected

def test_every_score_pair_gets_a_segment():
    for r in range(1, 6):
        for f in range(1, 6):
            assert an.assign_segment([r], [f])[0] in an.SEGMENT_ORDER

def test_pct_score_ranks_and_ties():
    assert an._pct_score(pd.Series([10, 20, 30, 40, 50])).tolist() == [1, 2, 3, 4, 5]
    same = an._pct_score(pd.Series([7, 7, 7, 7]))
    assert same.nunique() == 1 and same.between(1, 5).all()
    assert an._pct_score(pd.Series([1, 6, 41]), higher_is_better=False).tolist() == [5, 4, 2]

def test_rfm_without_customer_column_raises():
    with pytest.raises(ValueError):
        an.rfm_table(_rfm_work().drop(columns="customer"))

def test_top_share_and_summary():
    assert an.top_share(pd.Series([100, 0, 0, 0, 0]), 0.2) == pytest.approx(1.0)
    assert an.top_share(pd.Series([50, 50, 50, 50]), 0.5) == pytest.approx(0.5)
    assert np.isnan(an.top_share(pd.Series([0, 0]), 0.2))
    cust, _ = an.rfm_table(_rfm_work())
    summary = an.segment_summary(cust)
    assert summary["customers"].sum() == 3
    assert summary["customer_share"].sum() == pytest.approx(1.0)
    assert summary["revenue_share"].sum() == pytest.approx(1.0)

def test_kmeans_profiles_is_reproducible_and_sensible():
    rng = np.random.default_rng(0)
    n = 300
    cust = pd.DataFrame({
        "recency": np.r_[rng.integers(1, 30, n), rng.integers(300, 400, n)],
        "frequency": np.r_[rng.integers(3, 8, n), np.ones(n, dtype=int)],
        "monetary": np.r_[rng.uniform(500, 900, n), rng.uniform(10, 60, n)]})
    first = an.kmeans_profiles(cust)
    second = an.kmeans_profiles(cust)
    assert first["k"] == second["k"] == 2          # two obvious groups
    assert first["profile"]["customers"].sum() == 2 * n
    assert first["profile"]["avg_revenue"].iloc[0] > first["profile"]["avg_revenue"].iloc[1]

def test_kmeans_needs_enough_customers():
    tiny = pd.DataFrame({"recency": [1, 2], "frequency": [1, 1], "monetary": [5, 6]})
    with pytest.raises(ValueError):
        an.kmeans_profiles(tiny)


# --------------------------------------------------------------------- finance

def _finance_work():
    rows = [("2026-01-01", 100.0, "o1"), ("2026-01-30", 100.0, "o2"),
            ("2026-02-01", 150.0, "o3"), ("2026-02-28", 150.0, "o4"),
            ("2026-03-02", 10.0, "o5")]
    return pd.DataFrame(rows, columns=["date", "amount", "order_id"]
                        ).assign(date=lambda d: pd.to_datetime(d["date"]))

def test_month_table_flags_partial_months_and_growth():
    months = an.month_table(_finance_work())
    assert months["revenue"].tolist() == [200.0, 300.0, 10.0]
    assert months["partial"].tolist() == [False, False, True]
    growth = an.growth_summary(months)
    assert growth["complete_months"] == 2
    assert growth["first_month"] == "2026-01" and growth["last_month"] == "2026-02"
    assert growth["ratio"] == pytest.approx(1.5)

def test_category_table_net_of_cost():
    work = pd.DataFrame({"category": ["X", "X", "Y"], "amount": [100.0, 50.0, 80.0],
                         "cost": [10.0, 5.0, 40.0], "order_id": ["a", "b", "c"]})
    table = an.category_table(work).set_index("category")
    assert table.loc["X", "gross"] == 150.0
    assert table.loc["X", "net"] == pytest.approx(135.0)
    assert table.loc["X", "cost_ratio"] == pytest.approx(0.1)
    assert table.loc["Y", "cost_ratio"] == pytest.approx(0.5)

def test_category_table_without_cost_has_no_net():
    work = pd.DataFrame({"category": ["X", "Y"], "amount": [1.0, 2.0],
                         "order_id": ["a", "b"]})
    assert "net" not in an.category_table(work).columns

def test_payment_table_counts_each_order_once():
    work = pd.DataFrame({
        "order_id": ["o1", "o1", "o2"], "amount": [10.0, 20.0, 30.0],
        "pay_type": ["credit_card", "credit_card", "boleto"],
        "installments": [4.0, 4.0, 1.0]})
    table = an.payment_table(work).set_index("pay_type")
    assert table.loc["credit_card", "orders"] == 1          # two item rows, one order
    assert table.loc["credit_card", "revenue"] == 30.0      # revenue still sums items
    assert table.loc["credit_card", "avg_installments"] == 4.0
    assert table["order_share"].sum() == pytest.approx(1.0)
    assert table["revenue_share"].sum() == pytest.approx(1.0)


# --------------------------------------------------------------------- sellers

def _seller_work(with_reviews=True):
    rows = []
    for i in range(12):   # S1: high revenue, 5 stars, always on time
        rows.append(("S1", f"a{i}", 100.0, 5.0, "2026-01-10 15:00:00", "2026-01-10 00:00:00"))
    for i in range(12):   # S2: low revenue, 2 stars, always late
        rows.append(("S2", f"b{i}", 50.0, 2.0, "2026-01-20 00:00:00", "2026-01-10 00:00:00"))
    for i in range(3):    # S3: too few orders to score
        rows.append(("S3", f"c{i}", 500.0, 5.0, "2026-01-05 00:00:00", "2026-01-10 00:00:00"))
    work = pd.DataFrame(rows, columns=["seller", "order_id", "amount", "review",
                                       "delivered", "estimated"])
    work["delivered"] = pd.to_datetime(work["delivered"])
    work["estimated"] = pd.to_datetime(work["estimated"])
    if not with_reviews:
        work = work.drop(columns="review")
    return work

def test_seller_scorecard_metrics_and_tiers():
    card, info = an.seller_scorecard(_seller_work(), min_orders=10)
    card = card.set_index("seller")
    assert card.loc["S1", "on_time_rate"] == 1.0     # delivered later the same day counts as on time
    assert card.loc["S2", "on_time_rate"] == 0.0
    assert card.loc["S1", "avg_review"] == 5.0
    # percentiles among the 2 scored sellers; volume ties at 75
    assert card.loc["S1", "score"] == pytest.approx(0.4 * 100 + 0.3 * 100 + 0.2 * 100 + 0.1 * 75)
    assert card.loc["S2", "score"] == pytest.approx(0.4 * 50 + 0.3 * 50 + 0.2 * 50 + 0.1 * 75)
    assert card.loc["S1", "tier"] == "Top performer"
    assert card.loc["S2", "tier"] == "Good performer"
    assert card.loc["S3", "tier"] == an.NOT_SCORED and np.isnan(card.loc["S3", "score"])
    assert info["sellers_total"] == 3 and info["sellers_scored"] == 2
    assert info["metrics_used"] == ["revenue", "review", "on_time", "volume"]
    assert info["on_time_coverage"] == pytest.approx(1.0)

def test_seller_scorecard_without_reviews_reweights():
    card, info = an.seller_scorecard(_seller_work(with_reviews=False), min_orders=10)
    card = card.set_index("seller")
    assert "review" not in info["metrics_used"]
    assert card.loc["S1", "score"] == pytest.approx((40 * 100 + 20 * 100 + 10 * 75) / 70)
    assert card.loc["S2", "score"] == pytest.approx((40 * 50 + 20 * 50 + 10 * 75) / 70)

def test_seller_review_is_not_double_counted_per_item():
    # two item rows of one order carry the same review; it counts once
    rows = [("S1", "o1", 10.0, 5.0), ("S1", "o1", 10.0, 5.0), ("S1", "o2", 10.0, 1.0)]
    work = pd.DataFrame(rows, columns=["seller", "order_id", "amount", "review"])
    card, _ = an.seller_scorecard(work, min_orders=1)
    assert card.loc[0, "avg_review"] == pytest.approx(3.0)   # (5 + 1) / 2 orders

def test_seller_scorecard_errors_and_tier_summary():
    with pytest.raises(ValueError):
        an.seller_scorecard(_seller_work().drop(columns="seller"))
    with pytest.raises(ValueError):
        an.seller_scorecard(_seller_work(), weights={"revenue": 0, "review": 0,
                                                     "on_time": 0, "volume": 0})
    card, _ = an.seller_scorecard(_seller_work(), min_orders=10)
    tiers = an.tier_summary(card)
    assert set(tiers["tier"]) == {"Top performer", "Good performer"}
    assert tiers["sellers"].sum() == 2
    assert tiers["seller_share"].sum() == pytest.approx(1.0)

def test_seller_scorecard_when_nobody_has_enough_orders():
    card, info = an.seller_scorecard(_seller_work(), min_orders=500)
    assert info["sellers_scored"] == 0 and card["score"].isna().all()
    assert an.tier_summary(card).empty


def test_dates_with_mixed_time_formats_are_not_lost():
    s = pd.Series(["2026-01-10 15:00:00", "2026-01-20", None])
    parsed = an._dates(s, dayfirst=False)
    assert parsed.notna().tolist() == [True, True, False]


# ------------------------------------------------------------- K-means choices

def _two_group_customers(n=300, seed=0):
    rng = np.random.default_rng(seed)
    cust = pd.DataFrame({
        "recency": np.r_[rng.integers(1, 30, n), rng.integers(300, 400, n)],
        "frequency": np.r_[rng.integers(3, 8, n), np.ones(n, dtype=int)],
        "monetary": np.r_[rng.uniform(500, 900, n), rng.uniform(10, 60, n)]})
    cust["segment"] = np.where(cust["frequency"] >= 3, "Champions", "Lost")
    return cust

def test_elbow_k_on_a_clear_elbow():
    ks = [2, 3, 4, 5, 6]
    assert an.elbow_k(ks, [1000, 400, 300, 280, 270]) == 3
    # the smooth Superstore-style curve: 3 and 4 are nearly tied, 4 is marginally ahead
    assert an.elbow_k(ks, [1445, 1078, 876, 765, 672]) == 4

def test_elbow_k_edge_cases():
    assert an.elbow_k([2, 3], [10, 5]) is None
    assert an.elbow_k([2, 3, 4], [5, 5, 5]) is None

def test_kmeans_respects_a_chosen_k():
    cust = _two_group_customers()
    result = an.kmeans_profiles(cust, k=4)
    assert result["k"] == 4 and len(result["profile"]) == 4
    assert result["silhouette_k"] == 2          # automatic choice is reported too
    assert set(result["scores"]["k"]) == set(range(2, 9))
    assert result["elbow_k"] in range(2, 9)
    assert result["assignments"].nunique() == 4

def test_kmeans_accepts_any_reasonable_k_even_beyond_the_automatic_range():
    cust = _two_group_customers()
    result = an.kmeans_profiles(cust, k=12)
    assert result["k"] == 12 and result["custom_k"] is True
    assert len(result["profile"]) == 12
    assert 12 in result["scores"]["k"].tolist()           # the user's k is shown too
    assert result["silhouette_k"] == 2                    # suggestion unaffected
    assert 12 not in range(2, 9) and result["elbow_k"] in range(2, 9)

def test_kmeans_automatic_is_not_flagged_as_custom():
    assert an.kmeans_profiles(_two_group_customers())["custom_k"] is False

@pytest.mark.parametrize("bad_k", [0, 1, 51, 5000])
def test_kmeans_rejects_impossible_k(bad_k):
    with pytest.raises(ValueError):
        an.kmeans_profiles(_two_group_customers(), k=bad_k)

def test_kmeans_k_equal_to_distinct_points_does_not_crash():
    cust = pd.DataFrame({"recency": [1, 5, 40] * 10,
                         "frequency": [1, 2, 6] * 10,
                         "monetary": [10.0, 90.0, 500.0] * 10})
    result = an.kmeans_profiles(cust, k=3)        # exactly as many clusters as profiles
    assert result["k"] == 3 and len(result["profile"]) == 3

def test_kmeans_explains_when_customers_are_all_alike():
    cust = pd.DataFrame({"recency": [1, 5] * 20, "frequency": [1, 2] * 20,
                         "monetary": [10.0, 90.0] * 20})     # only 2 distinct profiles
    with pytest.raises(ValueError, match="too similar"):
        an.kmeans_profiles(cust)

def test_segment_cluster_table_rows_sum_to_100():
    cust = _two_group_customers()
    result = an.kmeans_profiles(cust)
    counts, percent = an.segment_cluster_table(cust, result["assignments"])
    assert counts.to_numpy().sum() == len(cust)
    assert np.allclose(percent.sum(axis=1), 100.0)
    # the two obvious groups land in different clusters
    assert counts.loc["Champions"].idxmax() != counts.loc["Lost"].idxmax()
