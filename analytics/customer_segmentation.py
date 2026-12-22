
import pandas as pd


def calculate_rfm(df):
    required_columns = [
        "Customer_ID",
        "Order_ID",
        "Order_Date",
        "Sales"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.copy()

    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"], errors="coerce"
    )

    df["Sales"] = pd.to_numeric(
        df["Sales"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "Customer_ID",
            "Order_ID",
            "Order_Date",
            "Sales"
        ]
    )

    if df.empty:
        raise ValueError("No valid sales records found.")

    analysis_date = (
        df["Order_Date"].max()
        + pd.Timedelta(days=1)
    )

    rfm = df.groupby("Customer_ID").agg(
        Recency=(
            "Order_Date",
            lambda x: (analysis_date - x.max()).days
        ),
        Frequency=("Order_ID", "nunique"),
        Monetary=("Sales", "sum")
    ).reset_index()

    return rfm


def classify_customers(rfm):
    """
    Assign RFM scores and customer segments.
    """

    rfm = rfm.copy()

    if rfm.empty:
        raise ValueError("No customer data available.")

    if len(rfm) == 1:
        rfm["R_Score"] = 3
        rfm["F_Score"] = 3
        rfm["M_Score"] = 3

    else:
        # Recency: lower days means a better score
        rfm["R_Score"] = (
            6 - (
                rfm["Recency"].rank(
                    method="average",
                    pct=True
                ) * 5
            ).apply(lambda x: int(__import__("math").ceil(x)))
        ).clip(1, 5)

        # Frequency: higher is better
        rfm["F_Score"] = (
            rfm["Frequency"].rank(
                method="average",
                pct=True
            ) * 5
        ).apply(lambda x: max(1, min(5, int(__import__("math").ceil(x)))))

        # Monetary: higher is better
        rfm["M_Score"] = (
            rfm["Monetary"].rank(
                method="average",
                pct=True
            ) * 5
        ).apply(lambda x: max(1, min(5, int(__import__("math").ceil(x)))))

    def assign_segment(row):

        r = row["R_Score"]
        f = row["F_Score"]
        m = row["M_Score"]

        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"

        elif r >= 3 and f >= 4:
            return "Loyal Customers"

        elif r >= 4 and f <= 2:
            return "New Customers"

        elif r <= 2 and f >= 3:
            return "At-Risk Customers"

        elif r <= 2 and f <= 2:
            return "Lost Customers"

        else:
            return "Loyal Customers"

    rfm["Segment"] = rfm.apply(
        assign_segment,
        axis=1
    )
    return rfm
