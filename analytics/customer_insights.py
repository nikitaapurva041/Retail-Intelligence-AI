
import pandas as pd


SEGMENT_ACTIONS = {
    "Champions": {
        "recommendation": "Offer VIP rewards, early access and referral benefits.",
        "priority": "Medium",
        "reason": "This customer is recent, frequent and high-value."
    },
    "Loyal Customers": {
        "recommendation": "Offer loyalty points, bundles and personalized upselling.",
        "priority": "Medium",
        "reason": "This customer has demonstrated repeat purchasing."
    },
    "New Customers": {
        "recommendation": "Send a welcome offer and encourage a second purchase.",
        "priority": "High",
        "reason": "This customer is recent but has limited purchase history."
    },
    "At-Risk Customers": {
        "recommendation": "Send a personalized re-engagement offer.",
        "priority": "High",
        "reason": "This customer has purchased before but has not returned recently."
    },
    "Lost Customers": {
        "recommendation": "Try a win-back campaign with a targeted incentive.",
        "priority": "Medium",
        "reason": "This customer has low recency and purchase frequency."
    }
}


SEGMENT_ORDER = [
    "Champions",
    "Loyal Customers",
    "New Customers",
    "At-Risk Customers",
    "Lost Customers"
]


def build_segment_insights(rfm):
    """
    Create segment-level business insights.
    """

    required = [
        "Customer_ID",
        "Segment",
        "Recency",
        "Frequency",
        "Monetary"
    ]

    missing = [
        col for col in required if col not in rfm.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in RFM data: {missing}"
        )

    if rfm.empty:
        raise ValueError("No customer records available.")

    summary = (
        rfm.groupby("Segment")
        .agg(
            Customers=("Customer_ID", "nunique"),
            Revenue=("Monetary", "sum"),
            Average_Recency=("Recency", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Average_Spending=("Monetary", "mean")
        )
        .reindex(SEGMENT_ORDER, fill_value=0)
        .reset_index()
    )

    total_revenue = rfm["Monetary"].sum()

    if total_revenue != 0:
        summary["Revenue_Share_Percent"] = (
            summary["Revenue"] / total_revenue * 100
        )
    else:
        summary["Revenue_Share_Percent"] = 0.0

    summary["Business_Recommendation"] = (
        summary["Segment"]
        .map({
            name: details["recommendation"]
            for name, details in SEGMENT_ACTIONS.items()
        })
    )

    return summary


def build_customer_recommendations(rfm):
    """
    Generate a business action for each customer.
    """

    if rfm.empty:
        raise ValueError("No customer records available.")

    required = [
        "Customer_ID",
        "Segment",
        "Recency",
        "Frequency",
        "Monetary"
    ]

    missing = [
        col for col in required if col not in rfm.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in RFM data: {missing}"
        )

    recommendations = rfm[
        [
            "Customer_ID",
            "Segment",
            "Recency",
            "Frequency",
            "Monetary"
        ]
    ].copy()

    recommendations["Insight"] = (
        recommendations["Segment"]
        .map({
            name: details["reason"]
            for name, details in SEGMENT_ACTIONS.items()
        })
    )

    recommendations["Recommended_Action"] = (
        recommendations["Segment"]
        .map({
            name: details["recommendation"]
            for name, details in SEGMENT_ACTIONS.items()
        })
    )

    recommendations["Priority"] = (
        recommendations["Segment"]
        .map({
            name: details["priority"]
            for name, details in SEGMENT_ACTIONS.items()
        })
    )

    return recommendations


def generate_business_insights(rfm, summary):
    """
    Generate concise business-level observations.
    """

    if rfm.empty:
        return ["No customer data is available for analysis."]

    insights = []

    largest_segment = summary.loc[
        summary["Customers"].idxmax()
    ]

    insights.append(
        f"{largest_segment['Segment']} is the largest customer "
        f"segment, with {int(largest_segment['Customers'])} customers."
    )

    revenue_segment = summary.loc[
        summary["Revenue"].idxmax()
    ]

    insights.append(
        f"{revenue_segment['Segment']} contributes the highest "
        f"revenue: {revenue_segment['Revenue']:,.2f}."
    )

    risk_customers = rfm[
        rfm["Segment"].isin(
            ["At-Risk Customers", "Lost Customers"]
        )
    ]

    risk_count = risk_customers["Customer_ID"].nunique()

    risk_percentage = (
        risk_count / rfm["Customer_ID"].nunique() * 100
    )

    insights.append(
        f"{risk_count} customers ({risk_percentage:.1f}%) "
        "are classified as At-Risk or Lost. "
        "Consider running a customer re-engagement campaign."
    )

    insights.append(
        "Use segment-specific offers instead of sending the "
        "same promotion to every customer."
    )

    return insights
