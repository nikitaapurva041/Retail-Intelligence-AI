

import streamlit as st
import pandas as pd
import plotly.express as px

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Retail Intelligence AI",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Retail Intelligence AI")
st.write("Your AI-powered retail business analysis dashboard")

# --------------------------------
# 2. UPLOAD SALES DATA
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload Retail Sales CSV or Excel",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    # --------------------------------
    # 3. DATA CLEANING
    # --------------------------------

    required_columns = [
        "Order_ID", "Order_Date", "Customer_ID",
        "Product_ID", "Product", "Category",
        "Quantity", "Sales", "Profit", "City"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing columns: {missing_columns}")
        st.stop()

    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"], errors="coerce"
    )

    for col in ["Quantity", "Sales", "Profit"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["Order_ID", "Product", "Quantity", "Sales", "Profit"]
    )

    if df.empty:
        st.warning("No valid sales records found.")
        st.stop()

    # --------------------------------
    # 4. BUSINESS KPI
    # --------------------------------

    total_revenue = df["Sales"].sum()
    total_profit = df["Profit"].sum()
    total_orders = df["Order_ID"].nunique()
    total_customers = df["Customer_ID"].nunique()
    total_units = df["Quantity"].sum()

    st.subheader("📊 Business Performance")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Revenue", f"₹{total_revenue:,.0f}")
    c2.metric("Profit", f"₹{total_profit:,.0f}")
    c3.metric("Orders", f"{total_orders:,}")
    c4.metric("Customers", f"{total_customers:,}")
    c5.metric("Units Sold", f"{total_units:,.0f}")

    st.divider()

    # --------------------------------
    # 5. BEST-SELLING PRODUCTS
    # --------------------------------

    st.subheader("🏆 Best-Selling Products")

    product_sales = (
        df.groupby("Product", as_index=False)
        .agg(
            Revenue=("Sales", "sum"),
            Units_Sold=("Quantity", "sum"),
            Profit=("Profit", "sum")
        )
        .sort_values("Revenue", ascending=False)
    )

    st.dataframe(product_sales, use_container_width=True)

    fig1 = px.bar(
        product_sales,
        x="Product",
        y="Revenue",
        title="Revenue by Product",
        text_auto=".2s"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # --------------------------------
    # 6. CATEGORY PROFIT
    # --------------------------------

    st.subheader("💰 Most Profitable Categories")

    category_profit = (
        df.groupby("Category", as_index=False)
        .agg(
            Revenue=("Sales", "sum"),
            Profit=("Profit", "sum")
        )
        .sort_values("Profit", ascending=False)
    )

    st.dataframe(category_profit, use_container_width=True)

    fig2 = px.bar(
        category_profit,
        x="Category",
        y="Profit",
        title="Profit by Category",
        color="Category"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # --------------------------------
    # 7. FREQUENT CUSTOMERS
    # --------------------------------

    st.subheader("👥 Frequent Customers")

    customer_analysis = (
        df.groupby("Customer_ID", as_index=False)
        .agg(
            Total_Orders=("Order_ID", "nunique"),
            Total_Spending=("Sales", "sum"),
            Total_Units=("Quantity", "sum")
        )
        .sort_values("Total_Orders", ascending=False)
    )

    st.dataframe(customer_analysis, use_container_width=True)

    fig3 = px.bar(
        customer_analysis,
        x="Customer_ID",
        y="Total_Orders",
        title="Orders by Customer"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # --------------------------------
    # 8. SLOW-MOVING PRODUCTS
    # --------------------------------

    st.subheader("🐢 Slow-Moving Products")

    slow_products = (
        product_sales.sort_values(
            "Units_Sold", ascending=True
        )
    )

    st.dataframe(
        slow_products[["Product", "Units_Sold", "Revenue"]],
        use_container_width=True
    )

    # --------------------------------
    # 9. CITY-WISE SALES
    # --------------------------------

    st.subheader("🏙️ City-Wise Sales Performance")

    city_sales = (
        df.groupby("City", as_index=False)
        .agg(
            Revenue=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Orders=("Order_ID", "nunique")
        )
        .sort_values("Revenue", ascending=False)
    )

    st.dataframe(city_sales, use_container_width=True)

    fig4 = px.bar(
        city_sales,
        x="City",
        y="Revenue",
        title="Revenue by City",
        color="City"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # --------------------------------
    # 10. BUSINESS INSIGHTS
    # --------------------------------

    st.subheader("💡 Business Insights")

    top_product = product_sales.iloc[0]
    top_category = category_profit.iloc[0]
    top_city = city_sales.iloc[0]

    st.success(
        f"Your highest revenue product is "
        f"{top_product['Product']} "
        f"with revenue of ₹{top_product['Revenue']:,.0f}."
    )

    st.info(
        f"Your most profitable category is "
        f"{top_category['Category']} "
        f"with profit of ₹{top_category['Profit']:,.0f}."
    )

    st.info(
        f"Your highest revenue city is "
        f"{top_city['City']} "
        f"with revenue of ₹{top_city['Revenue']:,.0f}."
    )

else:
    st.info("Upload your retail_sales.csv file to start analysis.")
# --------------------------------
# 11. SMART INVENTORY ANALYSIS
# --------------------------------

st.divider()
st.header("📦 Smart Inventory Management")

inventory_file = st.file_uploader(
    "Upload Inventory CSV",
    type=["csv"],
    key="inventory_upload"
)

if inventory_file is not None:

    inventory = pd.read_csv(inventory_file)

    required_inventory_columns = [
        "Product_ID",
        "Product",
        "Available_Stock",
        "Reorder_Level",
        "Supplier_Lead_Days"
    ]

    missing_inventory = [
        col for col in required_inventory_columns
        if col not in inventory.columns
    ]

    if missing_inventory:
        st.error(f"Missing inventory columns: {missing_inventory}")

    else:

        inventory["Available_Stock"] = pd.to_numeric(
            inventory["Available_Stock"], errors="coerce"
        )

        inventory["Reorder_Level"] = pd.to_numeric(
            inventory["Reorder_Level"], errors="coerce"
        )

        inventory["Supplier_Lead_Days"] = pd.to_numeric(
            inventory["Supplier_Lead_Days"], errors="coerce"
        )

        inventory = inventory.dropna(
            subset=[
                "Available_Stock",
                "Reorder_Level",
                "Supplier_Lead_Days"
            ]
        )

        inventory["Target_Stock"] = (
            inventory["Reorder_Level"] * 2
        )

        inventory["Reorder_Quantity"] = (
            inventory["Target_Stock"]
            - inventory["Available_Stock"]
        ).clip(lower=0)

        inventory["Stock_Status"] = "Healthy"

        inventory.loc[
            inventory["Available_Stock"]
            <= inventory["Reorder_Level"],
            "Stock_Status"
        ] = "Low Stock"

        inventory.loc[
            inventory["Available_Stock"]
            < inventory["Reorder_Level"] * 0.5,
            "Stock_Status"
        ] = "Critical"

        st.subheader("Inventory Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Products",
            len(inventory)
        )

        col2.metric(
            "Products Requiring Reorder",
            int((inventory["Reorder_Quantity"] > 0).sum())
        )

        col3.metric(
            "Critical Products",
            int((inventory["Stock_Status"] == "Critical").sum())
        )

        st.subheader("Inventory Status")

        st.dataframe(
            inventory,
            use_container_width=True
        )

        st.subheader("Reorder Recommendations")

        reorder_plan = inventory[
            inventory["Reorder_Quantity"] > 0
        ].copy()

        if not reorder_plan.empty:

            st.warning(
                "The following products need replenishment."
            )

            st.dataframe(
                reorder_plan[
                    [
                        "Product",
                        "Available_Stock",
                        "Reorder_Level",
                        "Supplier_Lead_Days",
                        "Reorder_Quantity",
                        "Stock_Status"
                    ]
                ],
                use_container_width=True
            )

        else:

            st.success("All products have sufficient stock.")

        fig_inventory = px.bar(
            inventory,
            x="Product",
            y="Available_Stock",
            color="Stock_Status",
            title="Current Inventory by Product"
        )

        st.plotly_chart(
            fig_inventory,
            use_container_width=True
        )

        csv_output = reorder_plan.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Reorder Recommendations",
            data=csv_output,
            file_name="reorder_recommendations.csv",
            mime="text/csv"
        )

