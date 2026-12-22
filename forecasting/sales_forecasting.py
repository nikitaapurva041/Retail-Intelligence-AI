
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


def prepare_daily_sales(df):
    """
    Convert transaction-level sales into daily revenue.
    """

    required_columns = ["Order_Date", "Sales"]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = df[["Order_Date", "Sales"]].copy()

    data["Order_Date"] = pd.to_datetime(
        data["Order_Date"], errors="coerce"
    )

    data["Sales"] = pd.to_numeric(
        data["Sales"], errors="coerce"
    )

    data = data.dropna(
        subset=["Order_Date", "Sales"]
    )

    if data.empty:
        raise ValueError("No valid sales dates or values found.")

    daily_sales = (
        data.groupby("Order_Date")["Sales"]
        .sum()
        .sort_index()
    )

    # Include dates with no recorded sales as zero.
    daily_sales = daily_sales.asfreq("D", fill_value=0)

    result = daily_sales.rename("Sales").reset_index()
    result.columns = ["Date", "Sales"]

    return result


def create_features(series):
    """
    Create date and historical sales features.
    """

    data = pd.DataFrame({
        "Sales": series
    })

    data["Day"] = data.index.day
    data["DayOfWeek"] = data.index.dayofweek
    data["Month"] = data.index.month
    data["Quarter"] = data.index.quarter
    data["DayOfYear"] = data.index.dayofyear

    data["Lag_1"] = data["Sales"].shift(1)
    data["Lag_7"] = data["Sales"].shift(7)
    data["Lag_14"] = data["Sales"].shift(14)
    data["Rolling_7"] = data["Sales"].shift(1).rolling(7).mean()
    data["Rolling_28"] = data["Sales"].shift(1).rolling(28).mean()

    return data.dropna()


def create_sales_forecast(df, horizon=30):
    """
    Generate future daily sales forecasts.

    Uses Random Forest when sufficient history is available.
    Otherwise, uses a 7-day average baseline.
    """

    if horizon not in [7, 30, 90]:
        raise ValueError("Choose a forecast horizon of 7, 30 or 90 days.")

    history_df = prepare_daily_sales(df)

    sales_series = history_df.set_index("Date")["Sales"]

    if len(sales_series) < 7:
        raise ValueError(
            "At least 7 days of historical sales are required."
        )

    features = create_features(sales_series)

    metrics = {
        "MAE": None,
        "WAPE_Percent": None
    }

    model_name = "7-day Moving Average Baseline"

    # Train ML model when sufficient historical data exists.
    if len(features) >= 45:

        feature_columns = [
            "Day", "DayOfWeek", "Month", "Quarter",
            "DayOfYear", "Lag_1", "Lag_7",
            "Lag_14", "Rolling_7", "Rolling_28"
        ]

        split_index = int(len(features) * 0.8)

        train = features.iloc[:split_index]
        test = features.iloc[split_index:]

        X_train = train[feature_columns]
        y_train = train["Sales"]

        X_test = test[feature_columns]
        y_test = test["Sales"]

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42
        )

        model.fit(X_train, y_train)

        test_predictions = np.maximum(
            model.predict(X_test), 0
        )

        metrics["MAE"] = float(
            mean_absolute_error(y_test, test_predictions)
        )

        total_actual = y_test.abs().sum()

        if total_actual > 0:
            metrics["WAPE_Percent"] = float(
                (np.abs(y_test.values - test_predictions).sum()
                 / total_actual) * 100
            )

        # Retrain using all available historical data.
        model.fit(
            features[feature_columns],
            features["Sales"]
        )

        model_name = "Random Forest Regressor"

        future_values = sales_series.copy()
        predictions = []

        for _ in range(horizon):

            next_date = future_values.index[-1] + pd.Timedelta(days=1)

            row = pd.DataFrame(
                index=[next_date]
            )

            row["Day"] = next_date.day
            row["DayOfWeek"] = next_date.dayofweek
            row["Month"] = next_date.month
            row["Quarter"] = next_date.quarter
            row["DayOfYear"] = next_date.dayofyear
            row["Lag_1"] = future_values.iloc[-1]
            row["Lag_7"] = future_values.iloc[-7]
            row["Lag_14"] = future_values.iloc[-14]
            row["Rolling_7"] = future_values.tail(7).mean()
            row["Rolling_28"] = future_values.tail(28).mean()

            prediction = max(
                0,
                float(model.predict(row[feature_columns])[0])
            )

            predictions.append({
                "Date": next_date,
                "Forecast_Sales": prediction
            })

            future_values.loc[next_date] = prediction

    #else:
        # Baseline forecast for smaller datasets.
       
    else:
        # 7-day Moving Average Baseline
        average_sales = float(
            sales_series.tail(7).mean()
        )

        predictions = []

        for day in range(1, horizon + 1):
            predictions.append({
                "Date": sales_series.index[-1]
                        + pd.Timedelta(days=day),
                "Forecast_Sales": average_sales
            })

        # Evaluate baseline using historical data
        test_start = max(
            7,
            int(len(sales_series) * 0.8)
        )

        actual_values = []
        predicted_values = []

        for i in range(test_start, len(sales_series)):

            previous_7_days = sales_series.iloc[i-7:i]

            predicted_value = float(
                previous_7_days.mean()
            )

            actual_value = float(
                sales_series.iloc[i]
            )

            actual_values.append(actual_value)
            predicted_values.append(predicted_value)

        if actual_values:

            metrics["MAE"] = calculate_mae(
                actual_values,
                predicted_values
            )

            metrics["WAPE_Percent"] = calculate_wape(
                actual_values,
                predicted_values
            )


    forecast_df = pd.DataFrame(predictions)

    return {
        "history": history_df,
        "forecast": forecast_df,
        "metrics": metrics,
        "model_name": model_name
    }

def forecast_product_demand(df, horizon=30):
    
        
    """
    Estimate future product demand using the
    average daily quantity over the last 7 days.
    """

    required = ["Order_Date", "Product", "Quantity"]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    data = df[required].copy()

    data["Order_Date"] = pd.to_datetime(
        data["Order_Date"], errors="coerce"
    )

    data["Quantity"] = pd.to_numeric(
        data["Quantity"], errors="coerce"
    )

    data = data.dropna(subset=required)

    if data.empty:
        raise ValueError("No valid product sales records found.")

    data["Product"] = data["Product"].astype(str)

    daily = (
        data.groupby(["Order_Date", "Product"])["Quantity"]
        .sum()
        .reset_index()
    )

    latest_date = daily["Order_Date"].max()

    results = []

    for product in sorted(daily["Product"].unique()):

        product_data = (
            daily[daily["Product"] == product]
            .set_index("Order_Date")["Quantity"]
            .sort_index()
        )

        product_data = product_data.asfreq("D", fill_value=0)

        #last_7_days = product_data.loc[
           # product_data.index > latest_date - pd.Timedelta(days=7)
        #]
        # Use the most recent 7 calendar days
        last_7_days = product_data.tail(7)
        # If there are no sales in the last 7 days,
        # use the most recent 30 calendar days
        if last_7_days.sum() == 0:
          recent_sales = product_data.tail(30)
        else:
          recent_sales = last_7_days
        average_daily_demand = float(recent_sales.mean())
        #average_daily_demand = float(last_7_days.mean())

        previous_7_days = product_data.loc[
            (product_data.index > latest_date - pd.Timedelta(days=14))
            & (product_data.index <= latest_date - pd.Timedelta(days=7))
        ]

        previous_average = (
            float(previous_7_days.mean())
            if len(previous_7_days) > 0
            else 0.0
        )

        if average_daily_demand > previous_average:
            trend = "Increasing"
        elif average_daily_demand < previous_average:
            trend = "Decreasing"
        else:
            trend = "Stable"

        results.append({
            "Product": product,
            "Historical_Units": float(product_data.sum()),
            "Average_Daily_Demand": average_daily_demand,
            "Forecast_Demand": round(
                average_daily_demand * horizon, 2
            ),
            "Demand_Trend": trend
        })

    return (
        pd.DataFrame(results)
        .sort_values("Forecast_Demand", ascending=False)
        .reset_index(drop=True)
    )


def calculate_mae(actual, predicted):
    import numpy as np

    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)

    return float(np.mean(np.abs(actual - predicted)))


def calculate_wape(actual, predicted):
    import numpy as np

    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)

    total_actual = np.sum(np.abs(actual))

    if total_actual == 0:
        return None

    return float(
        np.sum(np.abs(actual - predicted)) / total_actual * 100
    )

def compare_forecasting_models(df):
    """
    Compare Moving Average, Exponential Smoothing,
    and Random Forest using the same historical test period.
    """

    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    history_df = prepare_daily_sales(df)

    sales = history_df.set_index("Date")["Sales"]

    if len(sales) < 35:
        raise ValueError(
            "At least 35 days of sales history are required."
        )

    # Use the last 20% as test data
    split_index = int(len(sales) * 0.8)

    train = sales.iloc[:split_index]
    test = sales.iloc[split_index:]

    feature_columns = [
        "Day", "DayOfWeek", "Month", "Quarter",
        "DayOfYear", "Lag_1", "Lag_7",
        "Lag_14", "Rolling_7", "Rolling_28"
    ]

    results = []

    def add_result(name, actual, predicted):

        actual = np.array(actual, dtype=float)
        predicted = np.maximum(
            np.array(predicted, dtype=float), 0
        )

        mae = calculate_mae(actual, predicted)
        wape = calculate_wape(actual, predicted)

        results.append({
            "Model": name,
            "MAE": round(mae, 2),
            "WAPE_Percent": (
                round(wape, 2)
                if wape is not None else None
            )
        })

    # 1. Moving Average
    moving_predictions = []

    for i in range(len(test)):

        previous_values = sales.iloc[
            split_index + i - 7:split_index + i
        ]

        moving_predictions.append(
            float(previous_values.mean())
        )

    add_result(
        "7-day Moving Average",
        test.values,
        moving_predictions
    )

    # 2. Exponential Smoothing
    smoothing_model = SimpleExpSmoothing(
        train,
        initialization_method="estimated"
    ).fit(optimized=True)

    smoothing_predictions = smoothing_model.forecast(
        len(test)
    )

    add_result(
        "Exponential Smoothing",
        test.values,
        smoothing_predictions.values
    )

    # 3. Random Forest
    features = create_features(sales)

    train_features = features[
        features.index <= train.index[-1]
    ]

    test_features = features[
        features.index.isin(test.index)
    ]

    if not train_features.empty and not test_features.empty:

        rf = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42
        )

        rf.fit(
            train_features[feature_columns],
            train_features["Sales"]
        )

        rf_predictions = rf.predict(
            test_features[feature_columns]
        )

        add_result(
            "Random Forest",
            test_features["Sales"].values,
            rf_predictions
        )

    comparison = pd.DataFrame(results)

    return comparison.sort_values(
        "WAPE_Percent",
        ascending=True
    ).reset_index(drop=True)

def compare_forecasting_models(df):
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    history_df = prepare_daily_sales(df)
    sales = history_df.set_index("Date")["Sales"]

    if len(sales) < 35:
        raise ValueError("At least 35 days of sales history are required.")

    # 80/20 chronological split
    split_index = int(len(sales) * 0.8)

    train = sales.iloc[:split_index]
    test = sales.iloc[split_index:]

    results = []

    def add_result(name, actual, predicted):
        actual = np.array(actual, dtype=float)
        predicted = np.maximum(
            np.array(predicted, dtype=float), 0
        )

        results.append({
            "Model": name,
            "MAE": round(calculate_mae(actual, predicted), 2),
            "WAPE_Percent": (
                round(calculate_wape(actual, predicted), 2)
                if calculate_wape(actual, predicted) is not None
                else None
            )
        })

    # --------------------------------
    # 1. MOVING AVERAGE
    # --------------------------------

    moving_prediction = float(train.iloc[-7:].mean())

    moving_predictions = [moving_prediction] * len(test)

    add_result(
        "7-day Moving Average",
        test.values,
        moving_predictions
    )

    # --------------------------------
    # 2. EXPONENTIAL SMOOTHING
    # --------------------------------

    smoothing_model = SimpleExpSmoothing(
        train,
        initialization_method="estimated"
    ).fit(optimized=True)

    smoothing_predictions = smoothing_model.forecast(len(test))

    add_result(
        "Exponential Smoothing",
        test.values,
        smoothing_predictions.values
    )

    # --------------------------------
    # 3. RANDOM FOREST
    # --------------------------------

    feature_columns = [
        "Day", "DayOfWeek", "Month", "Quarter",
        "DayOfYear", "Lag_1", "Lag_7",
        "Lag_14", "Rolling_7", "Rolling_28"
    ]

    train_features = create_features(train)

    if len(train_features) >= 10:

        rf_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42
        )

        rf_model.fit(
            train_features[feature_columns],
            train_features["Sales"]
        )

        # Recursive forecasting: use predictions, not actual test sales
        future_history = train.copy()
        rf_predictions = []

        for _ in range(len(test)):

            next_date = future_history.index[-1] + pd.Timedelta(days=1)

            row = pd.DataFrame([{
                "Day": next_date.day,
                "DayOfWeek": next_date.dayofweek,
                "Month": next_date.month,
                "Quarter": next_date.quarter,
                "DayOfYear": next_date.dayofyear,
                "Lag_1": future_history.iloc[-1],
                "Lag_7": future_history.iloc[-7],
                "Lag_14": future_history.iloc[-14],
                "Rolling_7": future_history.iloc[-7:].mean(),
                "Rolling_28": future_history.iloc[-28:].mean()
            }])

            prediction = max(
                0,
                float(rf_model.predict(row[feature_columns])[0])
            )

            rf_predictions.append(prediction)

            future_history.loc[next_date] = prediction

        add_result(
            "Random Forest",
            test.values,
            rf_predictions
        )

    comparison = pd.DataFrame(results)

    return comparison.sort_values(
        "WAPE_Percent",
        ascending=True,
        na_position="last"
    ).reset_index(drop=True)
