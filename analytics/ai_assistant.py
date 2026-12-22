
import requests
import pandas as pd


def ask_retail_ai(question, segment_summary, rfm):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    if rfm.empty or segment_summary.empty:
        raise ValueError("Customer analytics data is empty.")

    summary_columns = [
        "Segment",
        "Customers",
        "Revenue",
        "Revenue_Share_Percent",
        "Average_Recency",
        "Average_Frequency",
        "Average_Spending"
    ]

    summary_data = (
        segment_summary[summary_columns]
        .fillna(0)
        .to_dict(orient="records")
    )

    context = {
        "total_customers": int(
            rfm["Customer_ID"].nunique()
        ),
        "total_revenue": round(
            float(rfm["Monetary"].sum()), 2
        ),
        "average_customer_spending": round(
            float(rfm["Monetary"].mean()), 2
        ),
        "customer_segments": summary_data
    }

    prompt = f"""
    You are an expert Retail Business Intelligence Assistant.

    Analyze this retail business data:

    {context}

    Business Question:
    {question}

    Provide:
    1. Business observations
    2. Customer behavior analysis
    3. Business opportunities
    4. Practical recommendations

    Use simple language.
    Do not invent numbers.
    """

    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": "qwen3:1.7b",
                "messages": [
                    {
                        "role": "user",
                        "content": prompt + "\n/no_think"
                    }
                ],
                "think": False,
                "stream": False,
                "keep_alive": "10m",
                "options": {
                   "num_predict": 150,
                   "num_ctx": 2048,
                   "temperature": 0.3
             }
            },
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return result["message"]["content"]

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Ollama is not running. Please start Ollama."
        )

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "AI response timed out. Try again."
        )

    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Ollama API error: {e}")
