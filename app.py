import streamlit as st
import pandas as pd
import joblib
# ---------------- LOCAL RAG CHATBOT ----------------
st.divider()
st.subheader("🤖 RAG - Road Accident Assistant")
st.write("Ask questions about the accident dataset. No API key required.")

def local_rag_answer(question, data):
    q = question.lower()

    # Available dataset information
    categories = {
        "state": "state",
        "city": "city",
        "severity": "accident_severity",
        "weather": "weather",
        "road": "road_type",
        "traffic": "traffic_density",
        "cause": "cause"
    }

    # Find requested category
    column = None

    if any(word in q for word in ["state", "states"]):
        column = "state"
    elif any(word in q for word in ["city", "cities"]):
        column = "city"
    elif any(word in q for word in ["severity", "fatal", "major", "minor"]):
        column = "accident_severity"
    elif "weather" in q:
        column = "weather"
    elif "road" in q:
        column = "road_type"
    elif any(word in q for word in ["traffic", "density"]):
        column = "traffic_density"
    elif "cause" in q:
        column = "cause"

    if column is None:
        if any(word in q for word in ["total", "how many", "number of", "count"]):
            return f"Total accidents in the dataset: {len(data):,}"
        if "casualt" in q:
            total = pd.to_numeric(
                data["casualties"], errors="coerce"
            ).fillna(0).sum()
            return f"Total casualties: {total:,.0f}"

        return (
            "I can answer questions about total accidents, "
            "states, cities, severity, weather, roads, traffic density, "
            "accident causes and casualties."
        )

    counts = data[column].value_counts()

    if counts.empty:
        return "No matching information found in the dataset."

    highest_name = str(counts.index[0])
    highest_count = int(counts.iloc[0])

    if any(word in q for word in ["highest", "most", "maximum", "top"]):
        return (
            f"{highest_name} has the highest number of accidents "
            f"({highest_count:,}) according to the dataset."
        )

    if any(word in q for word in ["lowest", "least", "minimum"]):
        lowest_name = str(counts.index[-1])
        lowest_count = int(counts.iloc[-1])
        return (
            f"{lowest_name} has the lowest number of accidents "
            f"({lowest_count:,}) according to the dataset."
        )

    result = counts.head(10).to_string()

    return (
        f"Accident counts by {column.replace('_', ' ')}:\n\n"
        f"{result}"
    )


question = st.chat_input("Ask about road accidents...")

if question:
    st.chat_message("user").write(question)

    with st.chat_message("assistant"):
        answer = local_rag_answer(question, df)
        st.write(answer)
