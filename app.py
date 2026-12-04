import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from train_model import preprocess_text
from config import MODEL_PATH

st.set_page_config(page_title="ReviewCheck")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception:
    st.error("Unable to load the trained model.")
    st.stop()

# Home
st.title("ReviewCheck")
st.caption("AI-Powered Fake Review Detection")
st.write("Detect suspicious product reviews and improve trust in online shopping.")

if "start" not in st.session_state:
    st.session_state.start = False

if not st.session_state.start:
    if st.button("Get Started", type="primary"):
        st.session_state.start = True
        st.rerun()

# Analysis
if st.session_state.start:

    st.divider()
    st.header("Analyze Reviews")

    option = st.radio(
        "Choose a method",
        ["Single Review", "Upload CSV"],
        horizontal=True
    )

    reviews = []

    if option == "Single Review":
        review = st.text_area("Enter your review")

        if review.strip():
            reviews = [review]

    else:
        file = st.file_uploader("Upload CSV", type="csv")

        if file:
            try:
                df = pd.read_csv(file)

                if "text_" in df.columns:
                    reviews = df["text_"].dropna().astype(str).tolist()

                elif "Review" in df.columns:
                    reviews = df["Review"].dropna().astype(str).tolist()

                else:
                    st.error("CSV must contain text_ or Review column.")

            except Exception:
                st.error("Invalid CSV file, please try again.")

    # Prediction
    if st.button("Analyze Reviews", type="primary"):

        st.session_state.results = None
        st.session_state.show_chart = False
        st.session_state.result_method = option

        valid = []

        for review in reviews:
            cleaned = preprocess_text(review)

            if cleaned:
                valid.append((review, cleaned))

        if not valid:
            st.warning("Please enter valid English reviews.")

        else:
            original, cleaned = zip(*valid)
            predictions = model.predict(list(cleaned))

            labels = {
                "CG": "Fake",
                "OR": "Genuine",
                "Fake": "Fake",
                "Genuine": "Genuine"
            }

            if all(p in labels for p in predictions):
                st.session_state.results = pd.DataFrame({
                    "Review": original,
                    "Prediction": [labels[p] for p in predictions]
                })
            else:
                st.error("Unknown model labels.")

    # Results
    results = st.session_state.get("results")

    if results is not None and st.session_state.result_method == option:

        st.subheader("Analysis Results")

        genuine = (results["Prediction"] == "Genuine").sum()
        fake = (results["Prediction"] == "Fake").sum()

        if option == "Single Review":

            if genuine == 1:
                st.success("Likely Genuine Review")
            else:
                st.error("Suspicious Review")

        else:
            col1, col2 = st.columns(2)

            col1.success(f"Genuine Reviews: {genuine}")
            col2.error(f"Fake Reviews: {fake}")

            if fake > 0:
                st.subheader("Suspicious Reviews")
                st.dataframe(results[results["Prediction"] == "Fake"])

        # Pie Chart
        if st.button("Show Pie Chart", type="primary"):
            st.session_state.show_chart = True

        if st.session_state.get("show_chart", False):

            fig, ax = plt.subplots(figsize=(4, 3))

            ax.pie(
                [genuine, fake],
                labels=["Genuine", "Fake"],
                colors=["#16A34A", "#EF4444"],
                autopct="%1.1f%%"
            )

            st.pyplot(fig)
            plt.close(fig)

        if option == "Upload CSV":
            st.download_button(
                "Download Results",
                results.to_csv(index=False),
                "results.csv",
                "text/csv"
            )