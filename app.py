import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="ReviewCheck", page_icon="✅")

# Hide Streamlit toolbar
st.markdown("""
<style>
header, footer, #MainMenu {
    display: none;
}
[data-testid="stToolbar"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)

st.title("ReviewCheck")
st.caption("AI-Powered Fake Review Detection")
st.write("Detect suspicious product reviews and improve trust in online shopping.")

# Get Started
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
                reviews = df["Review"].dropna().tolist()
                st.dataframe(df)
            except Exception:
                st.error("Upload a valid CSV with a Review column.")

    if st.button("Analyze Reviews", type="primary"):
        st.session_state.analyzed = bool(reviews)
        st.session_state.show_chart = False

        if not reviews:
            st.warning("Please enter or upload reviews.")

    # Results
    if st.session_state.get("analyzed", False):

        st.subheader("Analysis Results")
        st.info("Demo results — AI model not connected yet.")

        genuine = 80
        fake = 20

        col1, col2 = st.columns(2)

        col1.success(f"Genuine Reviews: {genuine}%")
        col2.error(f"Fake Reviews: {fake}%")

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