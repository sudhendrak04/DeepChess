"""Entry point for the DeepChess dashboard."""

import streamlit as st

st.set_page_config(page_title="DeepChess")
page = st.navigation([
    st.Page("play.py", title="Play", default=True),
    st.Page("network_inspector.py", title="Network Inspector"),
    st.Page("training_results.py", title="Training Results"),
])
page.run()
