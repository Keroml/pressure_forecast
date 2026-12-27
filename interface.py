"""Минимальная тема приложений."""
import streamlit as st


def heading(title, description, number=None):
    st.set_page_config(page_title=title, layout="wide")
    st.title(title)
    if description:
        st.markdown(description)