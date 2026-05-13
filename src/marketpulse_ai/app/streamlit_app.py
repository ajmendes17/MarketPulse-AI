"""Streamlit dashboard entry point."""

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="MarketPulse AI", layout="wide")
    st.title("MarketPulse AI")
    st.caption("Educational stock signal research dashboard.")
    st.info("The data pipeline and models will be added in the next milestone.")


if __name__ == "__main__":
    main()

