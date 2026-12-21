"""Case page: one alert's case. Opened from the Alerts page with ?alert=<row_id>."""

from __future__ import annotations

import streamlit as st

if st.button("Back to alerts", icon=":material/arrow_back:", type="tertiary"):
    st.switch_page("pages/alerts.py")

alert_param = st.query_params.get("alert", "")
if not alert_param.isdigit():
    st.warning("No alert selected. Open an alert from the Alerts page.")
    st.stop()

row_id = int(alert_param)
st.title(f"Alert #{row_id}")
st.info("The case view (alert details, review and decision) comes in step 4.")
