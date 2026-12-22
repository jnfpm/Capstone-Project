"""The dashboards' charts (Altair), in the CLEAR palette. Each function takes a table from
dashboard_data and returns a chart; the pages place them.

Colour rules:
- Decisions use the review-status colours of the rest of the app (Escalated red, In review
  violet, Closed green), stacked in that order: violet always separates red from green,
  which red-green colour-blind readers cannot tell apart. Checked with the dataviz palette
  validator on the cream page (#FCF9F2): every check passes in this order.
- One series is violet. "Not flagged" is context, so it is grey and flagged is violet.
- Text is never in a series colour; a 2px gap in the page colour separates touching bars.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
from components import STATUS_STYLES
from dashboard_data import DECISION_NAMES, DECISION_ORDER, Period
from styles import BACKGROUND, BORDER, CHARCOAL, SECONDARY_TEXT, VIOLET

DECISION_COLORS = [
    STATUS_STYLES["Escalated"][0],
    STATUS_STYLES["In review"][0],
    STATUS_STYLES["Closed"][0],
]
CONTEXT_GREY = "#B9B4C2"  # the rest, when one group is the point
BASELINE = "#CFC6D6"  # axis line, one step darker than the gridlines
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
PLOT_WIDTH = 900  # a typical plot width in px, only to cap bar thickness
MAX_BAR = 24  # px: bars never fill their slot


def _bar_size(count: int) -> float:
    """A bar thickness that leaves air between count bars, at most MAX_BAR px."""
    return max(2.0, min(MAX_BAR, 0.6 * PLOT_WIDTH / max(count, 1)))


def _finish(chart: alt.TopLevelMixin, height: int) -> alt.TopLevelMixin:
    """Quiet chrome: hairline grid, grey axis text, legend on top, transparent background."""
    return (
        chart.properties(height=height)
        .configure(background="transparent", font=FONT)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=SECONDARY_TEXT,
            titleColor=SECONDARY_TEXT,
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight=500,
            gridColor=BORDER,
            gridWidth=1,
            domainColor=BASELINE,
            tickColor=BASELINE,
            labelOverlap="greedy",
        )
        .configure_legend(
            orient="top",
            direction="horizontal",
            title=None,
            labelColor=CHARCOAL,
            labelFontSize=12,
            symbolType="square",
            symbolSize=120,
        )
    )


def _decision_color() -> alt.Color:
    names = [DECISION_NAMES[decision] for decision in DECISION_ORDER]
    return alt.Color("name:N", scale=alt.Scale(domain=names, range=DECISION_COLORS), title=None)


def _with_names(table: pd.DataFrame) -> pd.DataFrame:
    """Add the decision's display name and its stacking position."""
    order = {decision: index for index, decision in enumerate(DECISION_ORDER)}
    return table.assign(
        name=table["decision"].map(DECISION_NAMES), stack=table["decision"].map(order)
    )


# ------------------------------------------------------------------ analyst activity


def decisions_over_time(table: pd.DataFrame, period: Period) -> alt.TopLevelMixin:
    """Stacked columns: decisions per bar of the period, split by kind."""
    time_format = "%H:%M" if period.bucket != "1D" else "%d %b"
    table = _with_names(table).assign(
        label=table["bucket"].dt.strftime(time_format),
        when=table["bucket"].dt.strftime("%d %b %Y, %H:%M UTC"),
    )
    labels = list(dict.fromkeys(table["label"]))  # time order, each bar once
    # Zero rows draw nothing (else their outline shows as a dash); the axis still lists
    # every bar of the period, so a quiet hour is a visible gap.
    chart = (
        alt.Chart(table[table["decisions"] > 0])
        .mark_bar(size=_bar_size(len(labels)), stroke=BACKGROUND, strokeWidth=2)
        .encode(
            x=alt.X(
                "label:O",
                scale=alt.Scale(domain=labels),
                title=None,
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("sum(decisions):Q", title="Decisions", axis=alt.Axis(tickMinStep=1)),
            color=_decision_color(),
            order=alt.Order("stack:Q"),
            tooltip=[
                alt.Tooltip("sum(decisions):Q", title="Decisions"),
                alt.Tooltip("name:N", title="Kind"),
                alt.Tooltip("when:N", title="From"),
            ],
        )
    )
    return _finish(chart, 260)


def decisions_by(table: pd.DataFrame, column: str, order: list[str]) -> alt.TopLevelMixin:
    """Horizontal stacked bars: decisions per analyst or risk level, total at each bar's end."""
    table = _with_names(table)
    totals = table.groupby(column, as_index=False)["decisions"].sum()
    y = alt.Y(f"{column}:N", scale=alt.Scale(domain=order), title=None)  # every row, in order
    bars = (
        alt.Chart(table[table["decisions"] > 0])  # zero rows draw nothing; the total says 0
        .mark_bar(size=20, stroke=BACKGROUND, strokeWidth=2)
        .encode(
            y=y,
            x=alt.X("sum(decisions):Q", title="Decisions", axis=alt.Axis(tickMinStep=1)),
            color=_decision_color(),
            order=alt.Order("stack:Q"),
            tooltip=[
                alt.Tooltip(f"{column}:N", title=column.capitalize()),
                alt.Tooltip("name:N", title="Kind"),
                alt.Tooltip("sum(decisions):Q", title="Decisions"),
            ],
        )
    )
    ends = (
        alt.Chart(totals)
        .mark_text(align="left", dx=6, color=CHARCOAL, fontSize=12)
        .encode(y=y, x=alt.X("decisions:Q"), text=alt.Text("decisions:Q", format=","))
    )
    return _finish(alt.layer(bars, ends), 46 * len(order) + 40)


# ------------------------------------------------------------------ transactions


def _hour_crosshair(
    base: alt.Chart, hours: pd.DataFrame
) -> tuple[alt.Chart, alt.Chart, alt.Parameter]:
    """A vertical hairline that follows the pointer to the nearest hour, with a tooltip
    giving both of that hour's numbers, so the reader aims at a time, not at a mark."""
    nearest = alt.selection_point(
        nearest=True, on="pointerover", fields=["hour"], empty=False, clear="pointerout"
    )
    catcher = base.mark_rule(strokeWidth=12, opacity=0).encode(
        tooltip=[
            alt.Tooltip("hour:T", title="Hour", format="%d %b, %H:00"),
            alt.Tooltip("transactions:Q", title="Transactions", format=","),
            alt.Tooltip("alerts:Q", title="Alerts", format=","),
        ]
    ).add_params(nearest)
    rule = base.mark_rule(color=SECONDARY_TEXT, strokeWidth=1).transform_filter(nearest)
    return catcher, rule, nearest


def transactions_per_hour(hours: pd.DataFrame) -> alt.TopLevelMixin:
    """One series over time: a 2px line over a light wash, with a crosshair."""
    base = alt.Chart(hours).encode(
        x=alt.X("hour:T", title=None, axis=alt.Axis(format="%d %b %H:00", tickCount=8))
    )
    y = alt.Y("transactions:Q", title="Transactions per hour", axis=alt.Axis(format="~s"))
    area = base.mark_area(color=VIOLET, opacity=0.1).encode(y=y)
    line = base.mark_line(color=VIOLET, strokeWidth=2, strokeJoin="round").encode(y=y)
    catcher, rule, nearest = _hour_crosshair(base, hours)
    dot = base.mark_point(
        filled=True, color=VIOLET, size=70, stroke=BACKGROUND, strokeWidth=2, opacity=1
    ).encode(y=y).transform_filter(nearest)
    return _finish(alt.layer(area, line, rule, dot, catcher), 220)


def alerts_per_hour(hours: pd.DataFrame) -> alt.TopLevelMixin:
    """Columns: alerts per hour, on the same time axis as transactions_per_hour."""
    base = alt.Chart(hours).encode(
        x=alt.X("hour:T", title=None, axis=alt.Axis(format="%d %b %H:00", tickCount=8))
    )
    bars = base.mark_bar(
        color=VIOLET, size=_bar_size(len(hours)), cornerRadiusTopLeft=2, cornerRadiusTopRight=2
    ).encode(y=alt.Y("alerts:Q", title="Alerts per hour", axis=alt.Axis(tickMinStep=1)))
    catcher, rule, _ = _hour_crosshair(base, hours)
    return _finish(alt.layer(bars, rule, catcher), 180)


def flag_rate_by_format(table: pd.DataFrame) -> alt.TopLevelMixin:
    """Ranked horizontal bars, one hue: the share of each payment format that was flagged."""
    order = list(table["payment_format"])
    y = alt.Y("payment_format:N", sort=order, title=None)
    bars = (
        alt.Chart(table)
        .mark_bar(color=VIOLET, size=18, cornerRadiusEnd=4)
        .encode(
            y=y,
            x=alt.X(
                "flag_rate:Q", title="Share flagged", axis=alt.Axis(format="%", tickCount=5)
            ),
            tooltip=[
                alt.Tooltip("payment_format:N", title="Payment format"),
                alt.Tooltip("flag_rate:Q", title="Share flagged", format=".2%"),
                alt.Tooltip("alerts:Q", title="Alerts", format=","),
                alt.Tooltip("transactions:Q", title="Transactions", format=","),
            ],
        )
    )
    ends = bars.mark_text(align="left", dx=6, color=CHARCOAL, fontSize=12).encode(
        text=alt.Text("flag_rate:Q", format=".1%")
    )
    return _finish(alt.layer(bars, ends), 34 * len(order) + 40)


def amount_distribution(table: pd.DataFrame, bands: list[str]) -> alt.TopLevelMixin:
    """Grouped columns: how flagged (violet) and other (grey) transactions spread over
    amount bands, each as a share of its own group."""
    chart = (
        alt.Chart(table)
        .mark_bar(size=11, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("amount:N", sort=bands, title="Amount (USD)", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("group:N", sort=["Flagged", "Not flagged"]),
            y=alt.Y("share:Q", title="Share of the group", axis=alt.Axis(format="%")),
            color=alt.Color(
                "group:N",
                scale=alt.Scale(domain=["Flagged", "Not flagged"], range=[VIOLET, CONTEXT_GREY]),
                title=None,
            ),
            tooltip=[
                alt.Tooltip("amount:N", title="Amount"),
                alt.Tooltip("group:N", title="Group"),
                alt.Tooltip("share:Q", title="Share of the group", format=".1%"),
                alt.Tooltip("transactions:Q", title="Transactions", format=","),
            ],
        )
    )
    return _finish(chart, 260)
