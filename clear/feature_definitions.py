"""Plain-language definitions of the alert model's features, for the assistant.

The model's reasons name features, such as 'conversion_before=1 (+2.09)'. Without a definition
the assistant guessed what a feature means. These follow DICTIONARY in
modelling/pipeline/02_PREPROCESSING.py, which builds the features; keep the two in step. That file
writes its own copy under modelling/data/, which is not committed, so the app cannot read it.

t is the alert transaction's time. "In the 48 hours before" means [t - 48 h, t): the alert
transaction itself is never counted.
"""

from __future__ import annotations

import re

# Said of the features that come from how the synthetic data was generated (EDA A5, B8, B15).
GENERATOR_NOTE = (
    " In this synthetic dataset this pattern comes from how the data generator creates "
    "laundering, so it may not carry over to real transactions."
)

FEATURE_DEFINITIONS = {
    # Activity counts in the 48 hours before the alert (EDA B12).
    "snd_sent_48h": "Number of transfers the sender made in the 48 hours before.",
    "snd_recv_48h": "Number of transfers the sender received in the 48 hours before.",
    "rcv_recv_48h": "Number of transfers the receiver received in the 48 hours before.",
    "rcv_sent_48h": "Number of transfers the receiver made in the 48 hours before.",
    "snd_cpty_48h": "Number of different accounts the sender paid in the 48 hours before.",
    "rcv_cpty_48h": "Number of different accounts that paid the receiver in the 48 hours before.",
    # The pair (EDA B14).
    "pair_prev_48h": "Number of transfers from this sender to this receiver in the 48 hours before.",
    "new_pair_48h": "1 if the sender did not pay this receiver in the 48 hours before.",
    "reverse_pair_48h": "1 if the receiver paid the sender in the 48 hours before.",
    # Shorter windows (EDA B13).
    "snd_sent_24h": "Number of transfers the sender made in the 24 hours before.",
    "snd_sent_60m": "Number of transfers the sender made in the 60 minutes before.",
    "rcv_recv_24h": "Number of transfers the receiver received in the 24 hours before.",
    "rcv_recv_60m": "Number of transfers the receiver received in the 60 minutes before.",
    # Network shape (EDA B16b).
    "snd_cpty_6h": "Number of different accounts the sender paid in the 6 hours before (fan-out).",
    "rcv_cpty_6h": "Number of different accounts that paid the receiver in the 6 hours before (fan-in).",
    "snd_in_cpty_48h": "Number of different accounts that paid the sender in the 48 hours before.",
    "rcv_out_cpty_48h": "Number of different accounts the receiver paid in the 48 hours before.",
    "sg_paths_48h": (
        "Number of accounts that, in the 48 hours before, received money from the sender and "
        "also paid the receiver."
    ),
    "cycle3_48h": (
        "Number of accounts that, in the 48 hours before, received money from the receiver and "
        "also paid the sender."
    ),
    "snd_recv_usd_24h": (
        "Money the sender received from other accounts in the 24 hours before, in USD, on a log "
        "scale: ln(1 + amount)."
    ),
    "snd_amt_vs_mean_48h": (
        "How this amount compares with the sender's average transfer in the 48 hours before, on a "
        "log scale: above 0 means larger than usual. 0 if the sender sent nothing."
    ),
    "snd_new_format_48h": (
        "1 if the sender made transfers in the 48 hours before, but none with this payment format."
        + GENERATOR_NOTE
    ),
    # Quiet accounts (EDA B14).
    "snd_quiet_48h": "1 if the sender neither sent nor received money in the 48 hours before.",
    "rcv_quiet_48h": "1 if the receiver neither sent nor received money in the 48 hours before.",
    # Money moving through (EDA B15).
    "snd_dwell_h": (
        "Hours since the sender last received money from another account, capped at 24."
    ),
    "passthrough": (
        "1 if the sender's latest earlier receipt from another account arrived within 24 hours "
        "and is within 10% of this payment in USD."
    ),
    "conversion_before": (
        "1 if, in the same minute, the sender transferred money to itself converting into this "
        "payment's currency, for the same amount." + GENERATOR_NOTE
    ),
    # Accounts and parties (EDA A8, B9, B16).
    "snd_hub": "1 if the sender had 500 or more different counterparties on the training dates.",
    "rcv_hub": "1 if the receiver had 500 or more different counterparties on the training dates.",
    "cross_bank": "1 if the sender's and the receiver's banks have different names.",
    "cross_border": "1 if the sender's and the receiver's countries differ.",
    "same_entity": "1 if the same owner holds both accounts.",
    "currency_changes": "1 if the payment currency differs from the receiving currency.",
    # Amount (EDA A7, B11).
    "log_amount_usd": "The amount paid in USD, on a log scale: ln(1 + amount).",
    # Categories (EDA B8, B10).
    "payment_format": (
        "The payment format, such as ACH, Cheque or Wire." + GENERATOR_NOTE
    ),
    "payment_currency": "The payment currency.",
    "country_from": "The sender's country, read from the sender's bank name.",
    "country_to": "The receiver's country, read from the receiver's bank name.",
    "etype_from": (
        "The sender's owner type, read from the start of the owner name (for example "
        "'Corporation #34854' gives Corporation)."
    ),
    "etype_to": (
        "The receiver's owner type, read from the start of the owner name (for example "
        "'Corporation #34854' gives Corporation)."
    ),
}

_REASON_FEATURE = re.compile(r"([a-z][a-z0-9_]*)=")


def reason_definitions(reasons) -> dict[str, str]:
    """The definition of every feature the reasons name, in the order they are named.

    A feature without a definition is left out rather than guessed."""
    found: dict[str, str] = {}
    for reason in reasons:
        for name in _REASON_FEATURE.findall(str(reason)):
            if name in FEATURE_DEFINITIONS:
                found.setdefault(name, FEATURE_DEFINITIONS[name])
    return found
