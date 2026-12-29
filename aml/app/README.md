# CLEAR chat application

Configure [analyst sign-in](../../README.md#analyst-sign-in) first. Then run from the repository root:

```bash
uv run streamlit run aml/app/main.py
```

The analyst can chat with the configured model, list saved test alerts, and ask
the assistant to run the existing mediated review for an alert. The review tool
can make up to 18 additional model calls. The app asks the user to agree to the
provider-data notice before enabling chat.

The assistant may read only the safe alert fields and saved scores. It must never
read ground-truth columns such as `Is Laundering`, `Attempt ID`, or `Pattern Type`.
Store provider credentials in the repository-root `.env` file; never commit it.
