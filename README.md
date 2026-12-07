# Profitability Decision Support (Streamlit)

An interactive web app that helps managers understand **why strong sales are not turning into profit**, where to
intervene, and what it would take to reach a profit or margin target.

Upload an order-level CSV and the app will:

- **Diagnose**: sales, discounts, returns, product and delivery costs, reconciled to contribution profit.
- **Explain**: profit and margin by category, campaign, product, sales channel, city, discount depth and delivery
  timeliness; return reasons; delivery performance and customer ratings; auto-generated *Management Insights*.
- **Test decisions**: what-if scenarios (discount cap, fewer returns, cheaper delivery, lower product cost) with
  stand-alone and interaction effects, saved-scenario comparison and sensitivity curves.
- **Goal seek**: find the smallest combined change to chosen levers that reaches a target profit or margin, and
  report clearly when a target is *proven* unattainable within limits vs. *not found* by the search.
- **Prioritise**: rank candidate interventions by estimated gain × feasibility × confidence.

No dataset is included in this repository. Users upload their own file in the app.

## Privacy

This is a public classroom app. **Do not upload confidential or personal data.** Uploaded files are processed in
server memory for the current browser session only. They are not written to disk, cached across sessions, logged
or sent to any external service, and they are cleared when the upload is removed or replaced.

## Input file

A CSV (any file name) with one row per order. Column names are matched ignoring case, spaces and underscores.

| Required | Meaning |
|---|---|
| `Order_Date` | Order date |
| `Units` | Units ordered |
| `Gross_Sales_INR` *or* `List_Price_INR` | Sales before discount, or list price per unit |
| `Net_Sales_INR` | Sales after discount |
| `Unit_Cost_INR` | Product cost per unit |
| `Delivery_Cost_INR` | Outbound delivery cost |
| `Return_Handling_Cost_INR` | Reverse-logistics cost (0 if not returned) |
| `Returned` | Yes / No |

Optional (unlock more analysis): `Order_ID`, `Order_Hour`, `City`, `Category`, `Product`, `Sales_Channel`,
`Campaign`, `Discount_Pct`, `Delivery_Distance_km`, `Promised_Delivery_Hours`, `Actual_Delivery_Hours`,
`Return_Reason`, `Customer_Rating`, `Contribution_Profit_INR` (used to cross-check the profit formula).

## Measure definitions

| Measure | Calculation |
|---|---|
| Net sales | Value of all orders after discount, before returns |
| Refunds | Net sales of returned orders (fully refunded) |
| Net revenue | Net sales − Refunds |
| Product cost | Unit cost × Units for **all** orders (returned goods assumed written off) |
| Contribution profit | Net revenue − Product cost − Delivery cost − Return handling cost |
| **Profit margin** | Contribution profit ÷ **Net revenue** |
| Return rate | Returned orders ÷ orders |
| On-time rate | Actual delivery hours ≤ promised hours |

The app checks this formula against the file's own profit column when one is supplied.

## Run locally

Requires Python 3.11–3.13 (developed and tested on **Python 3.13**).

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt        # Windows: .venv\Scripts\python.exe -m pip ...
.venv/bin/python -m streamlit run app.py                    # Windows: .venv\Scripts\python.exe -m streamlit run app.py
```

Then open http://localhost:8501 and upload a CSV.

### Tests

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q
```

Tests generate their data in memory. A test against a local `orders.csv` runs only if that file is present (it is
git-ignored and never committed).

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (the `.gitignore` keeps datasets, virtual environments and secrets out).
2. Go to https://share.streamlit.io → **Create app** → choose the repository, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose **Python 3.13**.
4. Deploy. No API keys or secrets are needed.

## Project structure

```
app.py              Streamlit user interface
analytics.py        Data validation, cleaning, measures, scenarios, goal seek, insights (no UI)
tests/test_app.py   Automated tests (analytics + headless UI)
requirements.txt    Runtime dependencies
.streamlit/config.toml  App settings (upload limit, privacy-friendly defaults)
```

## Limitations

- Findings are **associations** in historical data, not proven causes.
- Scenario and goal-seek results are **estimates** under stated assumptions (e.g. customer response to smaller
  discounts is a user-set assumption; capping discounts is not assumed to change return behaviour).
- Values are assumed to be in Indian rupees (₹).
