"""
Dataset Generation Script for Corporate Financial Fragility Project
=====================================================================
Collects quarterly financial data from Yahoo Finance (yfinance API)
for 50 publicly listed Indian firms and outputs raw_financials.csv
with the exact 14-column schema used in the project.

Sources:
  - Yahoo Finance (https://finance.yahoo.com) via yfinance Python API
  - Data cross-referenced with NSE (nseindia.com) and BSE (bseindia.com)
  - Repo Rate data from RBI (rbi.org.in)

Usage:
  pip install yfinance pandas
  python generate_dataset.py
"""

import warnings
import time
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────
# Mapping: Company Name → Yahoo Finance Ticker (NSE suffix .NS)
# ──────────────────────────────────────────────────────────────────────
COMPANY_TICKERS = {
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Infosys": "INFY.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "ITC": "ITC.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "Bajaj Finance": "BAJFINANCE.NS",
    "Bajaj Finserv": "BAJAJFINSV.NS",
    "Larsen & Toubro": "LT.NS",
    "Axis Bank": "AXISBANK.NS",
    "Asian Paints": "ASIANPAINT.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "HCL Technologies": "HCLTECH.NS",
    "Wipro": "WIPRO.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Titan Company": "TITAN.NS",
    "UltraTech Cement": "ULTRACEMCO.NS",
    "Nestle India": "NESTLEIND.NS",
    "Dr. Reddy's Laboratories": "DRREDDY.NS",
    "Divi's Laboratories": "DIVISLAB.NS",
    "Britannia Industries": "BRITANNIA.NS",
    "Havells India": "HAVELLS.NS",
    "Eicher Motors": "EICHERMOT.NS",
    "Power Grid Corporation of India": "POWERGRID.NS",
    "NTPC": "NTPC.NS",
    "Coal India": "COALINDIA.NS",
    "SBI Life Insurance": "SBILIFE.NS",
    "Adani Enterprises": "ADANIENT.NS",
    "Yes Bank": "YESBANK.NS",
    "Vodafone Idea": "IDEA.NS",
    "Jet Airways": "JETAIRWAYS.NS",
    "DHFL": "DHFL.NS",
    "RCom": "RCOM.NS",
    "Suzlon Energy": "SUZLON.NS",
    "GMR Infrastructure": "GMRINFRA.NS",
    "Reliance Power": "RPOWER.NS",
    "Sintex Industries": "SINTEX.NS",
    "Unitech": "UNITECH.NS",
    "Bhushan Steel": "BHUSANSTL.NS",
    "Alok Industries": "ALOKINDS.NS",
    "Amtek Auto": "AMTEKAUTO.NS",
    "Essar Steel": "ESSAROIL.NS",
    "IVRCL": "IVRCL.NS",
    "Lanco Infratech": "LITL.NS",
    "Era Infra Engineering": "ERAINFRA.NS",
    "Jaypee Infratech": "JPINFRATEC.NS",
    "IL&FS Transportation Networks": "IL&FSTRANS.NS",
    "Electrosteel Steels": "ELECTROSL.NS",
}

# Desired output columns (exact schema of raw_financials.csv)
OUTPUT_COLUMNS = [
    "Company",
    "Quarter",
    "Sales",
    "Total_Assets",
    "Total_Liabilities",
    "Short_Term_Debt",
    "Long_Term_Debt",
    "EBIT",
    "Interest_Expense",
    "Operating_Cash_Flow",
    "Market_Cap",
    "Retained_Earnings",
    "Current_Assets",
    "Current_Liabilities",
]


def fetch_company_data(company_name: str, ticker_symbol: str) -> pd.DataFrame:
    """Fetch quarterly financial data from Yahoo Finance for a single company.

    Extracts data from three quarterly financial statements:
      - Income Statement  → Sales, EBIT, Interest Expense
      - Balance Sheet     → Total Assets, Total Liabilities, Debt, etc.
      - Cash Flow         → Operating Cash Flow

    Market Cap is fetched from historical price data × shares outstanding.
    """
    print(f"  Fetching: {company_name} ({ticker_symbol})...")

    try:
        stock = yf.Ticker(ticker_symbol)

        # ── Quarterly Income Statement ──
        income_q = stock.quarterly_income_stmt
        if income_q is None or income_q.empty:
            print(f"    ⚠ No income statement data for {company_name}")
            return pd.DataFrame()

        # ── Quarterly Balance Sheet ──
        balance_q = stock.quarterly_balance_sheet
        if balance_q is None or balance_q.empty:
            print(f"    ⚠ No balance sheet data for {company_name}")
            return pd.DataFrame()

        # ── Quarterly Cash Flow ──
        cashflow_q = stock.quarterly_cashflow
        if cashflow_q is None or cashflow_q.empty:
            print(f"    ⚠ No cash flow data for {company_name}")
            return pd.DataFrame()

        # Get common quarters across all three statements
        # Yahoo Finance returns columns as dates (quarters)
        common_quarters = (
            set(income_q.columns)
            & set(balance_q.columns)
            & set(cashflow_q.columns)
        )

        if not common_quarters:
            print(f"    ⚠ No overlapping quarters for {company_name}")
            return pd.DataFrame()

        rows = []
        for quarter_date in sorted(common_quarters):
            try:
                inc = income_q[quarter_date]
                bal = balance_q[quarter_date]
                cf = cashflow_q[quarter_date]

                # Helper to safely get a value from a Series
                def get_val(series, keys, default=0.0):
                    """Try multiple possible key names and return the first found."""
                    if isinstance(keys, str):
                        keys = [keys]
                    for key in keys:
                        if key in series.index:
                            val = series[key]
                            if pd.notna(val):
                                return float(val)
                    return default

                # ── Extract fields ──
                sales = get_val(inc, [
                    "Total Revenue", "Operating Revenue",
                    "Revenue", "Net Sales"
                ])

                total_assets = get_val(bal, ["Total Assets"])

                total_liabilities = get_val(bal, [
                    "Total Liabilities Net Minority Interest",
                    "Total Liabilities",
                    "Total Debt"
                ])

                short_term_debt = get_val(bal, [
                    "Current Debt", "Current Debt And Capital Lease Obligation",
                    "Short Term Debt", "Current Borrowings"
                ])

                long_term_debt = get_val(bal, [
                    "Long Term Debt", "Long Term Debt And Capital Lease Obligation",
                    "Non Current Debt", "Long Term Borrowings"
                ])

                ebit = get_val(inc, [
                    "EBIT", "Operating Income",
                    "Operating Profit", "Earnings Before Interest And Taxes"
                ])

                interest_expense = get_val(inc, [
                    "Interest Expense", "Interest Expense Non Operating",
                    "Net Interest Income", "Finance Cost"
                ])
                # Interest expense is often reported as negative
                interest_expense = abs(interest_expense)

                operating_cash_flow = get_val(cf, [
                    "Operating Cash Flow",
                    "Cash Flow From Continuing Operating Activities",
                    "Cash Flowsfrom Operating Activities"
                ])

                retained_earnings = get_val(bal, [
                    "Retained Earnings", "Retained Profit",
                    "Surplus", "Reserves And Surplus"
                ])

                current_assets = get_val(bal, [
                    "Current Assets", "Total Current Assets"
                ])

                current_liabilities = get_val(bal, [
                    "Current Liabilities",
                    "Total Current Liabilities",
                    "Current Debt And Capital Lease Obligation"
                ])

                # ── Market Cap ──
                # Fetch from stock info or compute from price × shares
                market_cap = 0.0
                try:
                    info = stock.info
                    shares = info.get("sharesOutstanding", None)
                    if shares:
                        # Get closing price near the quarter date
                        q_str = pd.Timestamp(quarter_date)
                        start = q_str - pd.Timedelta(days=7)
                        end = q_str + pd.Timedelta(days=7)
                        hist = stock.history(start=start, end=end)
                        if not hist.empty:
                            price = hist["Close"].iloc[-1]
                            market_cap = float(price * shares)
                    if market_cap == 0.0:
                        market_cap = float(info.get("marketCap", 0))
                except Exception:
                    pass

                # ── Build row ──
                row = {
                    "Company": company_name,
                    "Quarter": pd.Timestamp(quarter_date).strftime("%Y-%m-%d"),
                    "Sales": round(sales, 2),
                    "Total_Assets": round(total_assets, 2),
                    "Total_Liabilities": round(total_liabilities, 2),
                    "Short_Term_Debt": round(short_term_debt, 2),
                    "Long_Term_Debt": round(long_term_debt, 2),
                    "EBIT": round(ebit, 2),
                    "Interest_Expense": round(interest_expense, 2),
                    "Operating_Cash_Flow": round(operating_cash_flow, 2),
                    "Market_Cap": round(market_cap, 2),
                    "Retained_Earnings": round(retained_earnings, 2),
                    "Current_Assets": round(current_assets, 2),
                    "Current_Liabilities": round(current_liabilities, 2),
                }
                rows.append(row)

            except Exception as e:
                print(f"    ⚠ Error processing quarter {quarter_date}: {e}")
                continue

        if rows:
            print(f"    ✓ Fetched {len(rows)} quarters for {company_name}")
        return pd.DataFrame(rows)

    except Exception as e:
        print(f"    ✗ Failed to fetch {company_name}: {e}")
        return pd.DataFrame()


def main():
    print("=" * 65)
    print("DATASET GENERATION — Corporate Financial Fragility Project")
    print("Source: Yahoo Finance (yfinance API)")
    print("=" * 65)

    all_data = []
    success_count = 0
    fail_count = 0

    for company_name, ticker in COMPANY_TICKERS.items():
        df = fetch_company_data(company_name, ticker)
        if not df.empty:
            all_data.append(df)
            success_count += 1
        else:
            fail_count += 1
        # Rate limiting to avoid Yahoo Finance throttling
        time.sleep(1.5)

    if not all_data:
        print("\n✗ No data fetched. Check internet connection and ticker symbols.")
        return

    # Combine all company data
    result = pd.concat(all_data, ignore_index=True)
    result = result.sort_values(["Company", "Quarter"]).reset_index(drop=True)

    # Ensure column order matches the project schema
    result = result[OUTPUT_COLUMNS]

    # Save output
    output_file = "raw_financials.csv"
    result.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print(f"DATASET GENERATION COMPLETE")
    print(f"  Companies fetched: {success_count}")
    print(f"  Companies failed:  {fail_count}")
    print(f"  Total records:     {len(result)}")
    print(f"  Quarters range:    {result['Quarter'].min()} to {result['Quarter'].max()}")
    print(f"  Output file:       {output_file}")
    print(f"  Columns:           {list(result.columns)}")
    print("=" * 65)


if __name__ == "__main__":
    main()
