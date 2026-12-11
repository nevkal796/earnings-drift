# Earnings Call Sentiment Drift Tracker

**Live dashboard:** https://earnings-drift.onrender.com/

A research pipeline that extracts linguistic features from SEC 8-K earnings filings and correlates them with subsequent stock price returns. Built to investigate whether executive communication patterns — hedging frequency, sentiment, readability complexity — carry predictive signal about near-term price movement.

---

## Research Question

Do measurable changes in executive language in earnings press releases predict subsequent stock returns? Specifically, do executives use more hedging language, more complex prose, or more negative sentiment in quarters that precede negative price movement?

---

## Findings

Research snapshot: **281 filings** from **18 companies**, **January 2024 – May 2026**. The live dashboard refreshes daily, so its numbers can differ. Full tables are in [`RESEARCH.md`](./RESEARCH.md).

| Finding | Correlation | P-Value | Interpretation |
|---|---|---|---|
| Specificity Score → 30d Return | r = -0.26 | p < 0.001 ✓ | Filings with more numbers per 1,000 words went with lower returns |
| Same, normalized within company | r = -0.13 | p = 0.027 ✓ | Smaller, but holds against each company's own baseline |
| AAPL Hedging → 30d Return | r = -0.70 | p = 0.017 ✓ | Apple's normally direct communication style: elevated hedging is a strong negative signal |
| AAPL FinBERT Positive → 30d Return | r = +0.61 | p = 0.048 ✓ | Positive sentiment in Apple filings predicts positive near-term returns |
| GOOGL Fog Index → 30d Return | r = -0.77 | p = 0.016 ✓ | Google's filings become linguistically denser before negative price moves |

**Limitations:** correlations are in-sample, use raw (not market-adjusted) returns, and were not corrected for multiple comparisons. The per-company rows are exploratory (9–11 observations each). The reason behind the specificity result is unknown.

---

## Architecture

```
SEC EDGAR API → ingestion pipeline → Neon (PostgreSQL)
                                          ↓
                              NLP feature extraction
                         (FinBERT + hedging lexicon
                          + Gunning Fog + specificity)
                                          ↓
                          Yahoo Finance price data
                                          ↓
                          Spearman correlation analysis
                                          ↓
                          Plotly Dash dashboard → Render
```

---

## Dashboard

The dashboard is organized into three tabs:

- **Headline** — key finding with prominent metric cards (Spearman r, p-value, win rate, N), a summary insight block, and a drift chart for the top signal
- **Explore** — interactive cohort builder with sector/market-cap/sentiment filters, cohort table with sortable columns, keyword pressure panel, post-print drift chart, sentiment distribution, and a feature × return correlation panel
- **Findings** — static research findings table

Visual design: obsidian dark theme with green accent, dot-grid background, and tab fade-in animation.

---

## Linguistic Features

**Hedging Score** — frequency of epistemic hedging terms (may, could, believe, approximately, potentially) per 1000 words. Based on the Loughran-McDonald financial sentiment lexicon.

**Uncertainty Score** — frequency of explicit uncertainty and risk language (volatile, headwind, pressure, challenge) per 1000 words.

**Specificity Score** — density of concrete numeric references (revenue figures, percentages, guidance ranges) per 1000 words. Counterintuitively negative — see findings.

**Gunning Fog Index** — readability metric measuring average sentence length and proportion of complex words (3+ syllables). Higher scores indicate denser, harder-to-parse prose.

**FinBERT Sentiment** — positive/negative/neutral scores from ProsusAI/finbert, a BERT model fine-tuned on financial text. Chunked at 400 words and averaged across the full document. Polarity = positive − negative.

---

## Stack

- **Ingestion:** Python, SEC EDGAR API, BeautifulSoup
- **Storage:** [Neon](https://neon.tech) serverless PostgreSQL
- **NLP:** Hugging Face Transformers (FinBERT), custom lexicon-based scorers
- **Price data:** yfinance
- **Analysis:** pandas, scipy (Spearman correlation)
- **Dashboard:** Plotly Dash 4
- **Hosting:** [Render](https://render.com)

---

## Setup

**Prerequisites:** Python 3.12+, PostgreSQL

```bash
git clone https://github.com/nevkal796/earnings-drift.git
cd earnings-drift
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file:

```
DB_HOST=your_neon_host
DB_PORT=5432
DB_NAME=neondb
DB_USER=your_user
DB_PASSWORD=your_password
DB_SSLMODE=require
SEC_USER_AGENT=your_email@gmail.com
```

Create the database schema:

```bash
psql "postgresql://user:password@host/dbname?sslmode=require" -f db/schema.sql
```

Run the full pipeline:

```bash
python -m ingestion.ingest       # fetch SEC filings
python -m features.pipeline      # extract linguistic features
python -m prices.returns         # fetch price data
python -m analysis.correlations  # run correlation analysis
python -m dashboard.app          # launch dashboard at localhost:8050
```

---

## Extending This Project

- **Expand corpus** — increase to 50+ companies across multiple sectors for statistical power
- **Z-score normalization** — normalize features against each company's historical baseline before cross-sectional analysis
- **Topic modeling** — BERTopic on the full corpus to identify recurring themes (supply chain, hiring, macro) and track their frequency over time
- **Full transcript ingestion** — add Motley Fool transcript scraping for Q&A section analysis
- **Sector comparison** — does the hedging signal hold in tech but not in energy? Are the signals sector-specific?

---

## Data Sources

- SEC EDGAR public API (no key required)
- Yahoo Finance via yfinance
- ProsusAI/finbert via Hugging Face
- Loughran-McDonald Financial Sentiment Dictionary (lexicon basis)
