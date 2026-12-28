# TradeX – AI-Assisted Quantitative Trading Platform

**An end-to-end quantitative cryptocurrency research and trading platform integrating market data engineering, machine learning, deep learning, strategy optimization, historical backtesting, and AI-assisted analysis.**

TradeX is a modular Python-based quantitative trading system designed to process cryptocurrency futures market data, develop and evaluate trading strategies, analyze market sentiment, and support data-driven trading decisions.

The platform combines a Python quantitative trading engine, a FastAPI backend, and a React-based frontend to provide an integrated environment for market research, model evaluation, strategy development, and historical performance analysis.

## Project Repositories

TradeX is organized into three interconnected repositories:

| Component | Purpose | Repository |
|---|---|---|
| Core Engine | Python trading logic, data processing, quantitative research and model pipelines | [TradeX](https://github.com/MY-Raza/TradeX) |
| Backend | FastAPI services, REST APIs, database integration and AI orchestration | [TradeX_Backend](https://github.com/MY-Raza/TradeX_Backend) |
| Frontend | Interactive web dashboard and data visualization | [TradeX_Frontend](https://github.com/MY-Raza/TradeX_Frontend) |

**Live Dashboard:** [TradeX Web Application](https://tradex-rho-seven.vercel.app/)

## Core Capabilities

### 1. Multi-Exchange Market Data Engineering

- Integrates cryptocurrency market data from Binance Futures, Bybit Futures, Kraken Futures, and MetaTrader 5.
- Collects historical OHLCV market data.
- Processes, cleans, and aligns market datasets.
- Stores historical market data in PostgreSQL and TimescaleDB.
- Supports multiple cryptocurrency symbols and timeframes.

### 2. Feature Engineering & Technical Analysis

- Calculates technical indicators using TA-Lib.
- Supports indicators such as RSI, MACD, ATR, EMA, and Bollinger Bands.
- Processes market features for machine learning and deep learning pipelines.
- Integrates technical indicators and candlestick patterns into strategy generation.

### 3. Machine Learning & Deep Learning

The platform incorporates different modeling approaches for financial time-series analysis.

**Machine Learning**
- Random Forest
- XGBoost

**Deep Learning**
- LSTM
- GRU
- Temporal Convolutional Networks (TCN)
- Transformer-based models
- Temporal Fusion Transformer (TFT)

**Time-Series Forecasting**
- ARIMA
- N-BEATS
- Other forecasting models through the Darts framework.

### 4. Hyperparameter Optimization

- Uses Optuna for hyperparameter optimization.
- Evaluates model configurations using trading-oriented performance metrics.
- Supports PnL-driven model evaluation rather than relying exclusively on classification accuracy.
- Compares strategy and model performance across backtesting results.

### 5. Reddit Sentiment Analysis

- Collects cryptocurrency-related Reddit posts and comments.
- Uses FinBERT for financial sentiment classification.
- Categorizes sentiment into positive, neutral, and negative classes.
- Applies text processing and deduplication.
- Aggregates sentiment into hourly features.
- Aligns sentiment information with historical market data.

### 6. Strategy Generation & Signal Processing

- Generates trading strategies using technical indicators and candlestick patterns.
- Combines indicator-based and model-driven signals.
- Supports ensemble-based signal evaluation.
- Evaluates strategy configurations using historical market data.
- Supports configurable take-profit and stop-loss parameters.

### 7. Historical Backtesting & Risk Analysis

- Simulates trading strategies using historical OHLCV data.
- Evaluates multi-timeframe strategies.
- Generates individual trade records and performance summaries.
- Measures trading performance using:
  - Net PnL
  - Win rate
  - Profit factor
  - Sharpe ratio
  - Sortino ratio
  - Maximum drawdown
  - Total trades
- Supports risk-aware strategy comparison and optimization.

### 8. AI-Assisted Trading Research

The integrated AI assistant uses an LLM-powered tool-calling architecture to interact with backend services.

Capabilities include:

- Natural-language interaction with trading data.
- Retrieval of strategy and model information.
- Market and sentiment research.
- Strategy generation workflows.
- Historical backtesting orchestration.
- Comparison of trading strategies and performance results.

## System Architecture

TradeX is divided into three major application layers.

```text
                   USER
                    |
                    v
          +--------------------+
          |   TradeX Frontend  |
          |    React / Vite    |
          +--------------------+
                    |
                 REST API
                    |
                    v
          +--------------------+
          |   TradeX Backend   |
          |      FastAPI       |
          +--------------------+
                    |
          +---------+----------+
          |                    |
          v                    v
  +---------------+    +----------------+
  | Core TradeX   |    | PostgreSQL /   |
  | Python Engine |    | TimescaleDB    |
  +---------------+    +----------------+
          |
  +-------+---------+----------------+
  |                 |                |
  v                 v                v
Data Processing  ML/DL Models    Strategy Engine
  |                 |                |
  +-----------------+----------------+
                    |
                    v
             Backtesting Engine
                    |
                    v
            Performance Analytics
```

## End-to-End Research Pipeline

```text
Historical Market Data + Reddit Data
                 |
                 v
       Data Collection & Storage
                 |
                 v
       Data Cleaning & Processing
                 |
                 v
          Feature Engineering
                 |
                 v
      Technical & Sentiment Features
                 |
                 v
        ML/DL Model Development
                 |
                 v
        Hyperparameter Optimization
                 |
                 v
          Trading Signal Generation
                 |
                 v
           Historical Backtesting
                 |
                 v
       Risk & Performance Evaluation
                 |
                 v
       Results Through FastAPI APIs
                 |
                 v
          TradeX Frontend
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Technical Analysis | TA-Lib |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Time-Series Forecasting | Darts |
| Hyperparameter Optimization | Optuna |
| NLP & Sentiment Analysis | FinBERT, Hugging Face Transformers |
| Database | PostgreSQL, TimescaleDB |
| ORM & Database Integration | SQLAlchemy |
| Backend Framework | FastAPI |
| Frontend | React, Vite |
| API Integration | REST APIs |
| AI Integration | Groq API, LLM Tool Calling |
| Development & Deployment | Git, Docker, Railway, Vercel |

## Repository Structure

The complete project is maintained across separate repositories.

```text
TradeX Ecosystem
│
├── TradeX
│   └── Core Python quantitative trading engine
│
├── TradeX_Backend
│   ├── FastAPI application
│   ├── API routers
│   ├── Database integration
│   ├── Business logic and services
│   └── AI assistant integration
│
└── TradeX_Frontend
    ├── React application
    ├── Dashboard
    ├── Strategy management
    ├── Model analytics
    ├── Backtesting interface
    ├── Market data visualization
    └── Sentiment analysis interface
```

## Installation & Setup

### Prerequisites

- Python 3.11+
- PostgreSQL
- Git
- Node.js and npm (for the frontend)
- Required exchange/API credentials for applicable integrations

### 1. Clone the Core Repository

```bash
git clone https://github.com/MY-Raza/TradeX.git

cd TradeX
```

### 2. Create a Python Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Install the core package in editable mode:

```bash
pip install -e .
```

### 4. Configure the Backend

Follow the backend repository documentation to configure PostgreSQL, environment variables, and API services.

[TradeX Backend Setup Guide](https://github.com/MY-Raza/TradeX_Backend)

### 5. Configure the Frontend

Follow the frontend repository documentation to install dependencies, configure the API URL, and run the dashboard.

[TradeX Frontend Setup Guide](https://github.com/MY-Raza/TradeX_Frontend)

## Demo Trading & Research Scope

TradeX supports quantitative research, historical backtesting, and exchange demo/testnet workflows.

Its purpose is to develop, evaluate, and analyze trading strategies using historical and market data.

Demo/testnet execution should be distinguished from production live trading. Backtesting results and model predictions do not guarantee future performance or profitability.

## Key Engineering Highlights

- Modular Python architecture for quantitative trading workflows.
- Integration of multiple cryptocurrency market data providers.
- Database-driven historical market data management.
- ML/DL pipelines for financial time-series analysis.
- Hyperparameter optimization using Optuna.
- Financial sentiment analysis using FinBERT.
- Strategy evaluation using PnL and risk-adjusted metrics.
- FastAPI-based backend services.
- React-based interactive dashboard.
- AI-assisted research and workflow orchestration.

## Future Development

Potential areas of continued development include:

- Advanced portfolio optimization.
- More sophisticated risk management.
- Expanded model comparison and evaluation.
- Real-time market data streaming.
- Enhanced AI-assisted research workflows.
- Additional exchange integrations.

## Author

**Muhammad Yasir Raza Attari**

- GitHub: [MY-Raza](https://github.com/MY-Raza)
- Main Repository: [TradeX](https://github.com/MY-Raza/TradeX)
- Backend: [TradeX_Backend](https://github.com/MY-Raza/TradeX_Backend)
- Frontend: [TradeX_Frontend](https://github.com/MY-Raza/TradeX_Frontend)

---

**TradeX — Quantitative Research, Intelligent Strategy Development, and AI-Assisted Market Analysis.**
