# Portfolio Optimisation — Modern Portfolio Theory

**Author:** Haniyeh Bagheribonab  
**University of Milan** — M.Sc. Quantitative and Computational Methods

---

## Overview

This project implements **Modern Portfolio Theory (MPT)** to construct an optimal multi-asset portfolio. It identifies the Efficient Frontier, maximises the Sharpe Ratio, and stress-tests allocations using Monte Carlo simulation.

---

## What This Project Does

| Feature | Description |
|---|---|
| **Efficient Frontier** | Constructs the set of optimal risk-return portfolios |
| **Max Sharpe Portfolio** | Finds the portfolio with the highest risk-adjusted return |
| **Min Volatility Portfolio** | Finds the least risky feasible portfolio |
| **Monte Carlo Simulation** | Randomly samples 5,000+ weight combinations |
| **Visualisation** | Produces frontier plots and weight allocation charts |

---

## Key Concepts

- **Modern Portfolio Theory (MPT)** — Markowitz (1952): diversification reduces risk without sacrificing return
- **Sharpe Ratio** — measures return per unit of risk: `(Return − Risk-free Rate) / Volatility`
- **Covariance Matrix** — captures how assets move together; drives diversification benefits
- **Monte Carlo Simulation** — explores the full portfolio weight space stochastically

---

## Tech Stack

```
Python 3.10+
numpy        — matrix operations, weight sampling
pandas       — return calculations, data handling
scipy        — portfolio optimisation (SLSQP)
matplotlib   — visualisation
yfinance     — market data download
```

---

## Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/portfolio-optimisation.git
cd portfolio-optimisation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python portfolio.py
```

---

## Configuration

Edit the top of `portfolio.py` to change assets, date range, or simulation size:

```python
TICKERS = ['AAPL', 'MSFT', 'JPM', 'GS', 'AMZN', 'TSLA']
START   = '2020-01-01'
END     = '2023-12-31'
RF      = 0.04      # Risk-free rate
N_SIM   = 5000      # Monte Carlo simulations
```

---

## Output

```
=======================================================
  MAX SHARPE PORTFOLIO
=======================================================
  AAPL   18.4%
  MSFT   31.2%
  JPM     5.1%
  GS      0.0%
  AMZN   22.7%
  TSLA   22.6%

  Return:     28.4%
  Volatility: 23.1%
  Sharpe:     1.056
```

Saved plot: `efficient_frontier.png`

---

## References

- Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance.
- Sharpe, W. F. (1966). *Mutual Fund Performance*. Journal of Business.
