"""
Portfolio Optimisation using Modern Portfolio Theory (MPT)
==========================================================
Author: Haniyeh Bagheribonab
University of Milan - Quantitative and Computational Methods

Features:
- Efficient Frontier construction
- Sharpe Ratio maximisation
- Minimum Variance Portfolio
- Monte Carlo simulation
- Risk-Return visualisation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False


# ── Configuration ──────────────────────────────────────────────────────────────

TICKERS      = ['AAPL', 'MSFT', 'JPM', 'GS', 'AMZN', 'TSLA']
START        = '2020-01-01'
END          = '2023-12-31'
RF           = 0.04
N_SIM        = 5000
TRADING_DAYS = 252


# ── 1. Data ────────────────────────────────────────────────────────────────────

def generate_synthetic_prices(tickers, start, end, seed=42):
    """Generate realistic synthetic price data for demonstration."""
    np.random.seed(seed)
    annual_returns = {'AAPL': 0.28, 'MSFT': 0.32, 'JPM': 0.15,
                      'GS': 0.12,   'AMZN': 0.25, 'TSLA': 0.45}
    annual_vols    = {'AAPL': 0.28, 'MSFT': 0.26, 'JPM': 0.22,
                      'GS': 0.24,   'AMZN': 0.32, 'TSLA': 0.65}

    dates = pd.date_range(start, end, freq='B')
    prices = pd.DataFrame(index=dates, columns=tickers, dtype=float)

    for t in tickers:
        r = annual_returns.get(t, 0.15) / TRADING_DAYS
        v = annual_vols.get(t, 0.25) / np.sqrt(TRADING_DAYS)
        rets = np.random.normal(r, v, len(dates))
        prices[t] = 100 * np.cumprod(1 + rets)

    return prices


def load_prices(tickers, start, end):
    """Load prices from Yahoo Finance, fall back to synthetic data."""
    if YFINANCE_AVAILABLE:
        try:
            raw = yf.download(tickers, start=start, end=end,
                              auto_adjust=True, progress=False)
            prices = raw['Close'].dropna()
            if len(prices) > 100:
                print(f"  Downloaded {len(prices)} days from Yahoo Finance")
                return prices
        except Exception:
            pass

    print("  Using synthetic price data (install yfinance for real data)")
    return generate_synthetic_prices(tickers, start, end)


# ── 2. Statistics ──────────────────────────────────────────────────────────────

def compute_stats(prices):
    daily  = prices.pct_change().dropna()
    mu     = daily.mean() * TRADING_DAYS
    sigma  = daily.cov()  * TRADING_DAYS
    return daily, mu, sigma


def portfolio_performance(weights, mu, sigma):
    ret = float(np.dot(weights, mu))
    vol = float(np.sqrt(np.dot(weights.T, np.dot(sigma, weights))))
    return ret, vol


# ── 3. Objectives ──────────────────────────────────────────────────────────────

def neg_sharpe(weights, mu, sigma, rf=RF):
    ret, vol = portfolio_performance(weights, mu, sigma)
    return -(ret - rf) / vol if vol > 0 else 0.0


def min_vol(weights, mu, sigma, rf=RF):
    return portfolio_performance(weights, mu, sigma)[1]


# ── 4. Optimisation ────────────────────────────────────────────────────────────

def optimise(mu, sigma, objective):
    n = len(mu)
    res = minimize(
        objective,
        x0=np.ones(n) / n,
        args=(mu, sigma),
        method='SLSQP',
        bounds=[(0, 1)] * n,
        constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1},
        options={'ftol': 1e-9, 'maxiter': 1000}
    )
    return res.x


# ── 5. Monte Carlo ─────────────────────────────────────────────────────────────

def monte_carlo(mu, sigma, n_sim=N_SIM):
    n = len(mu)
    rows = []
    for _ in range(n_sim):
        w = np.random.dirichlet(np.ones(n))
        ret, vol = portfolio_performance(w, mu, sigma)
        rows.append({'Return': ret, 'Volatility': vol,
                     'Sharpe': (ret - RF) / vol if vol > 0 else 0})
    return pd.DataFrame(rows)


# ── 6. Efficient Frontier ─────────────────────────────────────────────────────

def efficient_frontier(mu, sigma, n_points=80):
    target_rets = np.linspace(float(mu.min()), float(mu.max()), n_points)
    vols = []
    for tr in target_rets:
        res = minimize(
            min_vol, np.ones(len(mu)) / len(mu),
            args=(mu, sigma),
            method='SLSQP',
            bounds=[(0, 1)] * len(mu),
            constraints=[
                {'type': 'eq', 'fun': lambda w: w.sum() - 1},
                {'type': 'eq', 'fun': lambda w, t=tr:
                    portfolio_performance(w, mu, sigma)[0] - t}
            ],
            options={'ftol': 1e-9, 'maxiter': 1000}
        )
        vols.append(res.fun if res.success else np.nan)
    return target_rets, np.array(vols)


# ── 7. Plot ────────────────────────────────────────────────────────────────────

def plot(mc_df, ef_ret, ef_vol,
         ms_ret, ms_vol, ms_w,
         mv_ret, mv_vol,
         tickers):

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Portfolio Optimisation — Modern Portfolio Theory',
                 fontsize=15, fontweight='bold')

    # Left: Monte Carlo + Efficient Frontier
    ax = axes[0]
    sc = ax.scatter(mc_df['Volatility'], mc_df['Return'],
                    c=mc_df['Sharpe'], cmap='viridis', alpha=0.35, s=8)
    plt.colorbar(sc, ax=ax, label='Sharpe Ratio')

    mask = ~np.isnan(ef_vol)
    ax.plot(ef_vol[mask], ef_ret[mask], 'r--', lw=2, label='Efficient Frontier')
    ax.scatter(ms_vol, ms_ret, marker='*', c='gold',  s=350, zorder=5,
               label=f'Max Sharpe  ({(ms_ret-RF)/ms_vol:.2f})')
    ax.scatter(mv_vol, mv_ret, marker='D', c='cyan',  s=120, zorder=5,
               label=f'Min Volatility ({mv_vol:.1%})')

    ax.set_xlabel('Annualised Volatility', fontsize=11)
    ax.set_ylabel('Annualised Return',     fontsize=11)
    ax.set_title('Efficient Frontier & Monte Carlo Cloud')
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    ax.grid(alpha=0.3)

    # Right: Weight bar chart
    ax2 = axes[1]
    colors = cm.tab10(np.linspace(0, 1, len(tickers)))
    bars = ax2.bar(tickers, ms_w, color=colors, edgecolor='white', linewidth=0.8)
    for bar, w in zip(bars, ms_w):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.005,
                 f'{w:.1%}', ha='center', va='bottom', fontsize=10)
    ax2.set_title('Max Sharpe Portfolio — Asset Weights')
    ax2.set_xlabel('Asset')
    ax2.set_ylabel('Weight')
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    ax2.set_ylim(0, max(ms_w) * 1.3)
    ax2.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('efficient_frontier.png', dpi=150, bbox_inches='tight')
    print("Plot saved → efficient_frontier.png")
    plt.close()


# ── 8. Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  PORTFOLIO OPTIMISATION — MPT")
    print("=" * 55)

    prices = load_prices(TICKERS, START, END)
    _, mu, sigma = compute_stats(prices)

    print("\nRunning Monte Carlo simulation...")
    mc_df = monte_carlo(mu, sigma)

    print("Optimising portfolios...")
    ms_w = optimise(mu, sigma, neg_sharpe)
    mv_w = optimise(mu, sigma, min_vol)

    ms_ret, ms_vol = portfolio_performance(ms_w, mu, sigma)
    mv_ret, mv_vol = portfolio_performance(mv_w, mu, sigma)

    print("Computing efficient frontier...")
    ef_ret, ef_vol = efficient_frontier(mu, sigma)

    # ── Print ──
    print(f"\n{'='*55}")
    print("  MAX SHARPE PORTFOLIO")
    print(f"{'='*55}")
    for t, w in sorted(zip(TICKERS, ms_w), key=lambda x: -x[1]):
        print(f"  {t:<6} {w:.2%}")
    print(f"\n  Return:     {ms_ret:.2%}")
    print(f"  Volatility: {ms_vol:.2%}")
    print(f"  Sharpe:     {(ms_ret - RF)/ms_vol:.3f}")

    print(f"\n{'='*55}")
    print("  MIN VOLATILITY PORTFOLIO")
    print(f"{'='*55}")
    for t, w in sorted(zip(TICKERS, mv_w), key=lambda x: -x[1]):
        print(f"  {t:<6} {w:.2%}")
    print(f"\n  Return:     {mv_ret:.2%}")
    print(f"  Volatility: {mv_vol:.2%}")
    print(f"  Sharpe:     {(mv_ret - RF)/mv_vol:.3f}")

    plot(mc_df, ef_ret, ef_vol,
         ms_ret, ms_vol, ms_w,
         mv_ret, mv_vol, TICKERS)


if __name__ == '__main__':
    main()
