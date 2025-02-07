#!/usr/bin/env python3
"""
Streamlit App: Market-Making Portfolio Hedging with EKF-PCA
Based on tr8dr’s 2015 framework “Market-Making Portfolio & Hedging” and 
using an EKF-PCA approach (inspired by Kang et al. (2020)) for smoothing PCA betas.

This app:
  - Fetches asset price data asynchronously from Kraken using ccxt.
  - Applies fractional differencing to stationarize the series.
  - Uses rolling PCA with a fixed window of 28 to extract time-varying beta vectors.
  - Applies an EKF-PCA (an extended Kalman filter variant) to smooth these betas.
  - Optimizes hedge scaling by minimizing the determinant of the residual covariance.
  - Categorizes tokens (assets) into long, short, and the “most hedged” and displays results.
"""

import asyncio
import ccxt.async_support as ccxt
import numpy as np
import pandas as pd
import logging
import warnings
warnings.filterwarnings('ignore')

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import nest_asyncio
nest_asyncio.apply()

import streamlit as st

# Set up logging to file
logging.basicConfig(
    filename="portfolio_optimization.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ====================================================
# 1. Fractional Differencing Functions
# ====================================================
def fractional_difference_numpy(series, d, thresh=0.01):
    w = [1.0]
    k = 1
    while True:
        w_ = -w[-1] * (d - k + 1) / k
        if abs(w_) < thresh:
            break
        w.append(w_)
        k += 1
    w = np.array(w[::-1])
    len_w = len(w)
    diff_series_length = len(series) - len_w + 1
    if diff_series_length <= 0:
        return np.full(len(series), np.nan)
    shape = (diff_series_length, len_w)
    strides = (series.strides[0], series.strides[0])
    windowed = np.lib.stride_tricks.as_strided(series, shape=shape, strides=strides)
    diff_series = np.dot(windowed, w)
    nan_padding = np.full(len(series) - len(diff_series), np.nan)
    return np.concatenate((nan_padding, diff_series))

def apply_frac_diff_fast(df, d):
    frac_diff_df = pd.DataFrame(index=df.index)
    for col in df.columns:
        series = df[col].values
        if np.isnan(series).all():
            frac_diff_df[col] = np.nan
            logging.warning(f"All values are NaN for {col}.")
        else:
            non_na = ~np.isnan(series)
            frac_series = fractional_difference_numpy(series[non_na], d, thresh=0.01)
            full_series = np.full_like(series, np.nan, dtype=np.float64)
            full_series[non_na] = frac_series
            frac_diff_df[col] = full_series
    return frac_diff_df

# ====================================================
# 2. Asynchronous Data Fetching Functions
# ====================================================
async def fetch_ohlcv_with_retry(exchange, symbol, timeframe='1d', limit=90, max_retries=3, backoff_factor=1.0):
    for attempt in range(1, max_retries + 1):
        try:
            ohlcv = await exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            if df.empty:
                raise ValueError(f"No data returned for {symbol}.")
            return df['close']
        except Exception as e:
            logging.warning(f"Attempt {attempt} - Error fetching {symbol}: {e}")
            if attempt < max_retries:
                sleep_time = backoff_factor * (2 ** (attempt - 1))
                await asyncio.sleep(sleep_time)
            else:
                logging.error(f"Failed to fetch data for {symbol} after {max_retries} attempts.")
                return None

async def build_price_dataframe(exchange, symbols, timeframe='1d', limit=90):
    tasks = [fetch_ohlcv_with_retry(exchange, symbol, timeframe, limit) for symbol in symbols]
    close_prices = await asyncio.gather(*tasks)
    price_data = {}
    for symbol, close in zip(symbols, close_prices):
        if close is not None:
            price_data[symbol] = close
        else:
            logging.warning(f"Skipping {symbol} due to insufficient data.")
    price_df = pd.DataFrame(price_data)
    price_df.dropna(axis=1, inplace=True)
    return price_df

# ====================================================
# 3. Rolling PCA Function
# ====================================================
def rolling_pca(df, window=28, n_components=2):
    pca = PCA(n_components=n_components)
    betas = []
    for t in range(window, len(df)):
        window_data = df.iloc[t-window:t]
        pca.fit(window_data)
        betas.append(pca.components_.T)
    if len(betas) == 0:
        return np.array([])
    return np.array(betas)

# ====================================================
# 4. EKF-PCA Function
# ====================================================
def ekf_pca(betas, n_assets, n_components, Q_scale=1e-3, R_scale=1e-3):
    num_steps = betas.shape[0]
    d_state = n_assets * n_components

    x = betas[0].flatten()
    P = np.eye(d_state) * 1e-2
    Q = np.eye(d_state) * Q_scale
    R = np.eye(d_state) * R_scale

    b_hat = np.empty_like(betas)
    b_hat[0] = betas[0]

    for t in range(1, num_steps):
        x_pred = x
        P_pred = P + Q

        z = betas[t].flatten()
        y = z - x_pred

        try:
            S = P_pred + R
            K = P_pred @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            logging.error("EKF-PCA - Singular matrix encountered during inversion.")
            K = np.zeros_like(P_pred)
        
        x = x_pred + K @ y
        P = (np.eye(d_state) - K) @ P_pred

        b_hat[t] = x.reshape(n_assets, n_components)
    return b_hat

# ====================================================
# 5. Objective Function for Optimization
# ====================================================
def det_objective(omega, Q, B, Sigma):
    q = Q - np.dot(B, omega)
    diag_q = np.diag(q)
    residual_cov = diag_q @ Sigma @ diag_q
    return np.linalg.det(residual_cov)

# ====================================================
# 6. Main Asynchronous Function
# ====================================================
async def main():
    exchange = ccxt.kraken({'enableRateLimit': True})
    try:
        markets = await exchange.load_markets()
        logging.info("Connected to Kraken exchange successfully.")
    except Exception as e:
        logging.error(f"Error connecting to Kraken: {e}")
        return

    all_symbols = list(markets.keys())
    desired_quote_currencies = ["USD"]
    unwanted_substrings = ['WBTC', 'USDC', 'BUSD', 'TUSD', 'DAI', 'UST', 'AUD', 'GBP', 'EUR']
    filtered_symbols = [
        symbol for symbol in all_symbols
        if any(symbol.endswith(f'/{q}') for q in desired_quote_currencies)
           and not any(excl in symbol for excl in unwanted_substrings)
    ]
    logging.info(f"Symbols after filtering: {len(filtered_symbols)}")
    price_df = await build_price_dataframe(exchange, filtered_symbols, timeframe='1d', limit=90)
    await exchange.close()
    if price_df.empty:
        logging.error("Price DataFrame is empty. Exiting.")
        return

    d = 0.8
    price_df_fd = apply_frac_diff_fast(price_df, d)
    price_df_fd.dropna(inplace=True)
    if price_df_fd.empty:
        logging.error("No usable data after fractional differencing. Exiting.")
        return

    scaler = StandardScaler()
    scaled_prices = scaler.fit_transform(price_df_fd)
    scaled_price_df_local = pd.DataFrame(scaled_prices, index=price_df_fd.index, columns=price_df_fd.columns)
    logging.info("Data scaling completed.")

    betas = rolling_pca(scaled_price_df_local, window=28, n_components=2)
    if betas.size == 0:
        logging.error("No rolling PCA betas computed – insufficient data.")
        return

    n_assets = betas.shape[1]
    smoothed_betas = ekf_pca(betas, n_assets, 2, Q_scale=1e-3, R_scale=1e-3)
    B_final = smoothed_betas[-1]

    Q_t = scaled_price_df_local.iloc[-1].values
    cov_matrix = np.cov(scaled_price_df_local.T) + 1e-8 * np.eye(n_assets)

    objective = lambda omega: det_objective(omega, Q_t, B_final, cov_matrix)
    bounds = [(0.0, 1.0)] * 2
    initial_omega = np.full(2, 0.5)
    result = minimize(objective, initial_omega, method='L-BFGS-B', bounds=bounds)

    if result.success:
        optimal_omega = result.x
        residual_q = Q_t - np.dot(B_final, optimal_omega)
        res_df = pd.DataFrame({
            'Asset': scaled_price_df_local.columns,
            'Original_Position': Q_t,
            'Hedged_Position': np.dot(B_final, optimal_omega),
            'Residual_Position': residual_q
        })
        res_df['Abs_Residual'] = res_df['Residual_Position'].abs()
        logging.info("Portfolio hedging optimization completed successfully.")
        st.subheader("Optimization Results")
        st.dataframe(res_df)
    else:
        logging.error(f"Optimization failed: {result.message}")
        st.error(f"Optimization failed: {result.message}")

# ====================================================
# 7. Run the Pipeline
# ====================================================
def run_pipeline():
    asyncio.run(main())

# ====================================================
# 8. Streamlit App Layout
# ====================================================
st.title("Market-Making Portfolio & Hedging with EKF-PCA")
st.markdown("""
This app implements a portfolio hedging framework inspired by tr8dr's 2015 post *Market-Making Portfolio & Hedging*.  
It uses a rolling PCA with a fixed window size of 28 to capture time-varying factor loadings and applies EKF-PCA to smooth the PCA betas.
The optimization minimizes the determinant of the residual covariance to achieve an optimal hedge.
""")

if st.button("Run Hedging Pipeline"):
    run_pipeline()
    st.success("Hedging pipeline completed.")
