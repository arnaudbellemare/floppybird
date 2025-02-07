#!/usr/bin/env python3
"""
Streamlit App: Market-Making Portfolio Hedging with EKF-PCA & Rolling PCA Window Analysis
Based on tr8dr’s 2015 framework “Market-Making Portfolio & Hedging” and 
using an EKF-PCA approach (inspired by Kang et al. (2020)) for smoothing PCA betas.

This app:
  - Fetches asset price data asynchronously from Kraken using ccxt.
  - Applies fractional differencing to stationarize the series.
  - Uses rolling PCA over a window to extract time‑varying beta vectors.
  - Applies an EKF-PCA (an extended Kalman filter variant) to smooth these betas.
  - Optimizes hedge scaling by minimizing the determinant of the residual covariance.
  - Categorizes tokens (assets) into long, short, and the “most hedged” and displays results.
  - Additionally, it provides a rolling PCA window analysis tool to help determine an optimal window period.
  
Author: [Your Name]
Date: [Current Date]
"""

import asyncio
import ccxt.async_support as ccxt  # asynchronous ccxt for data fetching
import numpy as np
import pandas as pd
import time
import logging
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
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
# 1. Fractional Differencing Functions with Pure NumPy
# ====================================================
def fractional_difference_numpy(series, d, thresh=0.01):
    """
    Compute fractional differencing weights and apply them to a 1D NumPy array.
    """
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
    """
    Apply fractional differencing column-wise on DataFrame.
    """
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
    """
    Asynchronously fetch OHLCV data for a symbol with retry logic.
    Returns the 'close' price series as a Pandas Series.
    """
    for attempt in range(1, max_retries + 1):
        try:
            ohlcv = await exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp','open','high','low','close','volume'])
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
    """
    Build a DataFrame of close prices for a list of symbols.
    """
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
def rolling_pca(df, window=60, n_components=2):
    """
    Compute PCA over a rolling window of the DataFrame to capture time-varying factor loadings.
    Returns an array of beta matrices of shape (num_windows, n_assets, n_components).
    """
    pca = PCA(n_components=n_components)
    betas = []
    # Loop over rolling windows: each window covers the last 'window' rows
    for t in range(window, len(df)):
        window_data = df.iloc[t-window:t]
        pca.fit(window_data)
        betas.append(pca.components_.T)  # Each beta: shape (n_assets, n_components)
    if len(betas) == 0:
        return np.array([])
    return np.array(betas)

# ====================================================
# 4. EKF-PCA Function (Inspired by Kang et al. (2020))
# ====================================================
def ekf_pca(betas, n_assets, n_components, Q_scale=1e-3, R_scale=1e-3):
    """
    Smooth the rolling PCA betas using an Extended Kalman Filter approach (EKF-PCA).
    Returns smoothed beta estimates of shape (num_windows, n_assets, n_components).
    """
    num_steps = betas.shape[0]
    d_state = n_assets * n_components

    # Initialize state vector from the first beta estimate
    x = betas[0].flatten()
    P = np.eye(d_state) * 1e-2
    Q = np.eye(d_state) * Q_scale
    R = np.eye(d_state) * R_scale

    b_hat = np.empty_like(betas)
    b_hat[0] = betas[0]

    # EKF loop (linear measurement function simplifies to a standard Kalman filter)
    for t in range(1, num_steps):
        # Prediction step (state transition is identity)
        x_pred = x
        P_pred = P + Q

        # Measurement: current beta flattened
        z = betas[t].flatten()
        y = z - x_pred

        try:
            S = P_pred + R
            K = P_pred @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            logging.error("EKF-PCA - Singular matrix encountered during inversion.")
            K = np.zeros_like(P_pred)
        
        # Update step
        x = x_pred + K @ y
        P = (np.eye(d_state) - K) @ P_pred

        b_hat[t] = x.reshape(n_assets, n_components)
    return b_hat

# ====================================================
# 5. Objective Function for Optimization
# ====================================================
def det_objective(omega, Q, B, Sigma):
    """
    Compute the determinant of the residual covariance matrix.
    """
    q = Q - np.dot(B, omega)  # Residual positions
    diag_q = np.diag(q)
    residual_cov = diag_q @ Sigma @ diag_q
    return np.linalg.det(residual_cov)

# ====================================================
# 6. Token Categorization Function
# ====================================================
def categorize_positions(res_df):
    """
    Categorize tokens into long tokens, short tokens, and identify the token with the highest absolute residual.
    """
    long_tokens = res_df[res_df["Residual_Position"] > 0].sort_values(
        by="Residual_Position", ascending=False
    ).head(25)
    short_tokens = res_df[res_df["Residual_Position"] < 0].sort_values(
        by="Residual_Position", ascending=True
    ).head(25)
    if not res_df.empty:
        most_hedged = res_df.loc[res_df["Abs_Residual"].idxmax()]
    else:
        most_hedged = None
    return long_tokens, short_tokens, most_hedged

# ====================================================
# 7. Rolling PCA Window Analysis Functions
# ====================================================
def rolling_pca_explained_variance(df, window, n_components=2):
    """
    Compute, for each rolling window of size 'window', the cumulative explained variance
    by the first 'n_components' principal components.
    Returns an array of cumulative explained variance values.
    """
    explained_variances = []
    for t in range(window, len(df) + 1):
        window_data = df.iloc[t-window:t]
        pca = PCA(n_components=n_components)
        pca.fit(window_data)
        explained_variances.append(np.sum(pca.explained_variance_ratio_))
    return np.array(explained_variances)

def rolling_pca_pc1_loadings_variance(df, window):
    """
    Compute the variance (across windows) of the first principal component loadings.
    Returns the average variance (lower means more stability).
    """
    pc1_loadings = []
    for t in range(window, len(df) + 1):
        window_data = df.iloc[t-window:t]
        window_data = window_data - window_data.mean()
        pca = PCA(n_components=1)
        pca.fit(window_data)
        pc1_loadings.append(pca.components_[0])
    pc1_loadings = np.array(pc1_loadings)  # shape: (num_windows, n_assets)
    variance_loadings = np.var(pc1_loadings, axis=0)
    return np.mean(variance_loadings)

def run_rolling_pca_analysis():
    """
    Evaluate candidate rolling window sizes using the processed market data (scaled_price_df).
    Displays average explained variance and PC1 loadings stability.
    """
    if 'scaled_price_df' not in globals():
        st.error("Market data not loaded. Please run the hedging pipeline first.")
        return
    
    candidate_windows = [20, 30, 40, 50, 60, 70, 80, 90, 100]
    avg_explained_means = []
    pc1_stabilities = []
    
    results_df = pd.DataFrame(columns=["Window Size", "Avg Explained Variance", "Avg PC1 Loadings Variance"])
    for w in candidate_windows:
        exp_var = rolling_pca_explained_variance(scaled_price_df, window=w, n_components=2)
        avg_explained = np.mean(exp_var)
        avg_explained_means.append(avg_explained)
        
        stability = rolling_pca_pc1_loadings_variance(scaled_price_df, window=w)
        pc1_stabilities.append(stability)
        
        results_df = results_df.append({"Window Size": w,
                                        "Avg Explained Variance": avg_explained,
                                        "Avg PC1 Loadings Variance": stability}, ignore_index=True)
    
    st.subheader("Rolling PCA Window Analysis Results")
    st.write(results_df)
    
    # Plot explained variance vs window size
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(candidate_windows, avg_explained_means, marker='o', linestyle='-', label="Avg Explained Variance (2 PCs)")
    ax1.set_xlabel("Rolling Window Size (days)")
    ax1.set_ylabel("Avg. Cumulative Explained Variance")
    ax1.set_title("Rolling PCA: Explained Variance vs. Window Size")
    ax1.grid(True)
    ax1.legend()
    st.pyplot(fig1)
    
    # Plot PC1 loadings variance vs window size
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.plot(candidate_windows, pc1_stabilities, marker='o', linestyle='-', color='red', label="Avg PC1 Loadings Variance")
    ax2.set_xlabel("Rolling Window Size (days)")
    ax2.set_ylabel("Avg. Variance of PC1 Loadings")
    ax2.set_title("Rolling PCA: PC1 Loadings Stability vs. Window Size")
    ax2.grid(True)
    ax2.legend()
    st.pyplot(fig2)

# ====================================================
# 8. Main Asynchronous Function (Portfolio Hedging Pipeline)
# ====================================================
global res_df, scaled_price_df

async def main():
    global res_df, scaled_price_df, Q_t, B_final, optimal_omega
    # Connect to Kraken with rate limiting enabled
    exchange = ccxt.kraken({'enableRateLimit': True})
    try:
        markets = await exchange.load_markets()
        logging.info("Connected to Kraken exchange successfully.")
    except Exception as e:
        logging.error(f"Error connecting to Kraken: {e}")
        return

    all_symbols = list(markets.keys())
    desired_quote_currencies = ["USD"]
    unwanted_substrings = [
        'WBTC', 'USDC', 'BUSD', 'TUSD', 'DAI', 'UST', 'USDS', 'USDG', 'USDQ', 'T/',
        'USD/USD', 'EUS', 'ZEX', 'ETA', 'TBTC', 'MSOL', 'WAXL', 'PAXG', 'AUD',
        'IDEX', 'FIS', 'CSM', 'GBP', 'EUR', 'POWR', 'ATLAS', 'XCN', 'BOBA'
    ]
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

    # Fractional differencing
    d = 0.8
    price_df_fd = apply_frac_diff_fast(price_df, d)
    price_df_fd.dropna(inplace=True)
    if price_df_fd.empty:
        logging.error("No usable data after fractional differencing. Exiting.")
        return

    # Scaling
    scaler = StandardScaler()
    scaled_prices = scaler.fit_transform(price_df_fd)
    global scaled_price_df
    scaled_price_df = pd.DataFrame(scaled_prices, index=price_df_fd.index, columns=price_df_fd.columns)
    logging.info("Data scaling completed.")

    # Rolling PCA: capturing time-varying factor loadings
    window_size = 60
    n_components = 2
    betas = rolling_pca(scaled_price_df, window=window_size, n_components=n_components)
    if betas.size == 0:
        logging.error("No rolling PCA betas computed – insufficient data.")
        return

    n_assets = betas.shape[1]
    # Use EKF-PCA to smooth the rolling PCA betas (inspired by Kang et al. (2020))
    smoothed_betas = ekf_pca(betas, n_assets, n_components, Q_scale=1e-3, R_scale=1e-3)
    B_final = smoothed_betas[-1]  # Use the last smoothed beta vector

    # Use last row of scaled_price_df as current portfolio positions Q_t
    Q_t = scaled_price_df.iloc[-1].values
    cov_matrix = np.cov(scaled_price_df.T) + 1e-8 * np.eye(n_assets)

    # Optimization: find hedge scaling vector omega that minimizes the determinant of the residual covariance
    objective = lambda omega: det_objective(omega, Q_t, B_final, cov_matrix)
    bounds = [(0.0, 1.0)] * n_components
    initial_omega = np.full(n_components, 0.5)
    result = minimize(objective, initial_omega, method='L-BFGS-B', bounds=bounds)

    if result.success:
        optimal_omega = result.x
        residual_q = Q_t - np.dot(B_final, optimal_omega)
        res_df = pd.DataFrame({
            'Asset': scaled_price_df.columns,
            'Original_Position': Q_t,
            'Hedged_Position': np.dot(B_final, optimal_omega),
            'Residual_Position': residual_q
        })
        res_df['Abs_Residual'] = res_df['Residual_Position'].abs()
        logging.info("Portfolio hedging optimization completed successfully.")
        # Display optimization results in Streamlit
        st.subheader("Optimization Results")
        st.dataframe(res_df)
    else:
        logging.error(f"Optimization failed: {result.message}")
        st.error(f"Optimization failed: {result.message}")
        return

# ====================================================
# 9. Run the Pipeline and Display Results with Streamlit
# ====================================================
def run_pipeline():
    # Run the asynchronous main function and wait for it to complete.
    asyncio.run(main())
    # Categorize positions if res_df is available
    try:
        long_tokens, short_tokens, most_hedged = categorize_positions(res_df)
        st.subheader("Top 25 Long Tokens")
        st.dataframe(long_tokens[['Asset', 'Residual_Position', 'Abs_Residual']])
        st.subheader("Top 25 Short Tokens")
        st.dataframe(short_tokens[['Asset', 'Residual_Position', 'Abs_Residual']])
        st.subheader("Token that Needs the Most Hedging")
        st.write(most_hedged[['Asset', 'Residual_Position', 'Abs_Residual']])
    except Exception as e:
        logging.error(f"Error during position categorization: {e}")
        st.error(f"Error during position categorization: {e}")

# ====================================================
# 10. Streamlit App Layout
# ====================================================
st.title("Market-Making Portfolio & Hedging with EKF-PCA")
st.markdown("""
This app implements a portfolio hedging framework inspired by tr8dr's 2015 post *Market-Making Portfolio & Hedging*.  
It uses a rolling PCA to capture time-varying factor loadings and applies an Extended Kalman Filter–based PCA (EKF-PCA), as discussed in Kang et al. (2020), to smooth the PCA betas.  
The optimization minimizes the determinant of the residual covariance to achieve an optimal hedge.

Additionally, you can test different rolling window sizes for the PCA using the tool below.
""")

    
if st.button("Run Hedging Pipeline"):
    run_pipeline()
    st.success("Hedging pipeline completed and results displayed.")

if st.button("Test Rolling PCA Window Sizes"):
    run_rolling_pca_analysis()
