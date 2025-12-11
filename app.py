


# # app.py (updated: bigger stats column, cleaner combined plot, auto model selection)
# import streamlit as st
# import pandas as pd
# import plotly.express as px
# from sklearn.model_selection import train_test_split
# from datetime import timedelta

# import model  # local module; make sure model.py is in same folder

# st.set_page_config(page_title="Stock Trend Predictor — Improved UI", layout="wide")
# st.title("Stock Trend Predictor — Improved UI")
# st.write("A cleaner beginner-friendly UI that calls `model.py` for data and ML logic.")

# # ---------------------------
# # Sidebar controls
# # ---------------------------
# with st.sidebar:
#     st.header("Controls")
#     symbol = st.text_input("Stock symbol (e.g. AAPL, INFY.NS)", value="AAPL")
#     date_range_days = st.selectbox(
#         "Chart range",
#         options=[90, 180, 365, 365*2, 365*5],
#         index=4,
#         format_func=lambda x: f"Last {x} days" if x < 365*2 else ("Last 2 years" if x == 365*2 else "Last 5 years")
#     )
#     predict_days = st.selectbox("Predict horizon (business days)", [5, 7, 14, 21, 30], index=1)
#     model_to_train = st.selectbox("Which model(s) to train", ["Both (LR + RF)", "LinearRegression only", "RandomForest only"], index=0)
#     save_model_chk = st.checkbox("Save RandomForest after training (joblib)", value=False)
#     show_raw = st.checkbox("Show raw historical table after fetch", value=False)

#     st.markdown("---")
#     st.markdown("Flow: 1) Fetch data → 2) Train models → 3) Predict future")
#     st.markdown("Use NSE tickers with `.NS` (e.g. `INFY.NS`) for Indian stocks.")

# # Buttons (placed in main UI for visibility)
# col1, col2, col3 = st.columns([1, 1, 1])
# run_fetch = col1.button("Fetch Data")
# run_train = col2.button("Train Models")
# run_predict = col3.button("Predict Future")

# # ---------------------------
# # Session state initialization
# # ---------------------------
# if 'df' not in st.session_state:
#     st.session_state['df'] = None
# if 'df_feats' not in st.session_state:
#     st.session_state['df_feats'] = None
# if 'trained_models' not in st.session_state:
#     st.session_state['trained_models'] = {}
# if 'metrics' not in st.session_state:
#     st.session_state['metrics'] = {}

# # ---------------------------
# # Fetch data
# # ---------------------------
# if run_fetch:
#     st.info(f"Fetching data for {symbol} ...")
#     df = model.fetch_data(symbol.strip().upper())
#     if df.empty:
#         st.session_state['df'] = None
#         st.error("No data found. Check symbol and try again (e.g. AAPL or INFY.NS).")
#     else:
#         st.session_state['df'] = df
#         st.session_state['df_feats'] = None
#         st.session_state['trained_models'] = {}
#         st.session_state['metrics'] = {}
#         st.success(f"Fetched {len(df)} rows for {symbol.upper()} (last date: {df.index[-1].date()})")

# # ---------------------------
# # Display fetched data + chart
# # ---------------------------
# if st.session_state['df'] is not None:
#     df_all = st.session_state['df'].reset_index().rename(columns={'index': 'Date'})
#     df_all['Date'] = pd.to_datetime(df_all['Date'])

#     # Chart range
#     last_date = df_all['Date'].max()
#     start_date = last_date - pd.Timedelta(days=int(date_range_days))
#     df_plot = df_all[df_all['Date'] >= start_date].copy()

#     fig = px.line(df_plot, x='Date', y='Close', title=f"{symbol.upper()} — Close Price")
#     fig.update_traces(mode="lines", hovertemplate="Date: %{x|%Y-%m-%d}<br>Price: %{y:.2f}")
#     fig.update_layout(hovermode="x unified", xaxis_title="Date", yaxis_title="Close Price")
#     st.plotly_chart(fig, use_container_width=True)

#     # Larger stats column: make stats area wider
#     col_left, col_stats = st.columns([1, 1.6])
#     with col_left:
#         if show_raw:
#             st.write("### Raw data (head)")
#             st.dataframe(df_all.head(20))
#     with col_stats:
#         st.write("### Stats (Close)")
#         st.write(df_all['Close'].describe().to_frame().T)
#         csv_hist = df_all.to_csv(index=False).encode('utf-8')
#         st.download_button("Download historical CSV", csv_hist, file_name=f"{symbol.upper()}_history.csv", mime="text/csv")

# # ---------------------------
# # Training
# # ---------------------------
# if run_train:
#     if st.session_state['df'] is None:
#         st.warning("Fetch data first.")
#     else:
#         st.info("Preparing features and training model(s)...")
#         df_feats = model.add_features(st.session_state['df'])
#         X, y = model.prepare_X_y(df_feats)
#         # chronological split
#         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

#         # Train both models to be able to compare RMSEs regardless of selection
#         lr_model, rf_model = model.train_models(X_train, y_train)

#         lr_rmse, lr_preds = model.evaluate_model(lr_model, X_test, y_test)
#         rf_rmse, rf_preds = model.evaluate_model(rf_model, X_test, y_test)

#         trained = {}
#         metrics = {}
#         trained['LinearRegression'] = lr_model
#         trained['RandomForest'] = rf_model
#         metrics['LinearRegression_RMSE'] = float(lr_rmse)
#         metrics['RandomForest_RMSE'] = float(rf_rmse)

#         # Save session state
#         st.session_state['df_feats'] = df_feats
#         st.session_state['trained_models'] = trained
#         st.session_state['metrics'] = metrics

#         st.success("Training finished.")
#         st.write("### Metrics (RMSE on test set)")
#         st.write(metrics)

#         # small comparison preview
#         comp = pd.DataFrame({
#             'Actual': y_test,
#             'LR_Pred': lr_preds,
#             'RF_Pred': rf_preds
#         })
#         st.write("### Sample comparison (test set tail)")
#         st.dataframe(comp.tail(10))

#         if save_model_chk:
#             fname = f"{symbol.upper()}_rf_model.joblib"
#             model.save_model(rf_model, fname)
#             st.success(f"Saved RandomForest model to {fname}")

# # ---------------------------
# # Predict (auto-select best model by RMSE)
# # ---------------------------
# if run_predict:
#     if st.session_state['df'] is None:
#         st.warning("Fetch data first.")
#     elif not st.session_state['trained_models']:
#         st.warning("Train models first.")
#     else:
#         metrics = st.session_state.get('metrics', {})
#         trained = st.session_state.get('trained_models', {})

#         # Auto-pick model: choose model with lower RMSE; prefer RF if equal
#         pick = None
#         if 'LinearRegression_RMSE' in metrics and 'RandomForest_RMSE' in metrics:
#             if metrics['RandomForest_RMSE'] <= metrics['LinearRegression_RMSE']:
#                 pick = 'RandomForest'
#             else:
#                 pick = 'LinearRegression'
#         elif 'RandomForest' in trained:
#             pick = 'RandomForest'
#         elif 'LinearRegression' in trained:
#             pick = 'LinearRegression'

#         chosen_model = trained.get(pick)
#         st.info(f"Automatically selected model: {pick} (lower RMSE) for prediction")

#         df_feats_local = model.add_features(st.session_state['df'])
#         last_window = df_feats_local.tail(60)[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
#         future_df = model.predict_future_iterative(chosen_model, last_window, days=predict_days)

#         if future_df.empty:
#             st.error("Prediction failed or insufficient window data.")
#         else:
#             st.success("Prediction done.")
#             out_df = future_df.reset_index().rename(columns={'index': 'Date'})
#             st.write("### Predicted values")
#             st.dataframe(out_df)
#             csv_pred = out_df.to_csv(index=False).encode('utf-8')
#             st.download_button("Download predictions CSV", csv_pred, file_name=f"{symbol.upper()}_predictions.csv", mime="text/csv")

#             # Combined plot: use recent 180 days for clarity + predictions
#             hist = st.session_state['df']['Close'].reset_index().rename(columns={'index': 'Date'})
#             hist['Date'] = pd.to_datetime(hist['Date'])
#             recent_start = hist['Date'].max() - pd.Timedelta(days=180)
#             hist_recent = hist[hist['Date'] >= recent_start].copy()

#             pred_plot = out_df.copy()
#             pred_plot['Date'] = pd.to_datetime(pred_plot['Date'])

#             combined = pd.concat([
#                 hist_recent[['Date', 'Close']].rename(columns={'Close': 'Price'}),
#                 pred_plot.rename(columns={'PredictedClose': 'Price'})
#             ], ignore_index=True, sort=False)
#             combined['Type'] = ['Actual'] * len(hist_recent) + ['Predicted'] * len(pred_plot)

#             fig2 = px.line(combined, x='Date', y='Price', color='Type', title=f"{symbol.upper()} — Recent History + Predictions")
#             # style traces: Actual = solid line (no markers), Predicted = lines + markers
#             for trace in fig2.data:
#                 if trace.name == 'Actual':
#                     trace.mode = 'lines'
#                     trace.line.width = 2.5
#                     trace.marker.size = 0
#                     trace.opacity = 0.9
#                 elif trace.name == 'Predicted':
#                     trace.mode = 'lines+markers'
#                     trace.marker.size = 7
#                     trace.line.width = 1.6
#                     trace.marker.symbol = 'circle'
#             fig2.update_traces(hovertemplate="Date: %{x|%Y-%m-%d}<br>Price: %{y:.2f}")
#             fig2.update_layout(hovermode="x unified", xaxis_title="Date", yaxis_title="Price")
#             st.plotly_chart(fig2, use_container_width=True)

# # ---------------------------
# # (removed notes/footer as requested)
# # ---------------------------


# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

import model  # make sure model.py is in same folder

st.set_page_config(page_title="Stock Trend Predictor — TA & Candles", layout="wide")
st.title("Stock Trend Predictor — Candlesticks & Technical Indicators")
st.write("Now with candlestick charts and technical indicators. Training will use technical features when available.")

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    symbol = st.text_input("Stock symbol (e.g. AAPL, INFY.NS)", value="AAPL")
    chart_days = st.selectbox("Chart range", [90, 180, 365, 365*2, 365*5], index=1,
                              format_func=lambda x: f"Last {x} days" if x < 365*2 else ("Last 2 years" if x == 365*2 else "Last 5 years"))
    predict_days = st.selectbox("Predict horizon (business days)", [5, 7, 14, 21, 30], index=1)
    show_sma = st.checkbox("Show SMA20", value=True)
    show_ema = st.checkbox("Show EMA12", value=False)
    show_bbands = st.checkbox("Show Bollinger Bands", value=False)
    show_rsi = st.checkbox("Show RSI (below chart)", value=False)
    save_model_chk = st.checkbox("Save RandomForest after training", value=False)

# Buttons
col1, col2, col3 = st.columns([1,1,1])
run_fetch = col1.button("Fetch Data")
run_train = col2.button("Train Models")
run_predict = col3.button("Predict Future")

# session_state init
if 'df' not in st.session_state:
    st.session_state['df'] = None
if 'df_feats' not in st.session_state:
    st.session_state['df_feats'] = None
if 'trained_models' not in st.session_state:
    st.session_state['trained_models'] = {}
if 'metrics' not in st.session_state:
    st.session_state['metrics'] = {}

# Fetch
if run_fetch:
    st.info(f"Fetching data for {symbol} ...")
    df = model.fetch_data(symbol.strip().upper())
    if df.empty:
        st.session_state['df'] = None
        st.error("No data found. Try AAPL or INFY.NS.")
    else:
        # add technicals for display
        df_ta = model.add_technical_indicators(df)
        st.session_state['df'] = df_ta
        st.session_state['df_feats'] = None
        st.session_state['trained_models'] = {}
        st.session_state['metrics'] = {}
        st.success(f"Fetched {len(df)} rows for {symbol.upper()} (last date: {df.index[-1].date()})")

# Show candlestick + indicators
if st.session_state['df'] is not None:
    df_all = st.session_state['df'].reset_index().rename(columns={'index': 'Date'})
    df_all['Date'] = pd.to_datetime(df_all['Date'])
    last = df_all['Date'].max()
    start = last - pd.Timedelta(days=int(chart_days))
    df_plot = df_all[df_all['Date'] >= start].copy()

    # Candlestick figure
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df_plot['Date'],
        open=df_plot['Open'],
        high=df_plot['High'],
        low=df_plot['Low'],
        close=df_plot['Close'],
        name='Candles',
        increasing_line_color='green',
        decreasing_line_color='red',
        showlegend=False
    ))

    if show_sma and 'SMA20' in df_plot.columns:
        fig.add_trace(go.Scatter(x=df_plot['Date'], y=df_plot['SMA20'], mode='lines', name='SMA20', line=dict(width=1)))
    if show_ema and 'EMA12' in df_plot.columns:
        fig.add_trace(go.Scatter(x=df_plot['Date'], y=df_plot['EMA12'], mode='lines', name='EMA12', line=dict(width=1, dash='dot')))
    if show_bbands and 'BB_upper' in df_plot.columns and 'BB_lower' in df_plot.columns:
        fig.add_trace(go.Scatter(x=df_plot['Date'], y=df_plot['BB_upper'], mode='lines', name='BB_upper', line=dict(width=1), opacity=0.5))
        fig.add_trace(go.Scatter(x=df_plot['Date'], y=df_plot['BB_lower'], mode='lines', name='BB_lower', line=dict(width=1), opacity=0.5))

    fig.update_layout(title=f"{symbol.upper()} Candlestick", xaxis_title="Date", yaxis_title="Price", hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)

    # RSI plot (optional)
    if show_rsi and 'RSI14' in df_plot.columns:
        rfig = px.line(df_plot, x='Date', y='RSI14', title="RSI (14)")
        rfig.update_layout(yaxis=dict(range=[0,100]))
        st.plotly_chart(rfig, use_container_width=True)

    # Stats & download
    col_left, col_stats = st.columns([1, 1.6])
    with col_left:
        st.write("### Raw data (last 5 rows) — simplified")
    
        minimal_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        df_minimal = df_all[minimal_cols].tail(5)

    st.dataframe(df_minimal)
    with col_stats:
        st.write("### Stats (Close)")
        st.write(df_all['Close'].describe().to_frame().T)
        st.download_button("Download historical CSV", df_all.to_csv(index=False).encode('utf-8'),
                           file_name=f"{symbol.upper()}_history.csv", mime="text/csv")

# Training (use technical features if available)
if run_train:
    if st.session_state['df'] is None:
        st.warning("Fetch data first.")
    else:
        st.info("Preparing features (with technical indicators) and training models...")
        # add basic features (MA10, MA20, Return, Target)
        df_feats = model.add_features(st.session_state['df'])
        # also technical indicators already present from fetch
        # prepare X,y using technical features
        X, y = model.prepare_X_y_tech(df_feats)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        lr_model, rf_model = model.train_models(X_train, y_train)

        lr_rmse, lr_preds = model.evaluate_model(lr_model, X_test, y_test)
        rf_rmse, rf_preds = model.evaluate_model(rf_model, X_test, y_test)

        trained = {'LinearRegression': lr_model, 'RandomForest': rf_model}
        metrics = {'LinearRegression_RMSE': float(lr_rmse), 'RandomForest_RMSE': float(rf_rmse)}

        st.session_state['df_feats'] = df_feats
        st.session_state['trained_models'] = trained
        st.session_state['metrics'] = metrics

        st.success("Training finished.")
        st.write("### Metrics (RMSE on test set)")
        st.write(metrics)

        comp = pd.DataFrame({'Actual': y_test, 'LR_Pred': lr_preds, 'RF_Pred': rf_preds})
        st.write("### Sample comparison (test set tail)")
        st.dataframe(comp.tail(10))

        if save_model_chk:
            model.save_model(rf_model, f"{symbol.upper()}_rf_model.joblib")
            st.success("Saved RandomForest model.")

# Predict (auto model selection by RMSE)
if run_predict:
    if st.session_state['df'] is None:
        st.warning("Fetch data first.")
    elif not st.session_state['trained_models']:
        st.warning("Train models first.")
    else:
        metrics = st.session_state.get('metrics', {})
        trained = st.session_state.get('trained_models', {})

        # auto-pick by RMSE (prefer RF if tie)
        pick = None
        if 'RandomForest_RMSE' in metrics and 'LinearRegression_RMSE' in metrics:
            pick = 'RandomForest' if metrics['RandomForest_RMSE'] <= metrics['LinearRegression_RMSE'] else 'LinearRegression'
        elif 'RandomForest' in trained:
            pick = 'RandomForest'
        else:
            pick = 'LinearRegression'

        chosen = trained.get(pick)
        st.info(f"Using model: {pick} for prediction")

        df_feats = st.session_state['df_feats'] if st.session_state['df_feats'] is not None else model.add_features(st.session_state['df'])
        last_window = df_feats.tail(60)[['Open','High','Low','Close','Volume']].copy()
        future_df = model.predict_future_iterative(chosen, last_window, days=predict_days)

        if future_df.empty:
            st.error("Prediction failed.")
        else:
            out = future_df.reset_index().rename(columns={'index':'Date'})
            st.write("### Predicted values")
            st.dataframe(out)
            st.download_button("Download predictions CSV", out.to_csv(index=False).encode('utf-8'),
                               file_name=f"{symbol.upper()}_predictions.csv", mime="text/csv")

            # Combined chart: recent 180 days + predictions
            hist = st.session_state['df']['Close'].reset_index().rename(columns={'index':'Date'})
            hist['Date'] = pd.to_datetime(hist['Date'])
            recent = hist[hist['Date'] >= (hist['Date'].max() - pd.Timedelta(days=180))].copy()
            pred_plot = out.copy()
            pred_plot['Date'] = pd.to_datetime(pred_plot['Date'])

            combined = pd.concat([recent[['Date','Close']].rename(columns={'Close':'Price'}), pred_plot.rename(columns={'PredictedClose':'Price'})],
                                 ignore_index=True, sort=False)
            combined['Type'] = ['Actual'] * len(recent) + ['Predicted'] * len(pred_plot)

            fig2 = px.line(combined, x='Date', y='Price', color='Type', title=f"{symbol.upper()} — Recent History + Predictions")
            for trace in fig2.data:
                if trace.name == 'Actual':
                    trace.mode = 'lines'
                    trace.line.width = 2.5
                    trace.marker.size = 0
                else:
                    trace.mode = 'lines+markers'
                    trace.marker.size = 7
            fig2.update_layout(hovermode='x unified', xaxis_title='Date', yaxis_title='Price')
            st.plotly_chart(fig2, use_container_width=True)

# end
