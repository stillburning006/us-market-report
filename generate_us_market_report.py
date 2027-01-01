#!/usr/bin/env python3
"""
Weekly US Equities Market Report Generator
Scans US stocks (Market Cap >= $1,000M) in US Screen for PowerQuery_2027-01-01.csv
using live daily OHLCV data via yfinance.

Outputs:
- index.html (dark-themed interactive/printable report)
- US_MARKET_REPORT.pdf (optional, if weasyprint is installed)
"""

import os
import sys
import json
import html as html_mod
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CSV_PATH = "US Screen for PowerQuery_2027-01-01.csv"
OUTPUT_HTML = "index.html"
OUTPUT_PDF = "US_MARKET_REPORT.pdf"

# Universe filter: US stocks with Market Cap >= $1,000M ($1B)
# Change to 300 or 500 if you want smaller caps included
MIN_MARKET_CAP_M = 1000

# Minimum stocks in an Industry to be ranked
MIN_GROUP_STOCKS_LEADER = 6
MIN_GROUP_STOCKS_SHOW = 4

# US Index tickers on Yahoo Finance
INDICES = {
    "S&P 500": "^GSPC",
    "Nasdaq 100": "^NDX",
    "Russell 2000": "^RUT",
    "S&P 400 MidCap": "^MID",
}


# ==============================================================================
# 1. LOAD DATABASE
# ==============================================================================
def load_database(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["Market Cap ($M)"] = pd.to_numeric(df["Market capitalization"], errors="coerce") / 1e6
    df = df.dropna(subset=["Symbol", "Industry", "Market Cap ($M)"]).copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Industry"] = df["Industry"].astype(str).str.strip()
    df["Exchange"] = df["Exchange"].fillna("NASDAQ").astype(str).str.strip().str.upper()
    df["Description"] = df["Description"].fillna(df["Symbol"]).astype(str).str.strip()
    df = df.drop_duplicates(subset=["Symbol"]).copy()

    if MIN_MARKET_CAP_M:
        df = df[df["Market Cap ($M)"] >= MIN_MARKET_CAP_M].copy()

    # Yahoo Finance uses '-' instead of '.' for share classes (e.g., BRK.B -> BRK-B)
    df["YF_Ticker"] = df["Symbol"].str.replace(".", "-", regex=False)
    df["TV_Symbol"] = df["Exchange"] + ":" + df["Symbol"]
    return df.reset_index(drop=True)


# ==============================================================================
# 2. FETCH OHLCV DATA (Batched for US universe reliability)
# ==============================================================================
def fetch_ohlcv(tickers: list, period: str = "15mo", batch_size: int = 200):
    print(f"Downloading daily Close, High & Volume for {len(tickers)} tickers...")
    all_closes, all_highs, all_volumes = [], [], []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        print(f"  Batch {i // batch_size + 1}/{(len(tickers) - 1) // batch_size + 1} ({len(batch)} tickers)...")
        data = yf.download(
            batch,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            c = data["Close"]
            h = data["High"]
            v = data["Volume"]
        else:
            c = data[["Close"]].copy()
            c.columns = batch
            h = data[["High"]].copy()
            h.columns = batch
            v = data[["Volume"]].copy()
            v.columns = batch

        all_closes.append(c)
        all_highs.append(h)
        all_volumes.append(v)

    closes = pd.concat(all_closes, axis=1)
    closes = closes.loc[:, ~closes.columns.duplicated()].dropna(axis=1, how="all").ffill(limit=2)
    highs = pd.concat(all_highs, axis=1)
    highs = highs.loc[:, ~highs.columns.duplicated()].reindex(columns=closes.columns).ffill(limit=2)
    volumes = pd.concat(all_volumes, axis=1)
    volumes = volumes.loc[:, ~volumes.columns.duplicated()].reindex(columns=closes.columns).fillna(0)
    return closes, highs, volumes


# ==============================================================================
# 3. ANALYTICS ENGINE
# ==============================================================================
def compute_index_metrics(idx_closes: pd.DataFrame, stock_closes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, ticker in INDICES.items():
        if ticker in idx_closes.columns and idx_closes[ticker].dropna().shape[0] >= 25:
            s = idx_closes[ticker].dropna()
        else:
            s = (stock_closes / stock_closes.iloc[0]).mean(axis=1) * 5000
        dma20 = s.rolling(20).mean()
        close = s.iloc[-1]
        d20 = dma20.iloc[-1]
        gap = (close / d20 - 1) * 100
        week_ret = (close / s.iloc[-6] - 1) * 100 if len(s) >= 6 else 0.0

        above = s > dma20
        last_state = above.iloc[-1]
        streak = 0
        for val in reversed(above.values):
            if val == last_state:
                streak += 1
            else:
                break
        streak_str = f"{streak} {'above' if last_state else 'below'}"

        rows.append({
            "Index": name,
            "Close": close,
            "DMA20": d20,
            "Gap": gap,
            "Streak": streak_str,
            "Week": week_ret,
        })
    return pd.DataFrame(rows)


def compute_breadth(closes: pd.DataFrame):
    dma20 = closes.rolling(20).mean()
    dma50 = closes.rolling(50).mean()
    dma200 = closes.rolling(200).mean()

    above20 = (closes > dma20).mean(axis=1) * 100
    above50 = (closes > dma50).mean(axis=1) * 100
    above200 = (closes > dma200).mean(axis=1) * 100

    high_52w = closes.rolling(252, min_periods=100).max()
    low_52w = closes.rolling(252, min_periods=100).min()
    near_high = int((closes.iloc[-1] >= high_52w.iloc[-1] * 0.95).sum())
    near_low = int((closes.iloc[-1] <= low_52w.iloc[-1] * 1.10).sum())

    daily_ret = closes.pct_change()
    last_10_above20 = above20.iloc[-10:]
    last_5_dates = closes.index[-5:]
    daily_rows = []
    for dt in last_5_dates:
        r = daily_ret.loc[dt]
        daily_rows.append({
            "Date": dt.strftime("%a %d %b"),
            "Rose": int((r > 0).sum()),
            "Fell": int((r < 0).sum()),
            "Above20": round(above20.loc[dt]),
        })

    wk_ret = closes.iloc[-1] / closes.iloc[-6] - 1
    return {
        "total_stocks": int(closes.iloc[-1].notna().sum()),
        "above20_now": round(above20.iloc[-1]),
        "above20_prev_wk": round(above20.iloc[-6]),
        "above50_now": round(above50.iloc[-1]),
        "above200_now": round(above200.iloc[-1]),
        "near_high": near_high,
        "near_low": near_low,
        "last_10_above20": last_10_above20,
        "daily_table": daily_rows,
        "wk_rose": int((wk_ret > 0).sum()),
        "wk_fell": int((wk_ret < 0).sum()),
        "wk_median": float(wk_ret.median() * 100),
    }


def compute_groups_and_themes(df: pd.DataFrame, closes: pd.DataFrame, highs: pd.DataFrame, volumes: pd.DataFrame):
    dma20 = closes.rolling(20).mean()
    dma50 = closes.rolling(50).mean()
    dma200 = closes.rolling(200).mean()

    wk_ret = (closes.iloc[-1] / closes.iloc[-6] - 1) * 100
    prior_wk_ret = (closes.iloc[-6] / closes.iloc[-11] - 1) * 100
    above20_now = closes.iloc[-1] > dma20.iloc[-1]
    above20_5d_ago = closes.iloc[-6] > dma20.iloc[-6]
    above50_now = closes.iloc[-1] > dma50.iloc[-1]
    above50_5d_ago = closes.iloc[-6] > dma50.iloc[-6]
    above200_now = closes.iloc[-1] > dma200.iloc[-1]

    # ------------------------------------------------------------------
    # EMA TREND REGIME (Leading / Mediocre / Lagging) — Date-wise & Latest
    # ------------------------------------------------------------------
    ema9 = closes.ewm(span=9, adjust=False).mean()
    ema21 = closes.ewm(span=21, adjust=False).mean()
    ema50 = closes.ewm(span=50, adjust=False).mean()

    is_leading = (closes > ema21) & (ema9 > ema21) & (ema21 > ema50)
    is_lagging = (closes < ema21) & (ema50 > ema21) & (ema21 > ema9)
    is_mediocre = closes.notna() & (~is_leading) & (~is_lagging)

    ema_daily_rows = []
    for dt in reversed(closes.index[-10:]):
        total_day = int(closes.loc[dt].notna().sum())
        ld_c = int(is_leading.loc[dt].sum())
        md_c = int(is_mediocre.loc[dt].sum())
        lg_c = int(is_lagging.loc[dt].sum())
        ema_daily_rows.append({
            "Date": dt.strftime("%a %d %b %Y"),
            "Leading": ld_c,
            "Leading_Pct": round(ld_c / total_day * 100) if total_day else 0,
            "Mediocre": md_c,
            "Mediocre_Pct": round(md_c / total_day * 100) if total_day else 0,
            "Lagging": lg_c,
            "Lagging_Pct": round(lg_c / total_day * 100) if total_day else 0,
        })

    lead_now = is_leading.iloc[-1].fillna(False)
    med_now = is_mediocre.iloc[-1].fillna(False)
    lag_now = is_lagging.iloc[-1].fillna(False)

    # ------------------------------------------------------------------
    # COMBINED WINNER FILTER (US: MCap $1B - $50B, 20D Dollar Vol > $20M, 3-branch OR)
    # ------------------------------------------------------------------
    meta_idx = df.set_index("YF_Ticker")
    mcap_map = meta_idx["Market Cap ($M)"].reindex(closes.columns)
    sym_map = meta_idx["Symbol"].to_dict()
    tv_map = meta_idx["TV_Symbol"].to_dict()

    close_now = closes.iloc[-1]
    vol_sma20 = volumes.rolling(20).mean().iloc[-1]
    turnover_ok = (close_now * vol_sma20) > 20_000_000  # > $20M 20D avg dollar volume

    ratio_22d = (close_now / closes.iloc[-23]) if len(closes) >= 23 else pd.Series(0.0, index=closes.columns)
    cw_b1 = (ratio_22d > 1.2) & (mcap_map >= 1000) & (mcap_map <= 50000) & turnover_ok & above200_now

    ratio_66d = (close_now / closes.iloc[-67]) if len(closes) >= 67 else pd.Series(0.0, index=closes.columns)
    cw_b2 = (ratio_66d >= 1.3) & (close_now >= 5) & (mcap_map >= 1000) & (mcap_map <= 50000) & turnover_ok & above200_now

    prev_high_252 = (
        highs.iloc[:-1].rolling(252, min_periods=100).max().iloc[-1]
        if len(highs) > 1 else highs.iloc[-1]
    )
    cw_b3 = (
        (mcap_map >= 1000) & (mcap_map <= 50000)
        & (close_now > prev_high_252 * 0.75)
        & above50_now & above200_now & turnover_ok
    )
    cw_pass = (cw_b1 | cw_b2 | cw_b3).fillna(False)

    # Pre-compute 1M..12M rolling highs (21 trading days per month)
    month_highs_list = [highs.iloc[-min(len(highs), m * 21):].max() for m in range(1, 13)]

    # 12-Month Weighted RS percentile (1-99): 3M (40%), 6M (20%), 9M (20%), 12M (20%)
    def calc_ibd_rs(closes_df: pd.DataFrame, offset: int = 0) -> pd.Series:
        end_idx = len(closes_df) - 1 - offset
        if end_idx < 21:
            return pd.Series(50.0, index=closes_df.columns)
        c_end = closes_df.iloc[end_idx]

        windows = [(63, 0.40), (126, 0.20), (189, 0.20), (252, 0.20)]
        weighted_sum = pd.Series(0.0, index=closes_df.columns)
        weight_used = pd.Series(0.0, index=closes_df.columns)

        for days, w in windows:
            if end_idx >= days:
                c_prev = closes_df.iloc[end_idx - days]
                ret = (c_end / c_prev - 1.0) * 100.0
                valid = ret.notna() & np.isfinite(ret)
                weighted_sum = weighted_sum + ret.where(valid, 0.0) * w
                weight_used = weight_used + valid.astype(float) * w

        score = weighted_sum / weight_used.replace(0, np.nan)
        return (score.rank(pct=True) * 99).clip(1, 99)

    rs_now = calc_ibd_rs(closes, offset=0)
    rs_prev = calc_ibd_rs(closes, offset=5)
    rs_10d = calc_ibd_rs(closes, offset=10)

    vol_5d = volumes.iloc[-5:].mean()
    vol_20d = volumes.iloc[-20:].mean().replace(0, np.nan)
    vol_ratio_series = (vol_5d / vol_20d).fillna(1.0)

    daily_ret = closes.pct_change()
    univ_med_daily = daily_ret.median(axis=1)

    recent_closes = closes.iloc[-65:]

    group_rows = []
    group_stocks_map = {}

    for ind, grp in df.groupby("Industry"):
        tickers = [t for t in grp["YF_Ticker"] if t in closes.columns]
        if len(tickers) < MIN_GROUP_STOCKS_SHOW:
            continue

        g_wk = float(wk_ret[tickers].median())
        g_prior = float(prior_wk_ret[tickers].median())
        g_abv20 = float(above20_now[tickers].mean() * 100)
        g_abv20_prev = float(above20_5d_ago[tickers].mean() * 100)
        g_abv50 = float(above50_now[tickers].mean() * 100)
        g_abv50_prev = float(above50_5d_ago[tickers].mean() * 100)
        g_rs = float(rs_now[tickers].median())
        g_rs_prev = float(rs_prev[tickers].median())
        g_rs_10d = float(rs_10d[tickers].median())
        g_vol_ratio = float(vol_ratio_series[tickers].median())

        g_cw_count = int(cw_pass[tickers].sum())
        g_cw_pct = round(g_cw_count / len(tickers) * 100)

        g_lead_count = int(lead_now[tickers].sum())
        g_lead_pct = round(g_lead_count / len(tickers) * 100)
        g_med_count = int(med_now[tickers].sum())
        g_med_pct = round(g_med_count / len(tickers) * 100)
        g_lag_count = int(lag_now[tickers].sum())
        g_lag_pct = round(g_lag_count / len(tickers) * 100)

        g_daily_med = daily_ret[tickers].median(axis=1)
        strong_days = g_daily_med > (univ_med_daily + 0.0025)
        dos_last20 = int(strong_days.iloc[-20:].sum())
        dos_prev20 = int(strong_days.iloc[-40:-20].sum())

        rs_chg = round(g_rs - g_rs_prev)
        abv20_chg = round(g_abv20 - g_abv20_prev)
        base_momentum = rs_chg + (0.5 * abv20_chg)

        if base_momentum >= 0:
            rot_score = base_momentum + max(0.0, (g_vol_ratio - 1.0) * 20.0)
        else:
            if g_vol_ratio >= 1.0:
                rot_score = base_momentum - ((g_vol_ratio - 1.0) * 25.0)
            else:
                rot_score = base_momentum * max(0.35, g_vol_ratio)

        stocks_list = []
        for t in tickers:
            sym = sym_map.get(t, t)
            tv_sym = tv_map.get(t, sym)
            rs_val = int(round(float(rs_now[t]))) if pd.notna(rs_now[t]) else 0
            wk_val = round(float(wk_ret[t]), 1) if pd.notna(wk_ret[t]) else 0.0
            mcap_val = round(float(mcap_map[t]), 1) if pd.notna(mcap_map[t]) else 0.0
            c_arr = [round(float(x), 2) if pd.notna(x) else None for x in recent_closes[t].values]
            mh_arr = [round(float(mh[t]), 2) if pd.notna(mh[t]) else None for mh in month_highs_list]
            if bool(lead_now[t]):
                ema_tier = "leading"
            elif bool(lag_now[t]):
                ema_tier = "lagging"
            else:
                ema_tier = "mediocre"
            stocks_list.append({
                "symbol": sym,
                "tv": tv_sym,
                "rs": rs_val,
                "wk": wk_val,
                "mcap": mcap_val,
                "above20": bool(above20_now[t]) if pd.notna(above20_now[t]) else False,
                "above50": bool(above50_now[t]) if pd.notna(above50_now[t]) else False,
                "cw": bool(cw_pass[t]),
                "ema": ema_tier,
                "c": c_arr,
                "mh": mh_arr,
            })
        stocks_list.sort(key=lambda x: (-x["rs"], -x["wk"]))
        group_stocks_map[ind] = stocks_list

        group_rows.append({
            "Theme": ind,
            "Week": g_wk,
            "Prior": g_prior,
            "Above20": round(g_abv20),
            "Above20_Chg": abv20_chg,
            "Above50": round(g_abv50),
            "Above50_Chg": round(g_abv50 - g_abv50_prev),
            "RS_10D": round(g_rs_10d),
            "Prev_RS": round(g_rs_prev),
            "Median_RS": round(g_rs),
            "RS_Chg": rs_chg,
            "Vol_Ratio": round(g_vol_ratio, 2),
            "Rot_Score": rot_score,
            "DOS_Last20": dos_last20,
            "DOS_Prev20": dos_prev20,
            "CW_Count": g_cw_count,
            "CW_Pct": g_cw_pct,
            "Lead_Count": g_lead_count,
            "Lead_Pct": g_lead_pct,
            "Med_Count": g_med_count,
            "Med_Pct": g_med_pct,
            "Lag_Count": g_lag_count,
            "Lag_Pct": g_lag_pct,
            "Stocks": len(tickers),
            "Tickers": tickers,
        })

    gdf = pd.DataFrame(group_rows)
    gdf["Rank_Now"] = gdf["Median_RS"].rank(ascending=False, method="min").astype(int)
    gdf["Rank_Prev"] = (gdf["Median_RS"] - gdf["RS_Chg"]).rank(ascending=False, method="min").astype(int)
    gdf = gdf.sort_values("Week", ascending=False).reset_index(drop=True)

    cw_df = (
        gdf[gdf["CW_Count"] > 0]
        .sort_values(["CW_Count", "CW_Pct", "Median_RS"], ascending=[False, False, False])
        .reset_index(drop=True)
    )

    ema_tabs = {
        "daily": ema_daily_rows,
        "lead_total": int(lead_now.sum()),
        "med_total": int(med_now.sum()),
        "lag_total": int(lag_now.sum()),
        "lead_df": (
            gdf[gdf["Lead_Count"] > 0]
            .sort_values(["Lead_Count", "Lead_Pct", "Median_RS"], ascending=[False, False, False])
            .reset_index(drop=True)
        ),
        "med_df": (
            gdf[gdf["Med_Count"] > 0]
            .sort_values(["Med_Count", "Med_Pct", "Median_RS"], ascending=[False, False, False])
            .reset_index(drop=True)
        ),
        "lag_df": (
            gdf[gdf["Lag_Count"] > 0]
            .sort_values(["Lag_Count", "Lag_Pct", "Median_RS"], ascending=[False, False, False])
            .reset_index(drop=True)
        ),
    }

    is_healthy_pullback = (gdf["Rot_Score"] < 0) & (gdf["Median_RS"] >= 65) & (gdf["Vol_Ratio"] < 0.85)
    rot_in = gdf[gdf["Rot_Score"] >= 0].sort_values(["Rot_Score", "RS_Chg"], ascending=[False, False])
    rot_out = gdf[(gdf["Rot_Score"] < 0) & (~is_healthy_pullback)].sort_values(["Rot_Score", "RS_Chg"], ascending=[True, True])

    strong_themes = (
        gdf[(gdf["DOS_Last20"] > gdf["DOS_Prev20"]) & (gdf["DOS_Last20"] >= 5)]
        .sort_values(["DOS_Last20", "Median_RS"], ascending=False)
        .head(6)
    )

    leaders = gdf[gdf["Stocks"] >= MIN_GROUP_STOCKS_LEADER].head(3)
    top_movers = []
    for _, row in leaders.iterrows():
        sub = df[df["YF_Ticker"].isin(row["Tickers"])].copy()
        sub["Week"] = sub["YF_Ticker"].map(wk_ret)
        sub = sub.sort_values("Week", ascending=False).head(5)
        top_movers.append((row["Theme"], sub))

    return gdf, strong_themes, top_movers, group_stocks_map, rot_in, rot_out, cw_df, ema_tabs


# ==============================================================================
# 4. HTML / PDF RENDERER
# ==============================================================================
def fmt_pct(v):
    sign = "+" if v > 0 else ""
    cls = "pos" if v > 0 else ("neg" if v < 0 else "neu")
    return f'<span class="{cls}">{sign}{v:.1f}%</span>'


def fmt_mcap_usd(mcap_m):
    if pd.isna(mcap_m):
        return "-"
    if mcap_m >= 1000:
        return f"${mcap_m / 1000:,.1f}B"
    return f"${mcap_m:,.0f}M"


def build_ema_group_rows(df_tab, count_col, pct_col, prefix, filter_key, bar_color, count_cls):
    if len(df_tab) == 0:
        return '<tr><td colspan="8" class="muted">No groups currently have stocks in this EMA regime.</td></tr>'
    rows_html = ""
    for i, r in df_tab.iterrows():
        row_id = f"{prefix}-drawer-{i}"
        theme_attr = html_mod.escape(r["Theme"], quote=True)
        rows_html += f"""
        <tr class="clickable-row" data-theme="{theme_attr}" onclick="toggleDrawer('{row_id}', this.dataset.theme, '{filter_key}')">
            <td class="no-print" onclick="event.stopPropagation();"><input type="checkbox" class="grp-chk row-chk" data-theme="{theme_attr}"></td>
            <td class="muted">{i+1}</td>
            <td><span class="chevron" id="chev-{row_id}">&#9656;</span> <b>{html_mod.escape(r['Theme'])}</b></td>
            <td><b class="{count_cls}">{r[count_col]}</b> <span class="muted">/ {r['Stocks']}</span></td>
            <td><div class="mini-bar-wrap"><div class="mini-bar" style="width:{r[pct_col]}%; background:{bar_color};"></div></div></td>
            <td class="right">{r[pct_col]}%</td>
            <td>{fmt_pct(r['Week'])}</td>
            <td class="right">{r['Median_RS']}</td>
        </tr>
        <tr id="{row_id}" class="drawer-row no-print" style="display:none;"><td colspan="8" class="drawer-cell"></td></tr>"""
    return rows_html


def render_html(idx_df, breadth, gdf, strong_themes, top_movers, group_stocks_map, rot_in, rot_out, cw_df, ema_tabs, as_of_date):
    sp_row = idx_df.iloc[0]
    best_grp = gdf[gdf["Stocks"] >= MIN_GROUP_STOCKS_LEADER].iloc[0]

    group_meta_map = {
        r["Theme"]: {"week": round(float(r["Week"]), 1), "rs": int(r["Median_RS"]), "stocks": int(r["Stocks"])}
        for _, r in gdf.iterrows()
    }

    rot_in_rows = ""
    for idx, (_, r) in enumerate(rot_in.iterrows()):
        row_id = f"rot-in-drawer-{idx}"
        theme_attr = html_mod.escape(r["Theme"], quote=True)
        extra_cls = " rot-extra-row" if idx >= 10 else ""
        extra_style = ' style="display:none;"' if idx >= 10 else ""
        drawer_extra_cls = " rot-extra-drawer" if idx >= 10 else ""
        rot_in_rows += f"""
        <tr class="clickable-row{extra_cls}"{extra_style} data-theme="{theme_attr}" onclick="toggleDrawer('{row_id}', this.dataset.theme, 'above20')">
            <td><span class="chevron" id="chev-{row_id}">&#9656;</span> <b>{html_mod.escape(r['Theme'])}</b></td>
            <td class="muted" style="white-space:nowrap;">{r['RS_10D']} &rarr; {r['Prev_RS']} &rarr; <b style="color:#fff;">{r['Median_RS']}</b></td>
            <td class="{'pos' if r['RS_Chg']>=0 else 'neg'}">{r['RS_Chg']:+d}</td>
            <td class="{'pos' if r['Above20_Chg']>=0 else 'neg'}">{r['Above20_Chg']:+d}%</td>
            <td class="right muted">{r['Vol_Ratio']:.2f}x</td>
        </tr>
        <tr id="{row_id}" class="drawer-row no-print{drawer_extra_cls}" style="display:none;"><td colspan="5" class="drawer-cell"></td></tr>"""

    rot_out_rows = ""
    for idx, (_, r) in enumerate(rot_out.iterrows()):
        row_id = f"rot-out-drawer-{idx}"
        theme_attr = html_mod.escape(r["Theme"], quote=True)
        extra_cls = " rot-extra-row" if idx >= 10 else ""
        extra_style = ' style="display:none;"' if idx >= 10 else ""
        drawer_extra_cls = " rot-extra-drawer" if idx >= 10 else ""
        rot_out_rows += f"""
        <tr class="clickable-row{extra_cls}"{extra_style} data-theme="{theme_attr}" onclick="toggleDrawer('{row_id}', this.dataset.theme, 'all')">
            <td><span class="chevron" id="chev-{row_id}">&#9656;</span> <b>{html_mod.escape(r['Theme'])}</b></td>
            <td class="muted" style="white-space:nowrap;">{r['RS_10D']} &rarr; {r['Prev_RS']} &rarr; <b style="color:#fff;">{r['Median_RS']}</b></td>
            <td class="{'pos' if r['RS_Chg']>=0 else 'neg'}">{r['RS_Chg']:+d}</td>
            <td class="{'pos' if r['Above20_Chg']>=0 else 'neg'}">{r['Above20_Chg']:+d}%</td>
            <td class="right muted">{r['Vol_Ratio']:.2f}x</td>
        </tr>
        <tr id="{row_id}" class="drawer-row no-print{drawer_extra_cls}" style="display:none;"><td colspan="5" class="drawer-cell"></td></tr>"""

    extra_count = max(0, len(rot_in) - 10) + max(0, len(rot_out) - 10)
    more_label = f"Show More (+{extra_count} Groups) &#9662;"
    rot_more_btn = (
        f'<div class="rot-more-wrap no-print"><button class="rot-more-btn" data-expanded="false" '
        f'data-more-label="{more_label}" onclick="toggleRotationMore(this)">{more_label}</button></div>'
        if extra_count > 0 else ""
    )

    ema_daily_html = ""
    for r in ema_tabs["daily"]:
        ema_daily_html += f"""
        <tr>
            <td><b>{r['Date']}</b></td>
            <td class="pos">{r['Leading']} <span class="muted small">({r['Leading_Pct']}%)</span></td>
            <td class="warn">{r['Mediocre']} <span class="muted small">({r['Mediocre_Pct']}%)</span></td>
            <td class="neg">{r['Lagging']} <span class="muted small">({r['Lagging_Pct']}%)</span></td>
        </tr>"""

    ema_lead_rows = build_ema_group_rows(ema_tabs["lead_df"], "Lead_Count", "Lead_Pct", "ema-lead", "leading", "#22c55e", "pos")
    ema_med_rows = build_ema_group_rows(ema_tabs["med_df"], "Med_Count", "Med_Pct", "ema-med", "mediocre", "#f59e0b", "warn")
    ema_lag_rows = build_ema_group_rows(ema_tabs["lag_df"], "Lag_Count", "Lag_Pct", "ema-lag", "lagging", "#ef4444", "neg")

    cw_rows = ""
    if len(cw_df) == 0:
        cw_rows = '<tr><td colspan="8" class="muted">No stocks currently pass the Combined Winner filter.</td></tr>'
    else:
        for i, r in cw_df.iterrows():
            row_id = f"cw-drawer-{i}"
            theme_attr = html_mod.escape(r["Theme"], quote=True)
            cw_rows += f"""
            <tr class="clickable-row" data-theme="{theme_attr}" onclick="toggleDrawer('{row_id}', this.dataset.theme, 'cw')">
                <td class="no-print" onclick="event.stopPropagation();"><input type="checkbox" class="grp-chk row-chk" data-theme="{theme_attr}"></td>
                <td class="muted">{i+1}</td>
                <td><span class="chevron" id="chev-{row_id}">&#9656;</span> <b>{html_mod.escape(r['Theme'])}</b></td>
                <td><b class="pos">{r['CW_Count']}</b> <span class="muted">/ {r['Stocks']}</span></td>
                <td><div class="mini-bar-wrap"><div class="mini-bar" style="width:{r['CW_Pct']}%;"></div></div></td>
                <td class="right">{r['CW_Pct']}%</td>
                <td>{fmt_pct(r['Week'])}</td>
                <td class="right">{r['Median_RS']}</td>
            </tr>
            <tr id="{row_id}" class="drawer-row no-print" style="display:none;"><td colspan="8" class="drawer-cell"></td></tr>"""

    st_rows = ""
    for idx, (_, r) in enumerate(strong_themes.iterrows()):
        row_id = f"st-drawer-{idx}"
        theme_attr = html_mod.escape(r["Theme"], quote=True)
        st_rows += f"""
        <tr class="clickable-row" data-theme="{theme_attr}" onclick="toggleDrawer('{row_id}', this.dataset.theme, 'above50')">
            <td><span class="chevron" id="chev-{row_id}">&#9656;</span> <b>{html_mod.escape(r['Theme'])}</b></td>
            <td>{r['DOS_Last20']} <span class="muted">(was {r['DOS_Prev20']})</span></td>
            <td>{r['Rank_Prev']} &rarr; {r['Rank_Now']}</td>
            <td>{r['Above50']}% <span class="{'pos' if r['Above50_Chg']>=0 else 'neg'}">{r['Above50_Chg']:+d}</span></td>
            <td>{r['Median_RS']} <span class="{'pos' if r['RS_Chg']>=0 else 'neg'}">{r['RS_Chg']:+d}</span></td>
        </tr>
        <tr id="{row_id}" class="drawer-row no-print" style="display:none;"><td colspan="5" class="drawer-cell"></td></tr>"""

    idx_rows = "".join(
        f"<tr><td><b>{r['Index']}</b></td><td>{r['Close']:,.2f}</td><td>{r['DMA20']:,.2f}</td>"
        f"<td>{fmt_pct(r['Gap'])}</td><td class='muted'>{r['Streak']}</td><td>{fmt_pct(r['Week'])}</td></tr>"
        for _, r in idx_df.iterrows()
    )

    bars_html = "".join(
        f"<div class='bar-col'><div class='bar-val'>{round(val)}</div>"
        f"<div class='bar-fill' style='height:{max(4, int(val * 1.4))}px;'></div>"
        f"<div class='bar-lbl'>{dt.strftime('%d %b')}</div></div>"
        for dt, val in breadth["last_10_above20"].items()
    )

    daily_html = "".join(
        f"<tr><td>{r['Date']}</td><td class='pos'>{r['Rose']}</td><td class='neg'>{r['Fell']}</td><td>{r['Above20']}%</td></tr>"
        for r in breadth["daily_table"]
    )

    movers_cards = ""
    for theme, sub in top_movers:
        items = ""
        for _, s in sub.iterrows():
            mcap = fmt_mcap_usd(s["Market Cap ($M)"])
            items += (
                f"<div class='mover-row'><div><b>{s['Symbol']}</b>"
                f"<div class='muted small'>{str(s['Description'])[:26]}</div></div>"
                f"<div class='right'>{fmt_pct(s['Week'])} "
                f"<span class='muted small'>{mcap}</span></div></div>"
            )
        movers_cards += f"<div class='card'><div class='card-title'>{html_mod.escape(theme.upper())}: TOP MOVERS</div>{items}</div>"

    group_stocks_json = json.dumps(group_stocks_map)
    group_meta_json = json.dumps(group_meta_map)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Weekly US Market Report - {as_of_date}</title>
<style>
  body {{ background:#0b0c0e; color:#e5e7eb; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; margin:0; padding:28px; line-height:1.5; }}
  .container {{ max-width:980px; margin:0 auto; }}
  .kicker {{ font-size:11px; letter-spacing:1.4px; color:#9ca3af; text-transform:uppercase; }}
  h1 {{ font-size:30px; margin:6px 0 10px; color:#ffffff; }}
  h2 {{ font-size:18px; margin:0 0 6px; color:#ffffff; }}
  .sub {{ color:#9ca3af; font-size:13px; margin-bottom:18px; }}
  .grid-2 {{ display:grid; grid-template-columns:repeat(2,1fr); gap:14px; margin:16px 0; }}
  .grid-3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:18px 0; }}
  @media (max-width: 820px) {{ .grid-2, .grid-3 {{ grid-template-columns:1fr; }} }}
  .card {{ background:#13151a; border:1px solid #222630; border-radius:8px; padding:16px; margin-bottom:16px; }}
  .card-header-bar {{ display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }}
  .card-title {{ font-size:11px; letter-spacing:1.1px; color:#9ca3af; text-transform:uppercase; margin-bottom:8px; }}
  .kpi {{ font-size:20px; font-weight:700; color:#fff; }}
  .pos {{ color:#22c55e; font-weight:600; }}
  .warn {{ color:#f59e0b; font-weight:600; }}
  .neg {{ color:#ef4444; font-weight:600; }}
  .neu {{ color:#9ca3af; }}
  .muted {{ color:#9ca3af; }}
  .small {{ font-size:11px; }}
  .right {{ text-align:right; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }}
  th {{ text-align:left; font-size:11px; color:#9ca3af; text-transform:uppercase; border-bottom:1px solid #222630; padding:8px 6px; }}
  td {{ padding:8px 6px; border-bottom:1px solid #1b1e26; }}
  .grp-chk {{ accent-color:#22c55e; cursor:pointer; width:15px; height:15px; vertical-align:middle; margin:0; }}
  .bars {{ display:flex; align-items:flex-end; justify-content:space-between; height:160px; padding:14px 6px 0; border-bottom:1px solid #222630; }}
  .bar-col {{ display:flex; flex-direction:column; align-items:center; width:8%; }}
  .bar-fill {{ width:100%; background:#22c55e; border-radius:3px 3px 0 0; }}
  .bar-val {{ font-size:11px; margin-bottom:4px; color:#d1d5db; }}
  .bar-lbl {{ font-size:10px; color:#9ca3af; margin-top:6px; }}
  .mini-bar-wrap {{ width:90px; height:6px; background:#1f2937; border-radius:3px; overflow:hidden; }}
  .mini-bar {{ height:100%; background:#22c55e; }}
  .mover-row {{ display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid #1b1e26; font-size:12px; }}
  .mover-row:last-child {{ border-bottom:none; }}
  .top-bar {{ display:flex; justify-content:space-between; align-items:center; gap:12px; }}
  .pdf-btn {{ display:inline-block; background:#22c55e; color:#0b0c0e; font-weight:700; font-size:12px; padding:7px 14px; border-radius:6px; text-decoration:none; letter-spacing:0.4px; }}
  .pdf-btn:hover {{ background:#16a34a; }}
  .rot-badge-in {{ display:inline-block; font-size:10px; font-weight:700; padding:2px 7px; border-radius:4px; background:rgba(34,197,94,0.15); color:#22c55e; letter-spacing:0.6px; margin-bottom:4px; }}
  .rot-badge-out {{ display:inline-block; font-size:10px; font-weight:700; padding:2px 7px; border-radius:4px; background:rgba(239,68,68,0.15); color:#ef4444; letter-spacing:0.6px; margin-bottom:4px; }}
  .rot-more-wrap {{ text-align:center; margin-top:14px; padding-top:10px; border-top:1px solid #1b1e26; }}
  .rot-more-btn {{ background:#161922; color:#e5e7eb; border:1px solid #2d3340; border-radius:6px; padding:7px 18px; font-size:12px; font-weight:600; cursor:pointer; }}
  .rot-more-btn:hover {{ background:#1f2430; border-color:#22c55e; color:#22c55e; }}
  .ema-tabs {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:18px 0 6px; padding-top:14px; border-top:1px solid #222630; }}
  .ema-tab-btn {{ background:#161922; color:#9ca3af; border:1px solid #262b36; border-radius:6px; padding:7px 14px; font-size:12px; font-weight:700; cursor:pointer; }}
  .ema-tab-btn:hover {{ background:#1f2430; color:#e5e7eb; }}
  .ema-tab-btn.active-lead {{ background:rgba(34,197,94,0.16); color:#22c55e; border-color:rgba(34,197,94,0.5); }}
  .ema-tab-btn.active-med {{ background:rgba(245,158,11,0.16); color:#f59e0b; border-color:rgba(245,158,11,0.5); }}
  .ema-tab-btn.active-lag {{ background:rgba(239,68,68,0.16); color:#ef4444; border-color:rgba(239,68,68,0.5); }}
  .cm-controls {{ display:flex; flex-wrap:wrap; align-items:flex-end; gap:12px; margin:12px 0 10px; padding:12px; background:#0e1015; border:1px solid #222630; border-radius:7px; }}
  .cm-field {{ display:flex; flex-direction:column; gap:4px; }}
  .cm-field label {{ font-size:10px; text-transform:uppercase; letter-spacing:0.8px; color:#9ca3af; font-weight:600; }}
  .cm-input {{ background:#161922; color:#fff; border:1px solid #2d3340; border-radius:5px; padding:6px 9px; font-size:13px; font-weight:600; width:88px; outline:none; }}
  .cm-input:focus {{ border-color:#22c55e; }}
  .cm-apply-btn {{ background:#22c55e; color:#0b0c0e; border:none; border-radius:5px; padding:7px 14px; font-size:12px; font-weight:700; cursor:pointer; }}
  .cm-apply-btn:hover {{ background:#16a34a; }}
  .cm-presets {{ display:flex; flex-wrap:wrap; gap:6px; margin-left:auto; }}
  .cm-preset-btn {{ background:#161922; color:#9ca3af; border:1px solid #262b36; border-radius:5px; padding:5px 9px; font-size:11px; cursor:pointer; }}
  .cm-preset-btn:hover {{ border-color:#22c55e; color:#22c55e; }}
  .mode-tabs {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }}
  .mode-btn {{ background:#161922; color:#9ca3af; border:1px solid #262b36; border-radius:6px; padding:7px 14px; font-size:12px; font-weight:700; cursor:pointer; }}
  .mode-btn:hover {{ background:#1f2430; color:#e5e7eb; }}
  .mode-btn.active {{ background:rgba(34,197,94,0.16); color:#22c55e; border-color:rgba(34,197,94,0.5); }}
  .clickable-row {{ cursor:pointer; transition:background 0.12s ease; }}
  .clickable-row:hover {{ background:rgba(255,255,255,0.04); }}
  .chevron {{ display:inline-block; width:12px; color:#6b7280; transition:transform 0.15s ease; }}
  .chevron.open {{ transform:rotate(90deg); color:#22c55e; }}
  .drawer-cell {{ background:#0e1015; padding:12px 14px !important; border-bottom:1px solid #222630; }}
  .drawer-header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px; }}
  .drawer-summary {{ font-size:12.5px; color:#d1d5db; }}
  .drawer-summary strong {{ color:#22c55e; }}
  .drawer-controls {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
  .filter-btn {{ background:#161922; color:#9ca3af; border:1px solid #262b36; border-radius:5px; padding:3px 9px; font-size:11px; cursor:pointer; }}
  .filter-btn.active {{ background:rgba(34,197,94,0.16); color:#22c55e; border-color:rgba(34,197,94,0.45); font-weight:600; }}
  .copy-btn {{ background:#1f2937; color:#e5e7eb; border:1px solid #374151; border-radius:5px; padding:5px 11px; font-size:11px; cursor:pointer; font-weight:600; }}
  .copy-btn:hover {{ background:#374151; border-color:#22c55e; color:#22c55e; }}
  .pill-grid {{ display:flex; flex-wrap:wrap; gap:7px; }}
  .stock-pill {{ display:inline-flex; align-items:center; gap:6px; background:#151821; border:1px solid #262b36; border-radius:6px; padding:5px 9px; font-size:12px; }}
  .stock-pill.pass {{ border-color:rgba(34,197,94,0.45); background:rgba(34,197,94,0.08); }}
  .pill-sym {{ font-weight:700; color:#f9fafb; }}
  .pill-rs {{ font-size:11px; padding:1px 5px; border-radius:4px; background:rgba(56,189,248,0.14); color:#38bdf8; font-weight:600; }}
  .pill-tag {{ font-size:10px; padding:1px 4px; border-radius:3px; background:rgba(34,197,94,0.16); color:#22c55e; }}
  .pill-tag.warn {{ background:rgba(245,158,11,0.16); color:#f59e0b; }}
  .pill-tag.lag {{ background:rgba(239,68,68,0.16); color:#ef4444; }}
  .pill-tag.off {{ background:rgba(156,163,175,0.12); color:#6b7280; }}
  @page {{ size: A4; margin: 10mm; }}
  @media print {{
    body {{ -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; background:#0b0c0e !important; padding:0; }}
    .no-print {{ display:none !important; }}
    .card {{ break-inside: avoid; page-break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="top-bar">
    <div class="kicker">WEEKLY US MARKET REPORT &middot; AS OF {as_of_date} &middot; US STOCKS &ge; ${MIN_MARKET_CAP_M:,}M ({breadth['total_stocks']:,})</div>
    <a href="{OUTPUT_PDF}" download="{OUTPUT_PDF}" class="pdf-btn no-print">Download PDF</a>
  </div>
  <h1>S&amp;P 500 {'above' if sp_row['Gap']>=0 else 'below'} 20-DMA, US breadth at {breadth['above20_now']}%</h1>
  <div class="sub">
    S&amp;P 500 moved {sp_row['Week']:+.2f}% on the week and finished {abs(sp_row['Gap']):.1f}%
    {'above' if sp_row['Gap']>=0 else 'below'} its 20-DMA. {breadth['above20_now']}% of {breadth['total_stocks']:,} US stocks (&ge; ${MIN_MARKET_CAP_M:,}M MCap) are above their 20-DMA
    (vs {breadth['above20_prev_wk']}% a week ago). {html_mod.escape(best_grp['Theme'])} led industries with 6+ stocks ({best_grp['Week']:+.1f}%).
  </div>

  <div class="grid-3">
    <div class="card">
      <div class="card-title">BEST WEEK BY INDUSTRY</div>
      <div class="kpi">{html_mod.escape(best_grp['Theme'])}</div>
      <div class="muted small">{best_grp['Week']:+.1f}% median week &middot; {best_grp['Above20']}% above 20-DMA</div>
    </div>
    <div class="card">
      <div class="card-title">US BREADTH (&ge; ${MIN_MARKET_CAP_M:,}M)</div>
      <div class="kpi">{breadth['above20_now']}% above 20-DMA</div>
      <div class="muted small">Prior week {breadth['above20_prev_wk']}% &middot; {breadth['wk_rose']} rose, {breadth['wk_fell']} fell</div>
    </div>
    <div class="card">
      <div class="card-title">S&amp;P 500 VS 20-DMA</div>
      <div class="kpi">{fmt_pct(sp_row['Gap'])}</div>
      <div class="muted small">{sp_row['Close']:,.1f} vs {sp_row['DMA20']:,.1f} &middot; {sp_row['Streak']}</div>
    </div>
  </div>

  <div class="card">
    <h2>Rotation Radar</h2>
    <div class="muted small">Directional volume rotation: high volume amplifies up-moves &amp; sell-offs; low-volume pullbacks in RS &ge; 65 leaders are excluded from distribution &middot; Click any group to inspect stocks</div>
    <div class="grid-2" style="margin-bottom:0;">
      <div>
        <div class="rot-badge-in">MONEY ROTATING IN (ACCUMULATION &middot; {len(rot_in)})</div>
        <table>
          <thead><tr><th>Industry</th><th>RS (10D&rarr;5D&rarr;Now)</th><th>5D RS</th><th>20D Brd</th><th class="right">Vol</th></tr></thead>
          <tbody>{rot_in_rows}</tbody>
        </table>
      </div>
      <div>
        <div class="rot-badge-out">MONEY ROTATING OUT (DISTRIBUTION &middot; {len(rot_out)})</div>
        <table>
          <thead><tr><th>Industry</th><th>RS (10D&rarr;5D&rarr;Now)</th><th>5D RS</th><th>20D Brd</th><th class="right">Vol</th></tr></thead>
          <tbody>{rot_out_rows}</tbody>
        </table>
      </div>
    </div>
    {rot_more_btn}
  </div>

  <div class="card">
    <div class="card-header-bar">
      <h2 style="margin:0;">Custom Momentum Scanner (Interactive)</h2>
      <button class="copy-btn no-print" onclick="copySelectedTV(this, 'cm-tbody', 'cm', 'cm-tv-fallback')">Copy Selected TV</button>
    </div>
    <div class="muted small" style="margin-top:6px;">Filter stocks gaining X% to Y% in N days (1&ndash;60), within A% of B-Month High (1&ndash;12), and Market Cap ($M) range &middot; Tick groups to bulk-copy to TradingView</div>
    <div class="cm-controls no-print">
      <div class="cm-field">
        <label for="cm-pct">Min Gain (%)</label>
        <input type="number" id="cm-pct" class="cm-input" value="10" step="1" onchange="runCustomMomentum()">
      </div>
      <div class="cm-field">
        <label for="cm-max-pct">Max Gain (%)</label>
        <input type="number" id="cm-max-pct" class="cm-input" placeholder="Any" step="1" onchange="runCustomMomentum()">
      </div>
      <div class="cm-field">
        <label for="cm-days">Days (1&ndash;60)</label>
        <input type="number" id="cm-days" class="cm-input" value="5" min="1" max="60" step="1" onchange="runCustomMomentum()">
      </div>
      <div class="cm-field">
        <label for="cm-near-pct">Within % of High</label>
        <input type="number" id="cm-near-pct" class="cm-input" value="10" min="0" max="100" placeholder="Any" step="1" onchange="runCustomMomentum()">
      </div>
      <div class="cm-field">
        <label for="cm-near-mo">Months (1&ndash;12)</label>
        <input type="number" id="cm-near-mo" class="cm-input" value="12" min="1" max="12" step="1" onchange="runCustomMomentum()">
      </div>
      <div class="cm-field">
        <label for="cm-mcap-min">Min MCap ($M)</label>
        <input type="number" id="cm-mcap-min" class="cm-input" value="1000" step="500" onchange="runCustomMomentum()">
      </div>
      <div class="cm-field">
        <label for="cm-mcap-max">Max MCap ($M)</label>
        <input type="number" id="cm-mcap-max" class="cm-input" value="50000" step="1000" onchange="runCustomMomentum()">
      </div>
      <button class="cm-apply-btn" onclick="runCustomMomentum()">Scan</button>
      <div class="cm-presets">
        <button class="cm-preset-btn" onclick="setCmPreset(10, 5)">10% / 5D</button>
        <button class="cm-preset-btn" onclick="setCmPreset(15, 10)">15% / 10D</button>
        <button class="cm-preset-btn" onclick="setCmPreset(20, 20)">20% / 20D</button>
      </div>
    </div>
    <div id="cm-tv-fallback" class="no-print"></div>
    <div id="cm-summary" class="muted small" style="margin-bottom:4px;"></div>
    <table>
      <thead>
        <tr>
          <th class="no-print" style="width:26px;"><input type="checkbox" id="cm-select-all" class="grp-chk" title="Select All" onchange="toggleSelectAll('cm-tbody', this.checked)"></th>
          <th>#</th><th>Industry</th><th>Passing</th><th>Participation</th><th class="right">%</th><th>Week</th><th class="right">Med RS</th>
        </tr>
      </thead>
      <tbody id="cm-tbody"></tbody>
    </table>
  </div>

  <div class="card">
    <h2>EMA Trend Regime (Date-Wise &amp; Industry Participation)</h2>
    <div class="muted small">Daily scan of US stocks (&ge; ${MIN_MARKET_CAP_M:,}M) by 9 / 21 / 50 EMA stack &amp; 21 EMA price confirmation &middot; Tick groups below to bulk-copy to TradingView</div>
    <table>
      <thead>
        <tr>
          <th>Date</th>
          <th>Leading (Close &gt; 21 &amp; 9&gt;21&gt;50 EMA)</th>
          <th>Mediocre (Everything Else)</th>
          <th>Lagging (Close &lt; 21 &amp; 50&gt;21&gt;9 EMA)</th>
        </tr>
      </thead>
      <tbody>{ema_daily_html}</tbody>
    </table>

    <div class="ema-tabs no-print">
      <button id="ema-btn-leading" class="ema-tab-btn active-lead" onclick="switchEmaTab('leading')">Leading ({ema_tabs['lead_total']})</button>
      <button id="ema-btn-mediocre" class="ema-tab-btn" onclick="switchEmaTab('mediocre')">Mediocre ({ema_tabs['med_total']})</button>
      <button id="ema-btn-lagging" class="ema-tab-btn" onclick="switchEmaTab('lagging')">Lagging ({ema_tabs['lag_total']})</button>
      <button class="copy-btn" style="margin-left:auto;" onclick="copySelectedEmaTV(this)">Copy Selected TV</button>
    </div>
    <div id="ema-tv-fallback" class="no-print"></div>

    <div id="ema-panel-leading" class="ema-panel">
      <table>
        <thead>
          <tr>
            <th class="no-print" style="width:26px;"><input type="checkbox" class="grp-chk" title="Select All" onchange="toggleSelectAll('ema-tbody-leading', this.checked)"></th>
            <th>#</th><th>Industry</th><th>Leading</th><th>Participation</th><th class="right">%</th><th>Week</th><th class="right">Med RS</th>
          </tr>
        </thead>
        <tbody id="ema-tbody-leading">{ema_lead_rows}</tbody>
      </table>
    </div>
    <div id="ema-panel-mediocre" class="ema-panel" style="display:none;">
      <table>
        <thead>
          <tr>
            <th class="no-print" style="width:26px;"><input type="checkbox" class="grp-chk" title="Select All" onchange="toggleSelectAll('ema-tbody-mediocre', this.checked)"></th>
            <th>#</th><th>Industry</th><th>Mediocre</th><th>Participation</th><th class="right">%</th><th>Week</th><th class="right">Med RS</th>
          </tr>
        </thead>
        <tbody id="ema-tbody-mediocre">{ema_med_rows}</tbody>
      </table>
    </div>
    <div id="ema-panel-lagging" class="ema-panel" style="display:none;">
      <table>
        <thead>
          <tr>
            <th class="no-print" style="width:26px;"><input type="checkbox" class="grp-chk" title="Select All" onchange="toggleSelectAll('ema-tbody-lagging', this.checked)"></th>
            <th>#</th><th>Industry</th><th>Lagging</th><th>Participation</th><th class="right">%</th><th>Week</th><th class="right">Med RS</th>
          </tr>
        </thead>
        <tbody id="ema-tbody-lagging">{ema_lag_rows}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="card-header-bar">
      <h2 style="margin:0;">Combined Winner</h2>
      <button class="copy-btn no-print" onclick="copySelectedTV(this, 'cw-tbody', 'cw', 'cw-tv-fallback')">Copy Selected TV</button>
    </div>
    <div class="muted small" style="margin-top:6px;">Industries ranked by stock participation passing Combined Winner (MCap $1B&ndash;$50B, 20D Dollar Vol &gt; $20M, &gt;200-DMA, and 1M &gt;20% OR 3M &ge;30% OR within 25% of 52W High &gt;50-DMA) &middot; Tick groups to bulk-copy to TradingView</div>
    <div id="cw-tv-fallback" class="no-print"></div>
    <table>
      <thead>
        <tr>
          <th class="no-print" style="width:26px;"><input type="checkbox" class="grp-chk" title="Select All" onchange="toggleSelectAll('cw-tbody', this.checked)"></th>
          <th>#</th><th>Industry</th><th>Passing</th><th>Participation</th><th class="right">%</th><th>Week</th><th class="right">Med RS</th>
        </tr>
      </thead>
      <tbody id="cw-tbody">{cw_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Strong themes</h2>
    <div class="muted small">Industries showing strength on more days in the last 20 sessions than in the 20 before &middot; Click any group to view stocks</div>
    <table>
      <thead><tr><th>Industry</th><th>Days of Strength (Last 20)</th><th>Rank (5d ago &rarr; Now)</th><th>Above 50-DMA</th><th>Median RS</th></tr></thead>
      <tbody>{st_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Where the index stands against its 20-DMA</h2>
    <table>
      <thead><tr><th>Index</th><th>Close</th><th>20-DMA</th><th>Gap</th><th>Streak</th><th>Week</th></tr></thead>
      <tbody>{idx_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Breadth</h2>
    <div class="muted small">
      Above 20-DMA: <b>{breadth['above20_now']}%</b> &nbsp;&middot;&nbsp;
      Above 50-DMA: <b>{breadth['above50_now']}%</b> &nbsp;&middot;&nbsp;
      Above 200-DMA: <b>{breadth['above200_now']}%</b> &nbsp;&middot;&nbsp;
      Near 52W High: <b>{breadth['near_high']}</b> &nbsp;&middot;&nbsp;
      Near 52W Low: <b>{breadth['near_low']}</b>
    </div>
    <div class="bars">{bars_html}</div>
    <table>
      <thead><tr><th>Day</th><th>Rose</th><th>Fell</th><th>Above 20-DMA</th></tr></thead>
      <tbody>{daily_html}</tbody>
    </table>
  </div>

  <div class="card">
    <div class="card-header-bar">
      <h2 style="margin:0;">Groups by RS Rating / Near Month High</h2>
      <button class="copy-btn no-print" onclick="copySelectedTV(this, 'rsh-tbody', 'rsh', 'rsh-tv-fallback')">Copy Selected TV</button>
    </div>
    <div class="muted small" style="margin-top:6px;">Choose RS Rating, Near Month High, or Both to rank US industries by participation &middot; Tick groups to bulk-copy to TradingView</div>

    <div class="mode-tabs no-print">
      <button id="rsh-btn-rs" class="mode-btn active" onclick="setRshMode('rs')">RS Rating</button>
      <button id="rsh-btn-high" class="mode-btn" onclick="setRshMode('high')">Near Month High</button>
      <button id="rsh-btn-both" class="mode-btn" onclick="setRshMode('both')">Both (RS + Near High)</button>
    </div>

    <div class="cm-controls no-print">
      <div class="cm-field" id="rsh-rs-wrap">
        <label for="rsh-rs">RS Rating &ge;</label>
        <input type="number" id="rsh-rs" class="cm-input" value="80" min="1" max="99" step="1" onchange="runRshScanner()">
      </div>
      <div class="cm-field" id="rsh-pct-wrap" style="display:none;">
        <label for="rsh-pct">Within % of High</label>
        <input type="number" id="rsh-pct" class="cm-input" value="10" min="0" max="100" step="1" onchange="runRshScanner()">
      </div>
      <div class="cm-field" id="rsh-mo-wrap" style="display:none;">
        <label for="rsh-mo">Months (1&ndash;12)</label>
        <input type="number" id="rsh-mo" class="cm-input" value="1" min="1" max="12" step="1" onchange="runRshScanner()">
      </div>
      <button class="cm-apply-btn" onclick="runRshScanner()">Scan</button>
    </div>

    <div id="rsh-tv-fallback" class="no-print"></div>
    <div id="rsh-summary" class="muted small" style="margin-bottom:4px;"></div>
    <table>
      <thead>
        <tr>
          <th class="no-print" style="width:26px;"><input type="checkbox" id="rsh-select-all" class="grp-chk" title="Select All" onchange="toggleSelectAll('rsh-tbody', this.checked)"></th>
          <th>#</th><th>Industry</th><th>Passing</th><th>Participation</th><th class="right">%</th><th>Week</th><th class="right">Med RS</th>
        </tr>
      </thead>
      <tbody id="rsh-tbody"></tbody>
    </table>
  </div>

  <div class="grid-3">{movers_cards}</div>

  <div class="card">
    <h2>Plan for next week</h2>
    <ul class="muted small">
      <li>Adjust position sizing to match the current S&amp;P 500 20-DMA regime ({sp_row['Streak']})</li>
      <li>Focus only on top-ranked US industries and liquid leaders from the focus list</li>
      <li>Keep FOMO in check by staying inside the defined universe</li>
    </ul>
  </div>
</div>

<script>
const GROUP_STOCKS = {group_stocks_json};
const GROUP_META = {group_meta_json};
let CM_RESULTS = {{}};
let RSH_MODE = 'rs';
let RSH_RESULTS = {{}};
let ACTIVE_EMA_TAB = 'leading';

function fmtMcapJs(m) {{
  if (m >= 1000) return '$' + (m / 1000).toFixed(1) + 'B';
  return '$' + Math.round(m).toLocaleString() + 'M';
}}

function toggleSelectAll(tbodyId, checked) {{
  const tbody = document.getElementById(tbodyId);
  if (!tbody) return;
  tbody.querySelectorAll('input.row-chk').forEach(chk => {{
    chk.checked = checked;
  }});
}}

function copyTextWithFallback(btn, text, fallbackId, defaultLabel) {{
  if (!text) return;
  const markCopied = () => {{
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = defaultLabel, 1600);
  }};

  const showFallback = () => {{
    const wrap = document.getElementById(fallbackId);
    if (!wrap) return;
    let box = wrap.querySelector('.tv-copy-box');
    if (!box) {{
      box = document.createElement('input');
      box.type = 'text';
      box.readOnly = true;
      box.className = 'tv-copy-box';
      box.style.cssText = 'width:100%;margin-top:8px;margin-bottom:6px;padding:7px 10px;background:#0b0c0e;color:#22c55e;border:1px solid #22c55e;border-radius:6px;font-size:12px;font-family:monospace;outline:none;';
      box.onclick = (e) => {{ e.stopPropagation(); box.select(); }};
      wrap.appendChild(box);
    }}
    box.value = text;
    box.focus();
    box.select();
    btn.textContent = 'Press Ctrl+C';
    setTimeout(() => btn.textContent = defaultLabel, 2500);
  }};

  if (navigator.clipboard && window.isSecureContext && window.self === window.top) {{
    navigator.clipboard.writeText(text).then(markCopied).catch(showFallback);
  }} else {{
    showFallback();
  }}
}}

function copySelectedTV(btn, tbodyId, sourceType, fallbackId) {{
  const tbody = document.getElementById(tbodyId);
  if (!tbody) return;
  const checkedBoxes = tbody.querySelectorAll('input.row-chk:checked');
  const defaultLabel = 'Copy Selected TV';

  if (checkedBoxes.length === 0) {{
    btn.textContent = 'Tick groups first';
    setTimeout(() => btn.textContent = defaultLabel, 1600);
    return;
  }}

  const parts = [];
  checkedBoxes.forEach(chk => {{
    const theme = chk.dataset.theme;
    let passing = [];
    if (sourceType === 'cm') {{
      passing = CM_RESULTS[theme] || [];
    }} else if (sourceType === 'rsh') {{
      passing = RSH_RESULTS[theme] || [];
    }} else if (sourceType === 'cw') {{
      passing = (GROUP_STOCKS[theme] || []).filter(s => s.cw);
    }} else if (sourceType === 'leading' || sourceType === 'mediocre' || sourceType === 'lagging') {{
      passing = (GROUP_STOCKS[theme] || []).filter(s => s.ema === sourceType);
    }}
    if (passing.length > 0) {{
      parts.push('###' + theme.replace(/,/g, '') + ',' + passing.map(s => s.tv || s.symbol).join(','));
    }}
  }});

  copyTextWithFallback(btn, parts.join(','), fallbackId, defaultLabel);
}}

function copySelectedEmaTV(btn) {{
  const tbodyId = 'ema-tbody-' + ACTIVE_EMA_TAB;
  copySelectedTV(btn, tbodyId, ACTIVE_EMA_TAB, 'ema-tv-fallback');
}}

function setRshMode(mode) {{
  RSH_MODE = mode;
  ['rs', 'high', 'both'].forEach(m => {{
    const btn = document.getElementById('rsh-btn-' + m);
    if (btn) btn.classList.toggle('active', m === mode);
  }});
  document.getElementById('rsh-rs-wrap').style.display = (mode === 'rs' || mode === 'both') ? 'flex' : 'none';
  document.getElementById('rsh-pct-wrap').style.display = (mode === 'high' || mode === 'both') ? 'flex' : 'none';
  document.getElementById('rsh-mo-wrap').style.display = (mode === 'high' || mode === 'both') ? 'flex' : 'none';
  runRshScanner();
}}

function runRshScanner() {{
  let minRs = parseFloat(document.getElementById('rsh-rs').value);
  let maxDist = parseFloat(document.getElementById('rsh-pct').value);
  let months = parseInt(document.getElementById('rsh-mo').value, 10);

  if (isNaN(minRs)) minRs = 80;
  if (isNaN(maxDist) || maxDist < 0) maxDist = 10;
  if (isNaN(months) || months < 1) months = 1;
  if (months > 12) months = 12;
  document.getElementById('rsh-mo').value = months;

  const selAll = document.getElementById('rsh-select-all');
  if (selAll) selAll.checked = false;

  RSH_RESULTS = {{}};
  const ranked = [];
  let totalPassing = 0;

  for (const [theme, stocks] of Object.entries(GROUP_STOCKS)) {{
    const passing = [];
    for (const s of stocks) {{
      const arr = s.c || [];
      const lastC = arr.length ? arr[arr.length - 1] : null;
      const mHigh = (s.mh && s.mh.length >= months) ? s.mh[months - 1] : null;
      const distPct = (lastC && mHigh && mHigh > 0) ? ((mHigh - lastC) / mHigh) * 100 : null;

      const passRs = s.rs >= minRs;
      const passHigh = (distPct !== null) && (distPct <= maxDist);

      const ok = (RSH_MODE === 'rs') ? passRs : (RSH_MODE === 'high' ? passHigh : (passRs && passHigh));
      if (ok) {{
        passing.push({{ ...s, distPct }});
      }}
    }}
    if (passing.length > 0) {{
      if (RSH_MODE === 'high') {{
        passing.sort((a, b) => (a.distPct - b.distPct) || (b.rs - a.rs));
      }} else {{
        passing.sort((a, b) => (b.rs - a.rs) || (b.wk - a.wk));
      }}
      RSH_RESULTS[theme] = passing;
      totalPassing += passing.length;
      const meta = GROUP_META[theme] || {{ week: 0, rs: 0, stocks: stocks.length }};
      ranked.push({{
        theme,
        count: passing.length,
        total: stocks.length,
        pct: Math.round((passing.length / stocks.length) * 100),
        week: meta.week,
        rs: meta.rs
      }});
    }}
  }}

  ranked.sort((a, b) => (b.count - a.count) || (b.pct - a.pct) || (b.rs - a.rs));

  const desc = RSH_MODE === 'rs'
    ? `RS Rating &ge; <b>${{minRs}}</b>`
    : (RSH_MODE === 'high'
      ? `within <b>${{maxDist}}%</b> of <b>${{months}}M High</b>`
      : `RS &ge; <b>${{minRs}}</b> AND within <b>${{maxDist}}%</b> of <b>${{months}}M High</b>`);

  document.getElementById('rsh-summary').innerHTML =
    `<strong style="color:#22c55e;">${{totalPassing}}</strong> stocks across <b>${{ranked.length}}</b> industries match (${{desc}})`;

  const tbody = document.getElementById('rsh-tbody');
  if (ranked.length === 0) {{
    tbody.innerHTML = '<tr><td colspan="8" class="muted">No stocks match the selected criteria.</td></tr>';
    return;
  }}

  tbody.innerHTML = ranked.map((r, i) => {{
    const rowId = `rsh-drawer-${{i}}`;
    const wkCls = r.week > 0 ? 'pos' : (r.week < 0 ? 'neg' : 'neu');
    const wkStr = (r.week > 0 ? '+' : '') + r.week.toFixed(1) + '%';
    const safeTheme = r.theme.replace(/"/g, '&quot;');
    return `
      <tr class="clickable-row" data-theme="${{safeTheme}}" onclick="toggleRshDrawer('${{rowId}}', this.dataset.theme, ${{months}})">
        <td class="no-print" onclick="event.stopPropagation();"><input type="checkbox" class="grp-chk row-chk" data-theme="${{safeTheme}}"></td>
        <td class="muted">${{i + 1}}</td>
        <td><span class="chevron" id="chev-${{rowId}}">&#9656;</span> <b>${{r.theme}}</b></td>
        <td><b class="pos">${{r.count}}</b> <span class="muted">/ ${{r.total}}</span></td>
        <td><div class="mini-bar-wrap"><div class="mini-bar" style="width:${{r.pct}}%;"></div></div></td>
        <td class="right">${{r.pct}}%</td>
        <td><span class="${{wkCls}}">${{wkStr}}</span></td>
        <td class="right">${{r.rs}}</td>
      </tr>
      <tr id="${{rowId}}" class="drawer-row no-print" style="display:none;"><td colspan="8" class="drawer-cell"></td></tr>`;
  }}).join('');
}}

function toggleRshDrawer(rowId, themeName, months) {{
  const row = document.getElementById(rowId);
  const chev = document.getElementById('chev-' + rowId);
  if (!row) return;
  const isOpen = row.style.display !== 'none';
  if (isOpen) {{
    row.style.display = 'none';
    if (chev) chev.classList.remove('open');
    return;
  }}
  row.style.display = 'table-row';
  if (chev) chev.classList.add('open');

  const passing = RSH_RESULTS[themeName] || [];
  const total = (GROUP_STOCKS[themeName] || []).length;
  const tvString = passing.length
    ? '###' + themeName.replace(/,/g, '') + ',' + passing.map(s => s.tv || s.symbol).join(',')
    : '';
  row.dataset.tv = tvString;

  const pillsHtml = passing.map(s => {{
    const wkCls = s.wk >= 0 ? 'pos' : 'neg';
    const wkStr = (s.wk >= 0 ? '+' : '') + s.wk.toFixed(1) + '%';
    const distTag = (s.distPct !== null)
      ? `<span class="pill-tag">-${{Math.max(0, s.distPct).toFixed(1)}}% off ${{months}}M H</span>`
      : '';
    return `
      <div class="stock-pill pass">
        <span class="pill-sym">${{s.symbol}}</span>
        <span class="pill-rs">RS ${{s.rs}}</span>
        <span class="${{wkCls}}">${{wkStr}}</span>
        ${{distTag}}
      </div>`;
  }}).join('');

  row.querySelector('.drawer-cell').innerHTML = `
    <div class="drawer-header">
      <div class="drawer-summary">
        <strong>${{passing.length}}</strong> of ${{total}} stocks in <b>${{themeName}}</b>
      </div>
      <div class="drawer-controls">
        <button class="copy-btn" onclick="event.stopPropagation(); copyTV(this, '${{rowId}}')">Copy TV</button>
      </div>
    </div>
    <div class="pill-grid">${{pillsHtml}}</div>`;
}}

function setCmPreset(pct, days) {{
  document.getElementById('cm-pct').value = pct;
  document.getElementById('cm-days').value = days;
  runCustomMomentum();
}}

function runCustomMomentum() {{
  const minPct = parseFloat(document.getElementById('cm-pct').value);
  const maxPctRaw = document.getElementById('cm-max-pct').value.trim();
  const maxPct = maxPctRaw === '' ? Infinity : parseFloat(maxPctRaw);
  let days = parseInt(document.getElementById('cm-days').value, 10);
  const nearPctRaw = document.getElementById('cm-near-pct').value.trim();
  const maxDist = nearPctRaw === '' ? Infinity : parseFloat(nearPctRaw);
  let months = parseInt(document.getElementById('cm-near-mo').value, 10);
  const minMcap = parseFloat(document.getElementById('cm-mcap-min').value) || 0;
  const maxMcap = parseFloat(document.getElementById('cm-mcap-max').value) || 1e9;

  if (isNaN(days) || days < 1) days = 1;
  if (days > 60) days = 60;
  document.getElementById('cm-days').value = days;

  if (isNaN(months) || months < 1) months = 1;
  if (months > 12) months = 12;
  document.getElementById('cm-near-mo').value = months;

  const selAll = document.getElementById('cm-select-all');
  if (selAll) selAll.checked = false;

  const pctThresh = isNaN(minPct) ? -1e9 : minPct;
  const maxThresh = isNaN(maxPct) ? Infinity : maxPct;
  const distThresh = isNaN(maxDist) ? Infinity : maxDist;

  CM_RESULTS = {{}};
  const ranked = [];
  let totalPassing = 0;

  for (const [theme, stocks] of Object.entries(GROUP_STOCKS)) {{
    const passing = [];
    for (const s of stocks) {{
      if (s.mcap < minMcap || s.mcap > maxMcap) continue;
      const arr = s.c || [];
      if (arr.length <= days) continue;
      const lastC = arr[arr.length - 1];
      const prevC = arr[arr.length - 1 - days];
      if (!lastC || !prevC || prevC <= 0) continue;
      const ret = ((lastC / prevC) - 1) * 100;
      if (ret < pctThresh || ret > maxThresh) continue;

      const mHigh = (s.mh && s.mh.length >= months) ? s.mh[months - 1] : null;
      const distPct = (lastC && mHigh && mHigh > 0) ? ((mHigh - lastC) / mHigh) * 100 : null;
      if (distThresh !== Infinity && (distPct === null || distPct > distThresh)) continue;

      passing.push({{ ...s, cmRet: ret, distPct }});
    }}
    if (passing.length > 0) {{
      passing.sort((a, b) => b.cmRet - a.cmRet);
      CM_RESULTS[theme] = passing;
      totalPassing += passing.length;
      const meta = GROUP_META[theme] || {{ week: 0, rs: 0, stocks: stocks.length }};
      ranked.push({{
        theme,
        count: passing.length,
        total: stocks.length,
        pct: Math.round((passing.length / stocks.length) * 100),
        week: meta.week,
        rs: meta.rs
      }});
    }}
  }}

  ranked.sort((a, b) => (b.count - a.count) || (b.pct - a.pct) || (b.rs - a.rs));

  const gainLabel = maxThresh === Infinity
    ? `&ge; <b>${{pctThresh}}%</b>`
    : `<b>${{pctThresh}}%</b> to <b>${{maxThresh}}%</b>`;
  const highLabel = distThresh === Infinity
    ? ''
    : ` &amp; within <b>${{distThresh}}%</b> of <b>${{months}}M High</b>`;

  const sumEl = document.getElementById('cm-summary');
  sumEl.innerHTML = `<strong style="color:#22c55e;">${{totalPassing}}</strong> stocks across <b>${{ranked.length}}</b> industries gained ${{gainLabel}} in <b>${{days}}D</b>${{highLabel}} (MCap $${{minMcap.toLocaleString()}}M&ndash;$${{maxMcap.toLocaleString()}}M)`;

  const tbody = document.getElementById('cm-tbody');
  if (ranked.length === 0) {{
    tbody.innerHTML = '<tr><td colspan="8" class="muted">No stocks match the current filter criteria. Try widening your Gain % or Within % of High range.</td></tr>';
    return;
  }}

  tbody.innerHTML = ranked.map((r, i) => {{
    const rowId = `cm-drawer-${{i}}`;
    const wkCls = r.week > 0 ? 'pos' : (r.week < 0 ? 'neg' : 'neu');
    const wkStr = (r.week > 0 ? '+' : '') + r.week.toFixed(1) + '%';
    const safeTheme = r.theme.replace(/"/g, '&quot;');
    return `
      <tr class="clickable-row" data-theme="${{safeTheme}}" onclick="toggleCmDrawer('${{rowId}}', this.dataset.theme, ${{days}}, ${{months}})">
        <td class="no-print" onclick="event.stopPropagation();"><input type="checkbox" class="grp-chk row-chk" data-theme="${{safeTheme}}"></td>
        <td class="muted">${{i + 1}}</td>
        <td><span class="chevron" id="chev-${{rowId}}">&#9656;</span> <b>${{r.theme}}</b></td>
        <td><b class="pos">${{r.count}}</b> <span class="muted">/ ${{r.total}}</span></td>
        <td><div class="mini-bar-wrap"><div class="mini-bar" style="width:${{r.pct}}%;"></div></div></td>
        <td class="right">${{r.pct}}%</td>
        <td><span class="${{wkCls}}">${{wkStr}}</span></td>
        <td class="right">${{r.rs}}</td>
      </tr>
      <tr id="${{rowId}}" class="drawer-row no-print" style="display:none;"><td colspan="8" class="drawer-cell"></td></tr>`;
  }}).join('');
}}

function toggleCmDrawer(rowId, themeName, days, months) {{
  const row = document.getElementById(rowId);
  const chev = document.getElementById('chev-' + rowId);
  if (!row) return;
  const isOpen = row.style.display !== 'none';
  if (isOpen) {{
    row.style.display = 'none';
    if (chev) chev.classList.remove('open');
    return;
  }}
  row.style.display = 'table-row';
  if (chev) chev.classList.add('open');

  const passing = CM_RESULTS[themeName] || [];
  const total = (GROUP_STOCKS[themeName] || []).length;
  const tvString = passing.length
    ? '###' + themeName.replace(/,/g, '') + ',' + passing.map(s => s.tv || s.symbol).join(',')
    : '';
  row.dataset.tv = tvString;

  const pillsHtml = passing.map(s => {{
    const distTag = (s.distPct !== null)
      ? `<span class="pill-tag">-${{Math.max(0, s.distPct).toFixed(1)}}% off ${{months}}M H</span>`
      : '';
    return `
      <div class="stock-pill pass">
        <span class="pill-sym">${{s.symbol}}</span>
        <span class="pos">+${{s.cmRet.toFixed(1)}}% (${{days}}D)</span>
        <span class="pill-rs">RS ${{s.rs}}</span>
        ${{distTag}}
        <span class="muted small">${{fmtMcapJs(s.mcap)}}</span>
      </div>`;
  }}).join('');

  row.querySelector('.drawer-cell').innerHTML = `
    <div class="drawer-header">
      <div class="drawer-summary">
        <strong>${{passing.length}}</strong> of ${{total}} stocks in <b>${{themeName}}</b>
      </div>
      <div class="drawer-controls">
        <button class="copy-btn" onclick="event.stopPropagation(); copyTV(this, '${{rowId}}')">Copy TV</button>
      </div>
    </div>
    <div class="pill-grid">${{pillsHtml}}</div>`;
}}

function switchEmaTab(tab) {{
  ACTIVE_EMA_TAB = tab;
  ['leading', 'mediocre', 'lagging'].forEach(t => {{
    const panel = document.getElementById('ema-panel-' + t);
    const btn = document.getElementById('ema-btn-' + t);
    if (panel) panel.style.display = (t === tab) ? 'block' : 'none';
    if (btn) btn.className = 'ema-tab-btn';
  }});
  const activeBtn = document.getElementById('ema-btn-' + tab);
  if (activeBtn) {{
    const cls = tab === 'leading' ? 'active-lead' : (tab === 'mediocre' ? 'active-med' : 'active-lag');
    activeBtn.classList.add(cls);
  }}
}}

function toggleRotationMore(btn) {{
  const expanded = btn.dataset.expanded === 'true';
  document.querySelectorAll('.rot-extra-row').forEach(tr => {{
    tr.style.display = expanded ? 'none' : '';
  }});
  if (expanded) {{
    document.querySelectorAll('.rot-extra-drawer').forEach(tr => {{ tr.style.display = 'none'; }});
    document.querySelectorAll('.rot-extra-row .chevron').forEach(ch => {{ ch.classList.remove('open'); }});
  }}
  btn.dataset.expanded = expanded ? 'false' : 'true';
  btn.innerHTML = expanded ? btn.dataset.moreLabel : 'Show Less &#9652;';
}}

function toggleDrawer(rowId, themeName, defaultFilter) {{
  const row = document.getElementById(rowId);
  const chev = document.getElementById('chev-' + rowId);
  if (!row) return;
  const isOpen = row.style.display !== 'none';
  if (isOpen) {{
    row.style.display = 'none';
    if (chev) chev.classList.remove('open');
    return;
  }}
  row.dataset.theme = themeName;
  row.style.display = 'table-row';
  if (chev) chev.classList.add('open');
  renderDrawer(rowId, defaultFilter);
}}

function renderDrawer(rowId, filterMode) {{
  const row = document.getElementById(rowId);
  const themeName = row.dataset.theme;
  const cell = row.querySelector('.drawer-cell');
  const stocks = GROUP_STOCKS[themeName] || [];

  const filtered = stocks.filter(s => {{
    if (filterMode === 'leading') return s.ema === 'leading';
    if (filterMode === 'mediocre') return s.ema === 'mediocre';
    if (filterMode === 'lagging') return s.ema === 'lagging';
    if (filterMode === 'cw') return s.cw;
    if (filterMode === 'above20') return s.above20;
    if (filterMode === 'above50') return s.above50;
    if (filterMode === 'rs80') return s.rs >= 80;
    return true;
  }});

  const labelMap = {{
    leading: 'Leading (Close > 21 & 9>21>50 EMA)',
    mediocre: 'Mediocre (Everything Else)',
    lagging: 'Lagging (Close < 21 & 50>21>9 EMA)',
    cw: 'Combined Winner',
    above20: 'above 20-DMA',
    above50: 'above 50-DMA',
    rs80: 'with RS >= 80',
    all: 'all US stocks (>= $1B)'
  }};

  const pillsHtml = filtered.length
    ? filtered.map(s => {{
        const wkCls = s.wk >= 0 ? 'pos' : 'neg';
        const wkStr = (s.wk >= 0 ? '+' : '') + s.wk.toFixed(1) + '%';
        const passCls = (s.ema === 'leading' || s.cw || (s.above20 && s.rs >= 70)) ? 'pass' : '';
        const emaBadge = s.ema === 'leading'
          ? '<span class="pill-tag">LEAD</span>'
          : (s.ema === 'lagging' ? '<span class="pill-tag lag">LAG</span>' : '<span class="pill-tag warn">MED</span>');
        return `
          <div class="stock-pill ${{passCls}}">
            <span class="pill-sym">${{s.symbol}}</span>
            <span class="pill-rs">RS ${{s.rs}}</span>
            <span class="${{wkCls}}">${{wkStr}}</span>
            ${{emaBadge}}
            <span class="pill-tag ${{s.cw ? '' : 'off'}}">CW</span>
            <span class="pill-tag ${{s.above20 ? '' : 'off'}}">20D</span>
            <span class="pill-tag ${{s.above50 ? '' : 'off'}}">50D</span>
          </div>`;
      }}).join('')
    : '<span class="muted small">No stocks in this industry match the selected filter.</span>';

  const tvString = filtered.length
    ? '###' + themeName.replace(/,/g, '') + ',' + filtered.map(s => s.tv || s.symbol).join(',')
    : '';
  row.dataset.tv = tvString;

  cell.innerHTML = `
    <div class="drawer-header">
      <div class="drawer-summary">
        <strong>${{filtered.length}}</strong> of ${{stocks.length}} stocks in <b>${{themeName}}</b> (${{labelMap[filterMode]}})
      </div>
      <div class="drawer-controls">
        <button class="filter-btn ${{filterMode === 'leading' ? 'active' : ''}}" onclick="event.stopPropagation(); renderDrawer('${{rowId}}', 'leading')">Leading</button>
        <button class="filter-btn ${{filterMode === 'mediocre' ? 'active' : ''}}" onclick="event.stopPropagation(); renderDrawer('${{rowId}}', 'mediocre')">Mediocre</button>
        <button class="filter-btn ${{filterMode === 'lagging' ? 'active' : ''}}" onclick="event.stopPropagation(); renderDrawer('${{rowId}}', 'lagging')">Lagging</button>
        <button class="filter-btn ${{filterMode === 'cw' ? 'active' : ''}}" onclick="event.stopPropagation(); renderDrawer('${{rowId}}', 'cw')">Combined Winner</button>
        <button class="filter-btn ${{filterMode === 'above20' ? 'active' : ''}}" onclick="event.stopPropagation(); renderDrawer('${{rowId}}', 'above20')">Above 20-DMA</button>
        <button class="filter-btn ${{filterMode === 'above50' ? 'active' : ''}}" onclick="event.stopPropagation(); renderDrawer('${{rowId}}', 'above50')">Above 50-DMA</button>
        <button class="filter-btn ${{filterMode === 'rs80' ? 'active' : ''}}" onclick="event.stopPropagation(); renderDrawer('${{rowId}}', 'rs80')">RS &ge; 80</button>
        <button class="filter-btn ${{filterMode === 'all' ? 'active' : ''}}" onclick="event.stopPropagation(); renderDrawer('${{rowId}}', 'all')">All (${{stocks.length}})</button>
        <button class="copy-btn" onclick="event.stopPropagation(); copyTV(this, '${{rowId}}')">Copy TV</button>
      </div>
    </div>
    <div class="pill-grid">${{pillsHtml}}</div>`;
}}

function copyTV(btn, rowId) {{
  const row = document.getElementById(rowId);
  const text = row?.dataset.tv || '';
  if (!text) return;

  const markCopied = () => {{
    const orig = btn.textContent;
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = orig, 1400);
  }};

  const showInlineBox = () => {{
    const cell = row.querySelector('.drawer-cell');
    let box = cell.querySelector('.tv-copy-box');
    if (!box) {{
      box = document.createElement('input');
      box.type = 'text';
      box.readOnly = true;
      box.className = 'tv-copy-box';
      box.style.cssText = 'width:100%;margin-top:10px;padding:7px 10px;background:#0b0c0e;color:#22c55e;border:1px solid #22c55e;border-radius:6px;font-size:12px;font-family:monospace;outline:none;';
      box.onclick = (e) => {{ e.stopPropagation(); box.select(); }};
      cell.appendChild(box);
    }}
    box.value = text;
    box.focus();
    box.select();
    btn.textContent = 'Press Ctrl+C';
    setTimeout(() => btn.textContent = 'Copy TV', 2500);
  }};

  if (navigator.clipboard && window.isSecureContext && window.self === window.top) {{
    navigator.clipboard.writeText(text).then(markCopied).catch(showInlineBox);
  }} else {{
    showInlineBox();
  }}
}}

document.addEventListener('DOMContentLoaded', () => {{
  runCustomMomentum();
  runRshScanner();
}});
</script>
</body>
</html>"""
    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Saved {OUTPUT_HTML}")

    try:
        from weasyprint import HTML
        HTML(OUTPUT_HTML).write_pdf(OUTPUT_PDF)
        print(f"Saved {OUTPUT_PDF}")
    except Exception:
        print("Tip: Open index.html in Chrome/Edge and press Ctrl+P -> Save as PDF (with Background Graphics enabled).")


def main():
    df = load_database(CSV_PATH)
    stock_closes, stock_highs, stock_volumes = fetch_ohlcv(df["YF_Ticker"].tolist())
    idx_closes, _, _ = fetch_ohlcv(list(INDICES.values()))

    as_of_date = stock_closes.index[-1].strftime("%d %b %Y").upper()
    idx_df = compute_index_metrics(idx_closes, stock_closes)
    breadth = compute_breadth(stock_closes)
    gdf, strong_themes, top_movers, group_stocks_map, rot_in, rot_out, cw_df, ema_tabs = compute_groups_and_themes(
        df, stock_closes, stock_highs, stock_volumes
    )
    render_html(idx_df, breadth, gdf, strong_themes, top_movers, group_stocks_map, rot_in, rot_out, cw_df, ema_tabs, as_of_date)


if __name__ == "__main__":
    main()
