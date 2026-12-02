import json
import os
import tempfile
import time
import warnings
import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# แยกโฟลเดอร์ cache ของ yfinance เพื่อลดโอกาสเกิด 'database is locked'
YF_CACHE_DIR = os.path.join(tempfile.gettempdir(), "yfinance_cache")
os.makedirs(YF_CACHE_DIR, exist_ok=True)
if hasattr(yf, "set_tz_cache_location"):
  yf.set_tz_cache_location(YF_CACHE_DIR)

# ==========================================
# 1. ตั้งค่าการสแกนหุ้นตามรายการที่กำหนด (TF Day)
# ==========================================
PERIOD = "1y"
RECENT_BUY_DAYS = 5
ONLY_NEW_BUY = False
MAX_HOLD_BARS = 60

RSI_LEN = 14
RSI_OVS_LEVEL = 30.0
ATR_LEN = 14
SL_ATR_MULT = 2.5
TP_ATR_MULT = 8.0

# ชีต 'old' = ผลสแกนทั้งหมดของรอบล่าสุด | ชีต 'new' = รายการใหม่ที่ไม่มีใน 'old' รอบก่อน
OLD_SHEET_NAME = os.environ.get("OLD_SHEET_NAME", "Old America")
NEW_SHEET_NAME = os.environ.get("NEW_SHEET_NAME", "New America")

APPS_SCRIPT_WEB_APP_URL = os.environ.get(
    "APPS_SCRIPT_WEB_APP_URL",
    "https://script.google.com/macros/s/YOUR_DEPLOYMENT_ID/exec",
)

HEADERS_ORDER = [
    "Symbol", "Status", "Signal_Date", "Bars_Held",
    "Last_Close", "Entry", "SL", "TP",
    "SL_%", "TP_%", "RR", "Now_Ret_%", "RSI14",
]

TARGET_TICKERS = [
    "ABNB", "CBOE", "CEG", "DUK", "EIX", "ES", "EXC", "EXPD", "EXPE", "FE",
    "FOXA", "GEHC", "HLT", "KMI", "LYV", "NCLH", "NSC", "O", "PH", "PSA",
    "SNPS", "SO", "SYY", "TJX", "TRGP", "VRSN", "WAB", "WM",
]


def get_target_symbols() -> list[str]:
  return sorted(
      list(set(sym.strip().replace(".", "-") for sym in TARGET_TICKERS if sym.strip()))
  )


def calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
  delta = close.diff()
  gain = delta.clip(lower=0.0)
  loss = -delta.clip(upper=0.0)
  avg_gain = gain.ewm(alpha=1.0 / length, adjust=False).mean()
  avg_loss = loss.ewm(alpha=1.0 / length, adjust=False).mean()
  rs = avg_gain / avg_loss.replace(0.0, np.nan)
  return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def calc_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
  prev_close = df["Close"].shift(1)
  tr1 = df["High"] - df["Low"]
  tr2 = (df["High"] - prev_close).abs()
  tr3 = (df["Low"] - prev_close).abs()
  tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
  return tr.ewm(alpha=1.0 / length, adjust=False).mean()


def extract_df(data: pd.DataFrame, sym: str, is_single: bool) -> pd.DataFrame:
  if data is None or data.empty:
    return pd.DataFrame()
  if isinstance(data.columns, pd.MultiIndex):
    if sym in data.columns.get_level_values(0):
      df = data[sym].copy()
    elif sym in data.columns.get_level_values(-1):
      df = data.xs(sym, axis=1, level=-1).copy()
    else:
      return pd.DataFrame()
  else:
    df = data.copy() if is_single else pd.DataFrame()

  req = {"High", "Low", "Close"}
  if not req.issubset(df.columns):
    return pd.DataFrame()
  return df.dropna(subset=["High", "Low", "Close"])


def scan_stock(sym: str, df: pd.DataFrame) -> dict | None:
  min_bars = max(RSI_LEN, ATR_LEN) + 5
  if len(df) < min_bars:
    return None

  closes = df["Close"].to_numpy(dtype=float)
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  dates = df.index

  rsi = calc_rsi(df["Close"], RSI_LEN).to_numpy(dtype=float)
  atr = calc_atr(df, ATR_LEN).to_numpy(dtype=float)

  in_trade = False
  entry_price = np.nan
  sl_price = np.nan
  tp_price = np.nan
  bars_held = 0
  last_buy_idx = -999
  last_buy_date = None

  n = len(df)
  for i in range(1, n):
    if in_trade:
      bars_held += 1
      hit_sl = lows[i] <= sl_price
      hit_tp = highs[i] >= tp_price
      time_exit = (not hit_sl) and (not hit_tp) and (bars_held >= MAX_HOLD_BARS)
      if hit_sl or hit_tp or time_exit:
        in_trade = False

    rsi_cross_up_ovs = (rsi[i - 1] <= RSI_OVS_LEVEL) and (rsi[i] > RSI_OVS_LEVEL)
    if (not in_trade) and rsi_cross_up_ovs and (not np.isnan(atr[i])) and atr[i] > 0:
      in_trade = True
      bars_held = 0
      entry_price = closes[i]
      sl_price = closes[i] - (atr[i] * SL_ATR_MULT)
      tp_price = closes[i] + (atr[i] * TP_ATR_MULT)
      last_buy_idx = i
      last_buy_date = dates[i]

  is_recent_buy = (n - 1 - last_buy_idx) < RECENT_BUY_DAYS
  if ONLY_NEW_BUY:
    if not is_recent_buy:
      return None
  elif not (in_trade or is_recent_buy):
    return None

  last_close = closes[-1]
  now_ret_pct = ((last_close - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
  sl_pct = ((sl_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
  tp_pct = ((tp_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
  rr = (tp_price - entry_price) / max(1e-9, entry_price - sl_price)

  status_parts = []
  if is_recent_buy:
    status_parts.append("NEW_BUY")
  if in_trade:
    status_parts.append("ACTIVE_HOLD")

  return {
      "Symbol": sym,
      "Status": "+".join(status_parts),
      "Signal_Date": last_buy_date.strftime("%Y-%m-%d") if last_buy_date is not None else "-",
      "Bars_Held": bars_held if in_trade else 0,
      "Last_Close": round(float(last_close), 2),
      "Entry": round(float(entry_price), 2),
      "SL": round(float(sl_price), 2),
      "TP": round(float(tp_price), 2),
      "SL_%": round(float(sl_pct), 2),
      "TP_%": round(float(tp_pct), 2),
      "RR": round(float(rr), 2),
      "Now_Ret_%": round(float(now_ret_pct), 2),
      "RSI14": round(float(rsi[-1]), 1),
  }


def send_to_apps_script(
    web_app_url: str,
    df: pd.DataFrame,
    old_sheet: str,
    new_sheet: str,
) -> dict:
  if not web_app_url or "YOUR_DEPLOYMENT_ID" in web_app_url:
    raise ValueError("กรุณาตั้งค่า APPS_SCRIPT_WEB_APP_URL ก่อนส่งข้อมูล")

  payload = {
      "old_sheet": old_sheet,
      "new_sheet": new_sheet,
      "headers": HEADERS_ORDER,
      "rows": df[HEADERS_ORDER].to_dict(orient="records") if not df.empty else [],
  }
  resp = requests.post(web_app_url, json=payload, timeout=60, allow_redirects=True)
  resp.raise_for_status()
  try:
    return resp.json()
  except json.JSONDecodeError:
    return {"raw_response": resp.text}


def main():
  symbols = get_target_symbols()
  hits = []
  batch_size = 50
  total = len(symbols)

  print(f"กำลังสแกนหุ้นที่กำหนด ({total} หุ้น, 1D, RSI(14)>{RSI_OVS_LEVEL}, SL={SL_ATR_MULT}x ATR, TP={TP_ATR_MULT}x ATR)...")
  for i in range(0, total, batch_size):
    batch = symbols[i : i + batch_size]
    print(f"ชุดที่ {i+1}-{min(i+batch_size, total)}/{total}...")

    try:
      data = yf.download(
          batch,
          period=PERIOD,
          interval="1d",
          group_by="ticker",
          auto_adjust=True,
          progress=False,
          threads=False,
      )
    except Exception as e:
      print(f"  -> Error: {e}")
      continue

    for sym in batch:
      df = extract_df(data, sym, len(batch) == 1)
      row = scan_stock(sym, df)
      if row is not None:
        hits.append(row)

    time.sleep(0.35)

  if not hits:
    current_df = pd.DataFrame(columns=HEADERS_ORDER)
    print("\nไม่พบหุ้นที่เข้าเกณฑ์ในรอบนี้")
  else:
    current_df = pd.DataFrame(hits).sort_values(
        by=["Status", "Signal_Date", "Now_Ret_%"], ascending=[True, False, False]
    ).reset_index(drop=True)

    print("\n" + "=" * 115)
    print(f"ผลสแกนทั้งหมดของรอบปัจจุบัน (พบ {len(current_df)} หุ้น)")
    print("=" * 115)
    print(current_df.to_string(index=False))

  result = send_to_apps_script(
      APPS_SCRIPT_WEB_APP_URL,
      current_df,
      OLD_SHEET_NAME,
      NEW_SHEET_NAME,
  )
  print("\nอัปเดตชีตผ่าน Apps Script เรียบร้อยแล้ว:", result)


if __name__ == "__main__":
  main()
