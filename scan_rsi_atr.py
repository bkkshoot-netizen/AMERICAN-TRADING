import json
import os
import time
import warnings
import gspread
from google.oauth2.service_account import Credentials
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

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

# ตั้งค่า Google Sheets (ใช้ SPREADSHEET_ID จะแม่นยำที่สุด)
SPREADSHEET_ID = "YOUR_GOOGLE_SHEET_ID_HERE"
SERVICE_ACCOUNT_FILE = "service_account.json"

KEY_COLS = ["Symbol", "Signal_Date", "Status"]

TARGET_TICKERS = [
    "ABNB", "CBOE", "CEG", "DUK", "EIX", "ES", "EXC", "EXPD", "EXPE", "FE",
    "FOXA", "GEHC", "HLT", "KMI", "LYV", "NCLH", "NSC", "O", "PH", "PSA",
    "SNPS", "SO", "SYY", "TJX", "TRGP", "VRSN", "WAB", "WM",
]


def get_gsheet_client() -> gspread.Client:
  scopes = [
      "https://www.googleapis.com/auth/spreadsheets",
      "https://www.googleapis.com/auth/drive",
  ]
  # รองรับทั้งการอ่านจาก Environment Variable (สำหรับ GitHub Actions) และไฟล์ในเครื่อง
  creds_json = os.environ.get("GCP_SERVICE_ACCOUNT_JSON")
  if creds_json:
    info = json.loads(creds_json)
    creds = Credentials.from_service_account_info(info, scopes=scopes)
  else:
    creds = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=scopes)
  return gspread.authorize(creds)


def get_or_create_worksheet(sh: gspread.Spreadsheet, title: str, rows: int = 100, cols: int = 20) -> gspread.Worksheet:
  try:
    return sh.worksheet(title)
  except gspread.WorksheetNotFound:
    return sh.add_worksheet(title=title, rows=rows, cols=cols)


def df_to_worksheet(ws: gspread.Worksheet, df: pd.DataFrame) -> None:
  ws.clear()
  if df.empty:
    return
  clean_df = df.fillna("")
  values = [clean_df.columns.tolist()] + clean_df.astype(str).values.tolist()
  ws.update(values, value_input_option="USER_ENTERED")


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


def make_key_series(df: pd.DataFrame) -> pd.Series:
  if df.empty:
    return pd.Series(dtype=str)
  return (
      df["Symbol"].astype(str).str.strip()
      + "|"
      + df["Signal_Date"].astype(str).str.strip()
      + "|"
      + df["Status"].astype(str).str.strip()
  )


def update_old_and_new_gsheets(current_df: pd.DataFrame, spreadsheet_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
  gc = get_gsheet_client()
  sh = gc.open_by_key(spreadsheet_id)

  ws_old = get_or_create_worksheet(sh, "Old")
  ws_new = get_or_create_worksheet(sh, "New")

  prev_saved_df = pd.DataFrame()
  try:
    records = ws_old.get_all_records()
    if records:
      prev_saved_df = pd.DataFrame(records)
  except Exception as e:
    print(f"คำเตือน: อ่านชีต Old เดิมไม่ได้ ({e}) จะถือว่ายังไม่มีข้อมูลเก่า")

  if current_df.empty:
    new_df = pd.DataFrame(columns=prev_saved_df.columns if not prev_saved_df.empty else None)
  elif prev_saved_df.empty or not set(KEY_COLS).issubset(prev_saved_df.columns):
    new_df = current_df.copy()
  else:
    old_keys = set(make_key_series(prev_saved_df))
    curr_keys = make_key_series(current_df)
    new_df = current_df[~curr_keys.isin(old_keys)].copy()

  old_df = current_df.copy()

  df_to_worksheet(ws_old, old_df)
  df_to_worksheet(ws_new, new_df)

  return old_df, new_df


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
          threads=True,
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
    current_df = pd.DataFrame()
    print("\nไม่พบหุ้นที่เข้าเกณฑ์ในรอบนี้")
  else:
    current_df = pd.DataFrame(hits).sort_values(
        by=["Status", "Signal_Date", "Now_Ret_%"], ascending=[True, False, False]
    ).reset_index(drop=True)

    print("\n" + "=" * 115)
    print(f"ผลสแกนรอบปัจจุบัน (พบ {len(current_df)} หุ้น)")
    print("=" * 115)
    print(current_df.to_string(index=False))

  old_df, new_df = update_old_and_new_gsheets(current_df, SPREADSHEET_ID)

  print("\nอัปเดต Google Sheets เรียบร้อยแล้ว:")
  print(f"  - แท็บ 'Old' : แทนที่ด้วยผลสแกนรอบปัจจุบันทั้งหมด ({len(old_df)} แถว)")
  print(f"  - แท็บ 'New' : รายการใหม่ที่ยังไม่เคยมีในชุดก่อนหน้า ({len(new_df)} แถว)")
  if not new_df.empty:
    print("\nรายการในแท็บ 'New':")
    print(new_df.to_string(index=False))


if __name__ == "__main__":
  main()
