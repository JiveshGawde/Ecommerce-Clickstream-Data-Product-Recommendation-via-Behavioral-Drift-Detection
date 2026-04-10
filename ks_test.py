import duckdb
import numpy as np
from scipy import stats
from datetime import timedelta
import warnings
warnings.filterwarnings('ignore')

# ── CONFIG ────────────────────────────────────────────────────────────────────
FILE_PATH       = "2019-Dec.csv"   # ← change to your actual file path
MONTH_START     = "2019-12-01"
MONTH_END       = "2019-12-31"
WINDOW_SIZE     = 5                 # days per window
KS_ALPHA        = 0.05             # p-value threshold
PERSIST_DAYS    = 5                 # days drift must persist before flagging actual drift
# ──────────────────────────────────────────────────────────────────────────────

con = duckdb.connect()

# ── STEP 1: Pull daily purchase counts for January via SQL ────────────────────
daily_counts_query = f"""
    SELECT
        CAST(event_time AS DATE)   AS event_date,
        COUNT(*)                   AS total_purchases
    FROM read_csv_auto('{FILE_PATH}',
                       ignore_errors = true)
    WHERE event_type  = 'purchase'
      AND CAST(event_time AS DATE) BETWEEN '{MONTH_START}' AND '{MONTH_END}'
    GROUP BY event_date
    ORDER BY event_date
"""

df = con.execute(daily_counts_query).df()
con.close()

if df.empty:
    print("❌  No data found. Check FILE_PATH and date range.")
    exit()

dates  = df["event_date"].tolist()
counts = df["total_purchases"].tolist()
n      = len(dates)

print("=" * 65)
print("  PURCHASE RATE DRIFT DETECTION  —  January 2020")
print("=" * 65)
print(f"  Total days loaded : {n}")
print(f"  Window size       : {WINDOW_SIZE} days")
print(f"  KS α threshold    : {KS_ALPHA}")
print(f"  Persist threshold : {PERSIST_DAYS} consecutive flagged days")
print("=" * 65)

# ── STEP 2: Build baseline window (first 5 days) ──────────────────────────────
baseline_window = counts[:WINDOW_SIZE]
baseline_dates  = dates[:WINDOW_SIZE]

print(f"\n📦  BASELINE WINDOW  [{baseline_dates[0]}  →  {baseline_dates[-1]}]")
print(f"    Rates : {baseline_window}")
print(f"    Mean  : {np.mean(baseline_window):,.0f}   "
      f"Std : {np.std(baseline_window):,.0f}\n")

for i, (d, c) in enumerate(zip(baseline_dates, baseline_window)):
    print(f"  {d}  |  purchases: {c:>8,}  |  ✅ no drift  (baseline day {i+1}/{WINDOW_SIZE})")

# ── STEP 3: Slide through remaining days ──────────────────────────────────────
print(f"\n{'─'*65}")
print(f"  SLIDING WINDOW ANALYSIS  (baseline vs rolling {WINDOW_SIZE}-day windows)")
print(f"{'─'*65}\n")

status_log          = {}   # date → 'baseline' | 'potential' | 'actual'
consecutive_flagged = 0    # counts consecutive KS-flagged days
actual_drift_start  = None # date when actual drift was confirmed

for i in range(WINDOW_SIZE, n):

    # Current rolling window: the 5 days ending at day i
    start_idx      = max(0, i - WINDOW_SIZE + 1)
    current_window = counts[start_idx : i + 1]
    current_dates  = dates[start_idx  : i + 1]
    today          = dates[i]
    today_count    = counts[i]

    # KS test: baseline distribution vs current window distribution
    ks_stat, p_value = stats.ks_2samp(baseline_window, current_window)
    ks_flagged       = p_value < KS_ALPHA

    # ── Persistence logic ──────────────────────────────────────────────────
    if ks_flagged:
        consecutive_flagged += 1
    else:
        consecutive_flagged  = 0
        actual_drift_start   = None   # reset if it returns to normal

    if consecutive_flagged == 0:
        label  = "✅ no drift"
        status = "ok"

    elif consecutive_flagged < PERSIST_DAYS:
        label  = f"🚩 potential drift  (day {consecutive_flagged}/{PERSIST_DAYS} of persistence check)"
        status = "potential"
        if actual_drift_start is None:
            actual_drift_start = today

    else:
        if consecutive_flagged == PERSIST_DAYS:
            label = (f"🔴 ACTUAL DRIFT CONFIRMED  ← drift began ~{actual_drift_start}  "
                     f"| ⚠️  consider model retraining")
        else:
            label = f"🔴 drift persisting  (day {consecutive_flagged} since confirmation)"
        status = "actual"

    status_log[today] = status

    # ── Per-day print ──────────────────────────────────────────────────────
    print(f"  {today}  |  purchases: {today_count:>8,}  "
          f"|  KS p={p_value:.4f}  |  {label}")

# ── STEP 4: Summary ───────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print("  SUMMARY")
print(f"{'='*65}")

ok_days        = [d for d, s in status_log.items() if s == "ok"]
potential_days = [d for d, s in status_log.items() if s == "potential"]
actual_days    = [d for d, s in status_log.items() if s == "actual"]

print(f"  ✅  Stable days      : {len(ok_days) + WINDOW_SIZE}  "
      f"(includes {WINDOW_SIZE} baseline days)")
print(f"  🚩  Potential drift  : {len(potential_days)} days")
print(f"  🔴  Confirmed drift  : {len(actual_days)} days")

if actual_days:
    print(f"\n  ⚠️   Drift confirmed from : {actual_days[0]}")
    print(f"       Model trained on baseline [{baseline_dates[0]} → {baseline_dates[-1]}]")
    print(f"       is likely producing degraded outputs from this date onward.")
    print(f"       Recommendation: retrain on post-drift data.")
else:
    print(f"\n  ✅  No confirmed drift detected in January 2020.")

print(f"{'='*65}\n")