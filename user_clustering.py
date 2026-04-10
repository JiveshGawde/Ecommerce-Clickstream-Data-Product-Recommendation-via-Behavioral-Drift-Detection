import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ── CONFIG ────────────────────────────────────────────────────────────────────
FILE_PATTERN     = "2019-Dec.csv"   # ← update to your actual path
TRAIN_DATE       = "2019-12-01"
TEST_DATES       = [f"2019-12-{str(d).zfill(2)}" for d in range(2, 32)]
TRAIN_SPLIT      = 0.70                       # 70% of day 1 for training
N_CLUSTERS       = 4                          # adjust after elbow method
INERTIA_FLAG     = 1.30                       # flag if inertia > 130% of baseline
DIST_SHIFT_FLAG  = 0.20                       # flag if cluster share shifts > 20%
OOR_FLAG         = 0.15                       # flag if >15% users out of range
TOP_N_CATEGORIES = 10                         # top N categories to track as shares
RANDOM_STATE     = 42
# ──────────────────────────────────────────────────────────────────────────────

con = duckdb.connect()

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — SQL FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_features(date_str: str) -> pd.DataFrame:
    """
    Pull per-user behavioral features for a single day via DuckDB SQL.
    category_code nulls are kept as 'unknown' (no category info available).
    """

    query = f"""
    WITH daily AS (
        SELECT
            user_id,
            price,
            COALESCE(
                SPLIT_PART(category_code, '.', 1),
                'unknown'
            )                                          AS category_tier,
            product_id
        FROM read_csv_auto('{FILE_PATTERN}', ignore_errors=true)
        WHERE event_type = 'purchase'
          AND CAST(event_time AS DATE) = '{date_str}'
    ),

    -- ── user-level numeric features ──────────────────────────────────────────
    user_stats AS (
        SELECT
            user_id,
            COUNT(*)                        AS purchase_frequency,
            AVG(price)                      AS avg_purchase_price,
            STDDEV(price)                   AS price_std,
            COUNT(DISTINCT product_id)      AS unique_products_count,
            COUNT(DISTINCT category_tier)   AS category_diversity
        FROM daily
        GROUP BY user_id
    ),

    -- ── total purchases per user (denominator for shares) ────────────────────
    user_totals AS (
        SELECT user_id, COUNT(*) AS total
        FROM daily
        GROUP BY user_id
    ),

    -- ── category share per user ───────────────────────────────────────────────
    user_cat AS (
        SELECT
            d.user_id,
            d.category_tier,
            COUNT(*) * 1.0 / t.total        AS cat_share
        FROM daily d
        JOIN user_totals t ON d.user_id = t.user_id
        GROUP BY d.user_id, d.category_tier, t.total
    )

    SELECT
        s.user_id,
        s.purchase_frequency,
        s.avg_purchase_price,
        s.price_std,
        s.unique_products_count,
        s.category_diversity,
        COALESCE(MAX(CASE WHEN c.category_tier = 'construction' 
                     THEN c.cat_share END), 0) AS share_construction,
        COALESCE(MAX(CASE WHEN c.category_tier = 'electronics'  
                     THEN c.cat_share END), 0) AS share_electronics,
        COALESCE(MAX(CASE WHEN c.category_tier = 'sport'        
                     THEN c.cat_share END), 0) AS share_sport,
        COALESCE(MAX(CASE WHEN c.category_tier = 'computers'    
                     THEN c.cat_share END), 0) AS share_computers,
        COALESCE(MAX(CASE WHEN c.category_tier = 'apparel'      
                     THEN c.cat_share END), 0) AS share_apparel,
        COALESCE(MAX(CASE WHEN c.category_tier = 'furniture'    
                     THEN c.cat_share END), 0) AS share_furniture,
        COALESCE(MAX(CASE WHEN c.category_tier = 'auto'         
                     THEN c.cat_share END), 0) AS share_auto,
        COALESCE(MAX(CASE WHEN c.category_tier = 'unknown'      
                     THEN c.cat_share END), 0) AS share_unknown
    FROM user_stats s
    LEFT JOIN user_cat c ON s.user_id = c.user_id
    GROUP BY
        s.user_id,
        s.purchase_frequency,
        s.avg_purchase_price,
        s.price_std,
        s.unique_products_count,
        s.category_diversity
    """

    df = con.execute(query).df()
    df["price_std"] = df["price_std"].fillna(0)   # single-purchase users have no std
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — TRAINING ON DAY 1
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    "purchase_frequency",
    "avg_purchase_price",
    "price_std",
    "unique_products_count",
    "category_diversity",
    "share_construction",
    "share_electronics",
    "share_sport",
    "share_computers",
    "share_apparel",
    "share_furniture",
    "share_auto",
    "share_unknown",
]

print("=" * 65)
print("  USER CLUSTERING PIPELINE  —  December 2019")
print("=" * 65)
print(f"\n📦  Extracting Day 1 features  [{TRAIN_DATE}] ...")

day1_df      = extract_features(TRAIN_DATE)
n_total      = len(day1_df)
n_train      = int(n_total * TRAIN_SPLIT)

print(f"    Total users on Day 1 : {n_total:,}")
print(f"    Training split (70%) : {n_train:,}")
print(f"    Holdout split  (30%) : {n_total - n_train:,}")

# shuffle and split
day1_df      = day1_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
train_df     = day1_df.iloc[:n_train]
holdout_df   = day1_df.iloc[n_train:]

X_train      = train_df[FEATURE_COLS].values
X_holdout    = holdout_df[FEATURE_COLS].values

# ── Elbow method to suggest K ─────────────────────────────────────────────────
print(f"\n🔍  Running elbow method (K = 2 to 8) ...")
elbow_inertias = {}
for k in range(2, 9):
    km_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km_tmp.fit(X_train if len(X_train) < 50000 else X_train[:50000])  # subsample for speed
    elbow_inertias[k] = km_tmp.inertia_

print("    K   |   Inertia")
print("   ─────┼────────────")
for k, inertia in elbow_inertias.items():
    bar = "█" * int(inertia / max(elbow_inertias.values()) * 30)
    print(f"    K={k} |  {inertia:>12,.0f}  {bar}")

print(f"\n    Using K={N_CLUSTERS} (update N_CLUSTERS in config if elbow suggests otherwise)")

# ── fit scaler and model — FREEZE BOTH ───────────────────────────────────────
print(f"\n🏋️   Training K-Means (K={N_CLUSTERS}) on Day 1 data ...")

scaler       = StandardScaler()
X_train_sc   = scaler.fit_transform(X_train)       # ← scaler fitted ONCE, never again

kmeans       = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
kmeans.fit(X_train_sc)                             # ← model trained ONCE, never again

# ── training metrics ──────────────────────────────────────────────────────────
baseline_inertia    = kmeans.inertia_
train_labels        = kmeans.labels_
train_sil           = silhouette_score(
                          X_train_sc,
                          train_labels,
                          sample_size=min(10000, len(X_train_sc))
                      )
train_cluster_dist  = {
    k: round(np.sum(train_labels == k) / len(train_labels), 3)
    for k in range(N_CLUSTERS)
}

# ── training range for out-of-range detection ────────────────────────────────
train_min    = X_train.min(axis=0)
train_max    = X_train.max(axis=0)

print(f"\n✅  Model frozen.")
print(f"    Baseline inertia      : {baseline_inertia:,.2f}")
print(f"    Silhouette score      : {train_sil:.4f}")
print(f"    Cluster distribution  : {train_cluster_dist}")

# ── cluster persona summary ───────────────────────────────────────────────────
print(f"\n📊  Cluster Personas (centroid feature means):")
centroid_df  = pd.DataFrame(
                   scaler.inverse_transform(kmeans.cluster_centers_),
                   columns=FEATURE_COLS
               )
print(centroid_df[["purchase_frequency","avg_purchase_price",
                    "category_diversity","share_construction",
                    "share_electronics"]].round(3).to_string())

# ── holdout validation ────────────────────────────────────────────────────────
X_holdout_sc = scaler.transform(X_holdout)
holdout_pred = kmeans.predict(X_holdout_sc)
holdout_iner = np.sum(
    np.min(
        np.linalg.norm(
            X_holdout_sc[:, None, :] - kmeans.cluster_centers_[None, :, :],
            axis=2
        ),
        axis=1
    ) ** 2
)
holdout_sil  = silhouette_score(
                   X_holdout_sc, holdout_pred,
                   sample_size=min(10000, len(X_holdout_sc))
               )

print(f"\n🧪  Holdout validation (Day 1 — 30%):")
print(f"    Inertia ratio vs baseline : {holdout_iner/baseline_inertia:.3f}")
print(f"    Silhouette score          : {holdout_sil:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — DAILY TEST LOOP
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*65}")
print(f"  DAILY DRIFT MONITORING  (frozen model applied to new days)")
print(f"{'='*65}\n")

daily_log = []

for test_date in TEST_DATES:

    # extract features for the day
    try:
        test_df = extract_features(test_date)
    except Exception as e:
        print(f"  {test_date}  |  ⚠️  data error: {e}")
        continue

    if test_df.empty:
        print(f"  {test_date}  |  ⚠️  no purchase data found, skipping")
        continue

    n_users      = len(test_df)
    X_test       = test_df[FEATURE_COLS].values

    # ── apply FROZEN scaler and FROZEN model ──────────────────────────────────
    X_test_sc    = scaler.transform(X_test)        # frozen scaler
    test_labels  = kmeans.predict(X_test_sc)       # frozen model

    # ── metric 1: inertia ratio ───────────────────────────────────────────────
    test_inertia = np.sum(
        np.min(
            np.linalg.norm(
                X_test_sc[:, None, :] - kmeans.cluster_centers_[None, :, :],
                axis=2
            ),
            axis=1
        ) ** 2
    )
    inertia_ratio = test_inertia / baseline_inertia

    # ── metric 2: cluster distribution shift ─────────────────────────────────
    test_cluster_dist = {
        k: round(np.sum(test_labels == k) / len(test_labels), 3)
        for k in range(N_CLUSTERS)
    }
    max_dist_shift = max(
        abs(test_cluster_dist[k] - train_cluster_dist[k])
        for k in range(N_CLUSTERS)
    )

    # ── metric 3: out of range ratio ──────────────────────────────────────────
    oor_mask  = np.any((X_test < train_min) | (X_test > train_max), axis=1)
    oor_ratio = oor_mask.mean()

    # ── silhouette (sampled for speed) ────────────────────────────────────────
    try:
        test_sil = silhouette_score(
            X_test_sc, test_labels,
            sample_size=min(10000, len(X_test_sc))
        )
    except Exception:
        test_sil = float('nan')

    # ── flag logic ────────────────────────────────────────────────────────────
    flags = []
    if inertia_ratio  > INERTIA_FLAG   : flags.append("📈 inertia")
    if max_dist_shift > DIST_SHIFT_FLAG: flags.append("🔀 cluster shift")
    if oor_ratio      > OOR_FLAG       : flags.append("🚨 out-of-range users")

    if not flags:
        status = "✅ stable"
    elif len(flags) == 1:
        status = f"🚩 potential drift  [{', '.join(flags)}]"
    else:
        status = f"🔴 DRIFT LIKELY     [{', '.join(flags)}]"

    # ── print daily report ────────────────────────────────────────────────────
    print(f"  {test_date}  |  users: {n_users:>6,}  "
          f"|  inertia ratio: {inertia_ratio:>6.3f}  "
          f"|  dist shift: {max_dist_shift:.3f}  "
          f"|  OOR: {oor_ratio:.2%}  "
          f"|  {status}")

    if flags:
        print(f"              cluster distribution: {test_cluster_dist}")
        print(f"              baseline was        : {train_cluster_dist}")

    # ── log for summary ───────────────────────────────────────────────────────
    daily_log.append({
        "date"          : test_date,
        "n_users"       : n_users,
        "inertia_ratio" : inertia_ratio,
        "dist_shift"    : max_dist_shift,
        "oor_ratio"     : oor_ratio,
        "silhouette"    : test_sil,
        "status"        : status.split()[0],   # just the emoji for log
    })

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — MONTHLY SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*65}")
print(f"  MONTHLY SUMMARY")
print(f"{'='*65}")

log_df = pd.DataFrame(daily_log)
if not log_df.empty:
    stable    = (log_df["status"] == "✅").sum()
    potential = (log_df["status"] == "🚩").sum()
    drifted   = (log_df["status"] == "🔴").sum()

    print(f"\n  ✅  Stable days     : {stable}")
    print(f"  🚩  Potential drift : {potential}")
    print(f"  🔴  Likely drift    : {drifted}")
    print(f"\n  Peak inertia ratio : {log_df['inertia_ratio'].max():.3f}  "
          f"on {log_df.loc[log_df['inertia_ratio'].idxmax(), 'date']}")
    print(f"  Peak OOR ratio     : {log_df['oor_ratio'].max():.2%}  "
          f"on {log_df.loc[log_df['oor_ratio'].idxmax(), 'date']}")

print(f"\n{'='*65}\n")

con.close()