# Late Delivery Prediction - Olist
# Predict if an order will be delivered late using info available at order placement.
# Model A: Logistic Regression, Model B: Random Forest

import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, recall_score, precision_score

np.random.seed(42)

# Put the Olist CSV files (from Kaggle) in a folder called "data" next to this script,
# or change this path to wherever your CSVs are saved.
DATA = "data/"

# ---------- 1. Load data into SQLite and pull with SQL ----------
conn = sqlite3.connect(":memory:")
tables = ["orders", "order_items", "products", "customers", "sellers", "order_payments"]
for t in tables:
    pd.read_csv(DATA + "olist_" + t + "_dataset.csv").to_sql(t, conn, index=False)

query = """
SELECT o.order_id,
       o.order_purchase_timestamp,
       julianday(o.order_estimated_delivery_date) - julianday(o.order_purchase_timestamp) AS est_days,
       COUNT(oi.order_item_id) AS n_items,
       SUM(oi.price) AS total_price,
       SUM(oi.freight_value) AS total_freight,
       SUM(p.product_weight_g) AS total_weight,
       c.customer_state,
       MIN(s.seller_state) AS seller_state,
       CASE WHEN julianday(o.order_delivered_customer_date) > julianday(o.order_estimated_delivery_date)
            THEN 1 ELSE 0 END AS is_late
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
JOIN products p ON oi.product_id = p.product_id
JOIN customers c ON o.customer_id = c.customer_id
JOIN sellers s ON oi.seller_id = s.seller_id
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
GROUP BY o.order_id
"""
df = pd.read_sql(query, conn)

# payment installments (max per order)
pay = pd.read_sql("SELECT order_id, MAX(payment_installments) AS installments FROM order_payments GROUP BY order_id", conn)
df = df.merge(pay, on="order_id", how="left")

print("Rows:", len(df))
print("Late rate:", round(df["is_late"].mean(), 3))

# ---------- 2. Features ----------
df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
df["purchase_month"] = df["order_purchase_timestamp"].dt.month
df["purchase_dow"] = df["order_purchase_timestamp"].dt.dayofweek
df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)

# one-hot encode customer state
df = pd.get_dummies(df, columns=["customer_state"], drop_first=True, dtype=int)

df = df.fillna(df.median(numeric_only=True))

features = ["est_days", "n_items", "total_price", "total_freight", "total_weight",
            "installments", "purchase_month", "purchase_dow", "same_state"]
features += [col for col in df.columns if col.startswith("customer_state_")]

X = df[features]
y = df["is_late"]

# ---------- 3. Train / validation / test split (70 / 15 / 15) ----------
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

print("Train:", len(X_train), " Validation:", len(X_val), " Test:", len(X_test))

# ---------- 4. Model A: Logistic Regression ----------
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# try a few C values, pick best validation AUC
best_auc = 0
for C in [0.01, 0.1, 1, 10]:
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
    m.fit(X_train_s, y_train)
    auc = roc_auc_score(y_val, m.predict_proba(X_val_s)[:, 1])
    print("LR C =", C, "val AUC =", round(auc, 3))
    if auc > best_auc:
        best_auc = auc
        best_C = C

lr = LogisticRegression(C=best_C, class_weight="balanced", max_iter=1000)
lr.fit(X_train_s, y_train)
lr_pred = lr.predict(X_test_s)
lr_prob = lr.predict_proba(X_test_s)[:, 1]

print("\n=== Model A: Logistic Regression (C =", best_C, ") ===")
print(confusion_matrix(y_test, lr_pred))
print(classification_report(y_test, lr_pred))
print("ROC AUC:", round(roc_auc_score(y_test, lr_prob), 3))

# ---------- 5. Model B: Random Forest ----------
# try a few max_depth values, pick best validation AUC
best_auc = 0
for depth in [5, 10, 15]:
    m = RandomForestClassifier(n_estimators=200, max_depth=depth, class_weight="balanced",
                               random_state=42, n_jobs=-1)
    m.fit(X_train, y_train)
    auc = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
    print("RF max_depth =", depth, "val AUC =", round(auc, 3))
    if auc > best_auc:
        best_auc = auc
        best_depth = depth

rf = RandomForestClassifier(n_estimators=200, max_depth=best_depth, class_weight="balanced",
                            random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

print("\n=== Model B: Random Forest (max_depth =", best_depth, ") ===")
print(confusion_matrix(y_test, rf_pred))
print(classification_report(y_test, rf_pred))
print("ROC AUC:", round(roc_auc_score(y_test, rf_prob), 3))

# top 5 most important features
imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
print("\nTop features:\n", imp.head(5))

# ---------- 6. Comparison ----------
results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Recall": [recall_score(y_test, lr_pred), recall_score(y_test, rf_pred)],
    "Precision": [precision_score(y_test, lr_pred), precision_score(y_test, rf_pred)],
    "ROC AUC": [roc_auc_score(y_test, lr_prob), roc_auc_score(y_test, rf_prob)],
    "Flagged %": [lr_pred.mean(), rf_pred.mean()],
})
print("\n", results.round(3))

# ---------- 7. Lower the threshold to catch more late orders ----------
# recall matters most, so pick the highest threshold that gets at least 70% recall on validation
def pick_threshold(probs, y_true):
    for t in [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1]:
        if recall_score(y_true, probs >= t) >= 0.70:
            return t
    return 0.1

lr_t = pick_threshold(lr.predict_proba(X_val_s)[:, 1], y_val)
rf_t = pick_threshold(rf.predict_proba(X_val)[:, 1], y_val)

lr_pred2 = (lr_prob >= lr_t).astype(int)
rf_pred2 = (rf_prob >= rf_t).astype(int)

print("\n=== With adjusted thresholds (LR:", lr_t, " RF:", rf_t, ") ===")
print("Logistic Regression confusion matrix:\n", confusion_matrix(y_test, lr_pred2))
print("Random Forest confusion matrix:\n", confusion_matrix(y_test, rf_pred2))

results2 = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Threshold": [lr_t, rf_t],
    "Recall": [recall_score(y_test, lr_pred2), recall_score(y_test, rf_pred2)],
    "Precision": [precision_score(y_test, lr_pred2), precision_score(y_test, rf_pred2)],
    "Flagged %": [lr_pred2.mean(), rf_pred2.mean()],
})
print(results2.round(3))
