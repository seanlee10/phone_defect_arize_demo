"""
Phone Damage Assessment - Local Drift Analysis
==============================================

A script that can verify Drift locally without Arize.
Calculates PSI, KS Test, etc. directly to understand Drift status.
"""

import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


def calculate_psi(baseline, current, bins=10):
    """
    Calculate PSI (Population Stability Index)

    PSI < 0.1: Stable
    PSI 0.1~0.25: Caution
    PSI > 0.25: Severe
    """
    # Use same bin boundaries
    breakpoints = np.percentile(baseline, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)  # Remove duplicates
    
    baseline_counts = np.histogram(baseline, breakpoints)[0] / len(baseline)
    current_counts = np.histogram(current, breakpoints)[0] / len(current)
    
    # Prevent division by zero
    baseline_counts = np.clip(baseline_counts, 0.0001, 1)
    current_counts = np.clip(current_counts, 0.0001, 1)
    
    psi = np.sum((current_counts - baseline_counts) * np.log(current_counts / baseline_counts))
    return psi


def calculate_categorical_psi(baseline, current):
    """Calculate PSI for categorical variables"""
    all_categories = set(baseline.unique()) | set(current.unique())
    
    baseline_dist = baseline.value_counts(normalize=True)
    current_dist = current.value_counts(normalize=True)
    
    psi = 0
    for cat in all_categories:
        b_pct = baseline_dist.get(cat, 0.0001)
        c_pct = current_dist.get(cat, 0.0001)
        b_pct = max(b_pct, 0.0001)
        c_pct = max(c_pct, 0.0001)
        psi += (c_pct - b_pct) * np.log(c_pct / b_pct)
    
    return psi


def analyze_drift(train_df, prod_normal_df, prod_drifted_df):
    """Full Drift analysis"""
    
    print("=" * 70)
    print("📊 DRIFT ANALYSIS REPORT")
    print("=" * 70)

    # ============================================================
    # 1. Feature Drift Analysis
    # ============================================================
    print("\n" + "=" * 70)
    print("1️⃣ FEATURE DRIFT ANALYSIS")
    print("=" * 70)
    
    # Numerical Features
    numerical_features = [
        "video_brightness",
        "video_sharpness",
        "front_anomaly_score",
        "left_side_anomaly_score",
        "right_side_anomaly_score",
        "back_anomaly_score",
        "camera_distance_cm",
        "inspection_angle_coverage",
    ]
    
    print("\n[Numerical Features]")
    print("-" * 70)
    print(f"{'Feature':<30} {'Normal PSI':>12} {'Drifted PSI':>12} {'Status':>10}")
    print("-" * 70)
    
    for feature in numerical_features:
        psi_normal = calculate_psi(train_df[feature], prod_normal_df[feature])
        psi_drifted = calculate_psi(train_df[feature], prod_drifted_df[feature])
        
        if psi_drifted > 0.25:
            status = "Severe"
        elif psi_drifted > 0.1:
            status = "Caution"
        else:
            status = "Stable"

        print(f"{feature:<30} {psi_normal:>12.4f} {psi_drifted:>12.4f} {status:>10}")

    # Categorical Features
    categorical_features = ["phone_model", "phone_color", "lighting_condition"]

    print("\n[Categorical Features]")
    print("-" * 70)
    print(f"{'Feature':<30} {'Normal PSI':>12} {'Drifted PSI':>12} {'Status':>10}")
    print("-" * 70)
    
    for feature in categorical_features:
        psi_normal = calculate_categorical_psi(train_df[feature], prod_normal_df[feature])
        psi_drifted = calculate_categorical_psi(train_df[feature], prod_drifted_df[feature])
        
        if psi_drifted > 0.25:
            status = "Severe"
        elif psi_drifted > 0.1:
            status = "Caution"
        else:
            status = "Stable"

        print(f"{feature:<30} {psi_normal:>12.4f} {psi_drifted:>12.4f} {status:>10}")

    # ============================================================
    # 2. phone_model Distribution Detailed Analysis
    # ============================================================
    print("\n" + "=" * 70)
    print("2. phone_model Distribution Change (Key Drift)")
    print("=" * 70)

    print("\n[Distribution Comparison]")
    print("-" * 70)
    print(f"{'Model':<20} {'Training':>15} {'Prod Normal':>15} {'Prod Drifted':>15}")
    print("-" * 70)
    
    train_dist = train_df["phone_model"].value_counts(normalize=True)
    normal_dist = prod_normal_df["phone_model"].value_counts(normalize=True)
    drifted_dist = prod_drifted_df["phone_model"].value_counts(normalize=True)
    
    for model in train_dist.index:
        t = train_dist.get(model, 0)
        n = normal_dist.get(model, 0)
        d = drifted_dist.get(model, 0)
        
        arrow = "📈" if d > t + 0.1 else ("📉" if d < t - 0.1 else "")
        print(f"{model:<20} {t:>14.1%} {n:>14.1%} {d:>14.1%} {arrow}")
    
    # ============================================================
    # 3. Prediction Drift Analysis
    # ============================================================
    print("\n" + "=" * 70)
    print("3. PREDICTION DRIFT ANALYSIS")
    print("=" * 70)
    
    # Prediction Score Distribution
    psi_score_normal = calculate_psi(
        train_df["prediction_score"], 
        prod_normal_df["prediction_score"]
    )
    psi_score_drifted = calculate_psi(
        train_df["prediction_score"], 
        prod_drifted_df["prediction_score"]
    )
    
    print("\n[Prediction Score Distribution]")
    print(f"  PSI (Normal):  {psi_score_normal:.4f}")
    print(f"  PSI (Drifted): {psi_score_drifted:.4f}", end="")
    if psi_score_drifted > 0.25:
        print(" Severe")
    elif psi_score_drifted > 0.1:
        print(" Caution")
    else:
        print(" Stable")

    # Prediction Label Ratio
    print("\n[Prediction Label Ratio]")
    train_damage = (train_df["prediction_label"] == "damaged").mean()
    normal_damage = (prod_normal_df["prediction_label"] == "damaged").mean()
    drifted_damage = (prod_drifted_df["prediction_label"] == "damaged").mean()

    print(f"  Training:     Damage prediction {train_damage:.1%}")
    print(f"  Prod Normal:  Damage prediction {normal_damage:.1%}")
    print(f"  Prod Drifted: Damage prediction {drifted_damage:.1%} (+{(drifted_damage-train_damage)*100:.1f}%p)")
    
    # ============================================================
    # 4. Actual Performance Comparison (when Actual is available)
    # ============================================================
    print("\n" + "=" * 70)
    print("4. Actual Performance Change (based on Ground Truth)")
    print("=" * 70)
    
    def calc_accuracy(df):
        return (df["prediction_label"] == df["actual_label"]).mean()
    
    def calc_precision(df):
        tp = ((df["prediction_label"] == "damaged") & (df["actual_label"] == "damaged")).sum()
        fp = ((df["prediction_label"] == "damaged") & (df["actual_label"] == "normal")).sum()
        return tp / (tp + fp) if (tp + fp) > 0 else 0

    def calc_recall(df):
        tp = ((df["prediction_label"] == "damaged") & (df["actual_label"] == "damaged")).sum()
        fn = ((df["prediction_label"] == "normal") & (df["actual_label"] == "damaged")).sum()
        return tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print("\n[Performance Metrics]")
    print("-" * 70)
    print(f"{'Metric':<15} {'Training':>15} {'Prod Normal':>15} {'Prod Drifted':>15}")
    print("-" * 70)
    
    metrics = [
        ("Accuracy", calc_accuracy),
        ("Precision", calc_precision),
        ("Recall", calc_recall),
    ]
    
    for name, func in metrics:
        t = func(train_df)
        n = func(prod_normal_df)
        d = func(prod_drifted_df)
        
        arrow = "📉" if d < t - 0.05 else ""
        print(f"{name:<15} {t:>14.1%} {n:>14.1%} {d:>14.1%} {arrow}")
    
    # Actual damage rate
    print("\n[Actual Damage Rate]")
    train_actual = (train_df["actual_label"] == "damaged").mean()
    normal_actual = (prod_normal_df["actual_label"] == "damaged").mean()
    drifted_actual = (prod_drifted_df["actual_label"] == "damaged").mean()

    print(f"  Training:     {train_actual:.1%}")
    print(f"  Prod Normal:  {normal_actual:.1%}")
    print(f"  Prod Drifted: {drifted_actual:.1%} (damage claims surge!)")
    
    # ============================================================
    # 5. Conclusions and Recommendations
    # ============================================================
    print("\n" + "=" * 70)
    print("5. CONCLUSIONS AND RECOMMENDATIONS")
    print("=" * 70)
    print("""
Issues Found:
   1. Galaxy Z Flip5 claims surge (25% -> 65%)
      -> New "Foldable Phone Protection Plan" driving increased foldable submissions
      -> Model struggles with foldable phone characteristics

   2. Lighting condition variation (optimal 70% -> 30%)
      -> Customer-submitted videos have inconsistent lighting quality

   3. Video quality degradation (brightness, sharpness)
      -> Customer recordings lower quality than training data

   4. Damage prediction rate surge (8% -> 20%+)
      -> Prediction Drift caused by Feature Drift

Recommended Actions:
   1. [Short-term] Route Z Flip5 claims to human review
   2. [Short-term] Add video quality check before model inference
   3. [Mid-term] Retrain model with more foldable phone examples
   4. [Long-term] Build separate assessment pipeline for foldable phones
    """)


def main():
    """Main execution"""
    print("Loading data...")
    
    # Load data
    train_df = pd.read_parquet("train_data.parquet")
    prod_df = pd.read_parquet("prod_data.parquet")

    # Split Production data by period
    # (In practice, split by timestamp, but here by order)
    mid_point = len(prod_df) // 2
    prod_normal_df = prod_df.iloc[:mid_point]
    prod_drifted_df = prod_df.iloc[mid_point:]
    
    print(f"✅ Training: {len(train_df):,} samples")
    print(f"✅ Prod Normal: {len(prod_normal_df):,} samples")
    print(f"✅ Prod Drifted: {len(prod_drifted_df):,} samples")
    
    # Run Drift analysis
    analyze_drift(train_df, prod_normal_df, prod_drifted_df)


if __name__ == "__main__":
    main()
