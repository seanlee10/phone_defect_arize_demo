"""
Phone Damage Assessment for Insurance Claims - Sample Data Generator
====================================================================

Use Case:
- Customer submits 1-minute video (60fps × 60s = 3600 frames)
- Assess phone front, both sides, and back for damage
- Classify damage status (damaged / normal)

This script generates Training and Production data.
Production data intentionally includes Drift for detection in Arize.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import uuid

# Set seed for reproducibility
np.random.seed(42)


def generate_video_embedding(n_frames=3600, embedding_dim=512):
    """
    Generate embeddings from video frames and return the average.
    In practice, extracted using CNN/Vision Transformer, etc.
    """
    return np.random.randn(embedding_dim).astype(np.float32)


def generate_phone_features():
    """
    Generate features related to phone damage assessment.
    """
    return {
        # Video quality related
        "video_brightness": np.random.uniform(0.3, 0.9),
        "video_sharpness": np.random.uniform(0.5, 1.0),
        "video_fps": np.random.choice([30, 60]),

        # Phone information
        "phone_model": np.random.choice(["Galaxy_S24", "Galaxy_S23", "Galaxy_A54", "Galaxy_Z_Flip5"]),
        "phone_color": np.random.choice(["black", "white", "blue", "purple"]),

        # Video capture conditions
        "inspection_angle_coverage": np.random.uniform(0.85, 1.0),  # Customer filming coverage
        "lighting_condition": np.random.choice(["optimal", "bright", "dim"]),
        "camera_distance_cm": np.random.uniform(15, 30),

        # Frame analysis results (model intermediate output)
        "front_anomaly_score": np.random.uniform(0, 0.3),
        "left_side_anomaly_score": np.random.uniform(0, 0.3),
        "right_side_anomaly_score": np.random.uniform(0, 0.3),
        "back_anomaly_score": np.random.uniform(0, 0.3),
    }


def generate_training_data(n_samples=5000):
    """
    Generate Training data (normal distribution)
    - Damage rate: ~8%
    - Balanced phone_model distribution
    - Optimal video capture conditions
    """
    print(f"Generating {n_samples} training samples...")
    
    data = []
    for i in range(n_samples):
        features = generate_phone_features()
        
        # Training: more optimal conditions
        features["lighting_condition"] = np.random.choice(
            ["optimal", "bright", "dim"],
            p=[0.7, 0.2, 0.1]
        )

        # Training: balanced model distribution
        features["phone_model"] = np.random.choice(
            ["Galaxy_S24", "Galaxy_S23", "Galaxy_A54", "Galaxy_Z_Flip5"],
            p=[0.25, 0.25, 0.25, 0.25]
        )
        
        # Determine damage status (based on anomaly score)
        max_anomaly = max(
            features["front_anomaly_score"],
            features["left_side_anomaly_score"],
            features["right_side_anomaly_score"],
            features["back_anomaly_score"]
        )

        # 8% damage rate
        is_damaged = max_anomaly > 0.25 or np.random.random() < 0.05

        # Prediction probability (model output simulation)
        prediction_score = min(0.95, max_anomaly * 2 + np.random.uniform(-0.1, 0.1))
        prediction_score = max(0.05, prediction_score)

        record = {
            "prediction_id": str(uuid.uuid4()),
            "prediction_ts": None,  # Training doesn't need timestamp

            # Features
            **features,

            # Video embedding (512-dimensional vector)
            "video_embedding": generate_video_embedding().tolist(),

            # Predictions
            "prediction_label": "damaged" if prediction_score > 0.5 else "normal",
            "prediction_score": prediction_score,

            # Actuals (Ground Truth)
            "actual_label": "damaged" if is_damaged else "normal",
            "actual_score": 1.0 if is_damaged else 0.0,
        }
        data.append(record)
        
        if (i + 1) % 1000 == 0:
            print(f"  Generated {i + 1}/{n_samples} samples")
    
    return pd.DataFrame(data)


def generate_production_data_normal(n_samples=2000, start_date=None):
    """
    Generate Production data - Normal period
    Similar distribution to Training
    """
    if start_date is None:
        start_date = datetime.now() - timedelta(days=30)
    
    print(f"Generating {n_samples} normal production samples...")
    
    data = []
    for i in range(n_samples):
        features = generate_phone_features()
        
        # Similar conditions to Training
        features["lighting_condition"] = np.random.choice(
            ["optimal", "bright", "dim"], 
            p=[0.65, 0.25, 0.1]
        )
        
        features["phone_model"] = np.random.choice(
            ["Galaxy_S24", "Galaxy_S23", "Galaxy_A54", "Galaxy_Z_Flip5"],
            p=[0.28, 0.27, 0.23, 0.22]
        )
        
        max_anomaly = max(
            features["front_anomaly_score"],
            features["left_side_anomaly_score"],
            features["right_side_anomaly_score"],
            features["back_anomaly_score"]
        )

        is_damaged = max_anomaly > 0.25 or np.random.random() < 0.05
        prediction_score = min(0.95, max_anomaly * 2 + np.random.uniform(-0.1, 0.1))
        prediction_score = max(0.05, prediction_score)

        # Add timestamp (in chronological order)
        timestamp = start_date + timedelta(minutes=i * 5)

        record = {
            "prediction_id": str(uuid.uuid4()),
            "prediction_ts": timestamp.timestamp(),
            **features,
            "video_embedding": generate_video_embedding().tolist(),
            "prediction_label": "damaged" if prediction_score > 0.5 else "normal",
            "prediction_score": prediction_score,
            "actual_label": "damaged" if is_damaged else "normal",
            "actual_score": 1.0 if is_damaged else 0.0,
        }
        data.append(record)

    return pd.DataFrame(data)


def generate_production_data_drifted(n_samples=2000, start_date=None):
    """
    Generate Production data - Drift period

    Scenario: New "Foldable Phone Protection Plan" launches
    - phone_model distribution change - Galaxy Z Flip5 claims surge (Feature Drift)
    - Varied lighting conditions from customer-submitted videos (Feature Drift)
    - Increased damage claim approval rate (cause of Prediction Drift)
    """
    if start_date is None:
        start_date = datetime.now() - timedelta(days=14)
    
    print(f"Generating {n_samples} DRIFTED production samples...")
    
    data = []
    for i in range(n_samples):
        features = generate_phone_features()
        
        # DRIFT 1: phone_model distribution change (Z Flip5 claims surge from new plan)
        features["phone_model"] = np.random.choice(
            ["Galaxy_S24", "Galaxy_S23", "Galaxy_A54", "Galaxy_Z_Flip5"],
            p=[0.10, 0.10, 0.15, 0.65]  # Z Flip5 at 65%!
        )

        # DRIFT 2: Varied lighting from customer-submitted videos
        features["lighting_condition"] = np.random.choice(
            ["optimal", "bright", "dim"],
            p=[0.3, 0.3, 0.4]  # dim increased to 40%
        )

        # DRIFT 3: Lower video quality from customer recordings
        features["video_brightness"] = np.random.uniform(0.2, 0.7)  # Darker
        features["video_sharpness"] = np.random.uniform(0.3, 0.8)  # Less sharp

        # DRIFT 4: Z Flip5 foldable design shows higher anomaly scores
        if features["phone_model"] == "Galaxy_Z_Flip5":
            features["front_anomaly_score"] = np.random.uniform(0.1, 0.5)
            features["left_side_anomaly_score"] = np.random.uniform(0.15, 0.55)
            features["right_side_anomaly_score"] = np.random.uniform(0.15, 0.55)
            features["back_anomaly_score"] = np.random.uniform(0.1, 0.4)
        
        max_anomaly = max(
            features["front_anomaly_score"],
            features["left_side_anomaly_score"],
            features["right_side_anomaly_score"],
            features["back_anomaly_score"]
        )

        # Increased damage rate (rises to 20%)
        is_damaged = max_anomaly > 0.22 or np.random.random() < 0.12
        prediction_score = min(0.95, max_anomaly * 2.2 + np.random.uniform(-0.1, 0.15))
        prediction_score = max(0.05, prediction_score)

        timestamp = start_date + timedelta(minutes=i * 5)

        record = {
            "prediction_id": str(uuid.uuid4()),
            "prediction_ts": timestamp.timestamp(),
            **features,
            "video_embedding": generate_video_embedding().tolist(),
            "prediction_label": "damaged" if prediction_score > 0.5 else "normal",
            "prediction_score": prediction_score,
            "actual_label": "damaged" if is_damaged else "normal",
            "actual_score": 1.0 if is_damaged else 0.0,
        }
        data.append(record)

    return pd.DataFrame(data)


def main():
    """
    Generate and save datasets
    """
    print("=" * 60)
    print("Phone Damage Assessment - Sample Data Generation")
    print("=" * 60)

    # 1. Generate Training data
    train_df = generate_training_data(n_samples=5000)
    train_df.to_parquet("train_data.parquet", index=False)
    print(f"\n✅ Training data saved: train_data.parquet ({len(train_df)} samples)")
    
    # 2. Production data - Normal period
    prod_normal_df = generate_production_data_normal(
        n_samples=2000, 
        start_date=datetime.now() - timedelta(days=30)
    )
    
    # 3. Production data - Drift period
    prod_drifted_df = generate_production_data_drifted(
        n_samples=2000,
        start_date=datetime.now() - timedelta(days=14)
    )
    
    # 4. Merge Production data
    prod_df = pd.concat([prod_normal_df, prod_drifted_df], ignore_index=True)
    prod_df = prod_df.sort_values("prediction_ts").reset_index(drop=True)
    prod_df.to_parquet("prod_data.parquet", index=False)
    print(f"✅ Production data saved: prod_data.parquet ({len(prod_df)} samples)")
    
    # 5. Print data summary
    print("\n" + "=" * 60)
    print("Data Summary")
    print("=" * 60)
    
    print("\n[Training Data]")
    print(f"  Samples: {len(train_df)}")
    print(f"  Damage rate: {(train_df['actual_label'] == 'damaged').mean():.1%}")
    print(f"  Phone models: {train_df['phone_model'].value_counts().to_dict()}")

    print("\n[Production Data - Normal Period]")
    print(f"  Samples: {len(prod_normal_df)}")
    print(f"  Damage rate: {(prod_normal_df['actual_label'] == 'damaged').mean():.1%}")
    print(f"  Phone models: {prod_normal_df['phone_model'].value_counts().to_dict()}")

    print("\n[Production Data - Drifted Period]")
    print(f"  Samples: {len(prod_drifted_df)}")
    print(f"  Damage rate: {(prod_drifted_df['actual_label'] == 'damaged').mean():.1%}")
    print(f"  Phone models: {prod_drifted_df['phone_model'].value_counts().to_dict()}")
    
    print("\n" + "=" * 60)
    print("Expected Drift Patterns:")
    print("  1. Feature Drift: phone_model distribution change (Z Flip5 claims surge)")
    print("  2. Feature Drift: lighting_condition variation (customer video quality)")
    print("  3. Feature Drift: video_brightness, video_sharpness decline")
    print("  4. Prediction Drift: damage prediction rate increase (8% -> 20%)")
    print("=" * 60)


if __name__ == "__main__":
    main()
