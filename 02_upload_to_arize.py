"""
Phone Damage Assessment for Insurance Claims - Arize Integration
================================================================

This script uploads the generated data to the Arize platform.

Prerequisites:
1. pip install arize pandas pyarrow
2. Copy SPACE_ID and API_KEY from your Arize account
3. Run 01_generate_sample_data.py to generate data
"""

import pandas as pd
from arize.pandas.logger import Client
from arize.utils.types import (
    Environments, 
    ModelTypes, 
    EmbeddingColumnNames,
    Schema
)


# ============================================================
# 🔑 Arize Credentials (Enter your credentials here)
# ============================================================
SPACE_ID = "YOUR_SPACE_ID"  # Copy from Arize Space Settings
API_KEY = "YOUR_API_KEY"    # Copy from Arize Space Settings

# Model info
MODEL_ID = "phone-damage-assessment"
MODEL_VERSION = "v1.0"


def setup_arize_client():
    """Initialize Arize client"""
    if SPACE_ID == "YOUR_SPACE_ID" or API_KEY == "YOUR_API_KEY":
        raise ValueError(
            "❌ Please set your SPACE_ID and API_KEY!\n"
            "   You can find them in Arize Console → Space Settings."
        )
    
    client = Client(space_id=SPACE_ID, api_key=API_KEY)
    print("✅ Arize client initialized!")
    return client


def define_schema():
    """
    Define Arize Schema
    - Features: video capture conditions, video quality, anomaly scores
    - Embedding: video embedding vector
    - Prediction/Actual: damage classification result
    """
    
    # Feature column list
    feature_columns = [
        "video_brightness",
        "video_sharpness",
        "video_fps",
        "phone_model",
        "phone_color",
        "inspection_angle_coverage",
        "lighting_condition",
        "camera_distance_cm",
        "front_anomaly_score",
        "left_side_anomaly_score",
        "right_side_anomaly_score",
        "back_anomaly_score",
    ]
    
    # Embedding feature definition
    embedding_features = {
        "video_embedding": EmbeddingColumnNames(
            vector_column_name="video_embedding",
            # link_to_data_column_name="video_url",  # Add if actual video URL is available
        )
    }
    
    # Schema definition
    schema = Schema(
        prediction_id_column_name="prediction_id",
        timestamp_column_name="prediction_ts",
        prediction_label_column_name="prediction_label",
        prediction_score_column_name="prediction_score",
        actual_label_column_name="actual_label",
        actual_score_column_name="actual_score",
        feature_column_names=feature_columns,
        embedding_feature_column_names=embedding_features,
    )
    
    return schema


def log_training_data(client, schema):
    """Upload training data"""
    print("\n📤 Uploading Training data...")
    
    # Load data
    train_df = pd.read_parquet("train_data.parquet")
    
    # Training data doesn't need timestamp (None or remove column)
    train_schema = Schema(
        prediction_id_column_name="prediction_id",
        # timestamp excluded
        prediction_label_column_name="prediction_label",
        prediction_score_column_name="prediction_score",
        actual_label_column_name="actual_label",
        actual_score_column_name="actual_score",
        feature_column_names=[
            "video_brightness", "video_sharpness", "video_fps",
            "phone_model", "phone_color", "inspection_angle_coverage",
            "lighting_condition", "camera_distance_cm",
            "front_anomaly_score", "left_side_anomaly_score",
            "right_side_anomaly_score", "back_anomaly_score",
        ],
        embedding_feature_column_names={
            "video_embedding": EmbeddingColumnNames(
                vector_column_name="video_embedding",
            )
        },
    )
    
    response = client.log(
        dataframe=train_df,
        schema=train_schema,
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        model_type=ModelTypes.SCORE_CATEGORICAL,
        environment=Environments.TRAINING,
    )
    
    if response.status_code == 200:
        print(f"✅ Training data uploaded: {len(train_df):,} samples")
    else:
        print(f"❌ Upload failed: {response.status_code}, {response.text}")
    
    return response


def log_production_data(client, schema):
    """Upload production data"""
    print("\n📤 Uploading Production data...")
    
    # Load data
    prod_df = pd.read_parquet("prod_data.parquet")
    
    response = client.log(
        dataframe=prod_df,
        schema=schema,
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        model_type=ModelTypes.SCORE_CATEGORICAL,
        environment=Environments.PRODUCTION,
    )
    
    if response.status_code == 200:
        print(f"✅ Production data uploaded: {len(prod_df):,} samples")
    else:
        print(f"❌ Upload failed: {response.status_code}, {response.text}")
    
    return response


def main():
    """Main execution function"""
    print("=" * 60)
    print("Phone Damage Assessment - Arize Upload")
    print("=" * 60)
    
    # 1. Initialize Arize client
    client = setup_arize_client()
    
    # 2. Define Schema
    schema = define_schema()
    print("✅ Schema defined")
    
    # 3. Upload Training data
    log_training_data(client, schema)
    
    # 4. Upload Production data
    log_production_data(client, schema)
    
    print("\n" + "=" * 60)
    print("🎉 Upload complete!")
    print("=" * 60)
    print("""
Next steps:
1. Go to Arize Console (https://app.arize.com)
2. Select model 'phone-damage-assessment'
3. Data indexing will complete in about 10-15 minutes

Things you can check:
├── Performance tab: Accuracy, Precision, Recall trends
├── Drift tab: Feature Drift & Prediction Drift
│   ├── phone_model distribution change (check PSI)
│   ├── lighting_condition distribution change
│   └── prediction_score distribution change
├── Data Quality tab: Missing values, Cardinality
└── Embedding tab: Video embedding UMAP visualization
    """)


if __name__ == "__main__":
    main()
