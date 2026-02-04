"""
Phone Defect Detection - Arize Auto-Embeddings Pipeline
========================================================

This file demonstrates how to use Arize Auto-Embeddings
in a video/image-based phone defect detection workflow.

Workflow:
1. Video -> Frame extraction (customer pipeline)
2. Basic DataFrame construction (features are manual)
3. Auto embedding generation (Arize Auto-Embeddings) ✅
4. Send to Arize
"""

import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from arize.pandas.embeddings import EmbeddingGenerator, UseCases
from arize.pandas.logger import Client
from arize.utils.types import Environments, ModelTypes, Schema

# ============================================================================
# Configuration
# ============================================================================

ARIZE_SPACE_KEY = os.environ.get("ARIZE_SPACE_KEY", "your_space_key")
ARIZE_API_KEY = os.environ.get("ARIZE_API_KEY", "your_api_key")
MODEL_ID = "phone-defect-detection-v1"
MODEL_VERSION = "1.0.0"

# Auto-Embeddings settings
EMBEDDING_MODEL = "google/vit-base-patch16-224-in21k"
EMBEDDING_BATCH_SIZE = 100


# ============================================================================
# Step 1: Video -> Frame Extraction (Customer Pipeline)
# ============================================================================

def extract_frames_from_video(
    video_path: str,
    output_dir: str,
    frame_interval: int = 30,  # Extract every 30 frames (1 frame per second @ 30fps)
) -> list[str]:
    """
    Extract frames from a video.

    Note: This part is NOT automated by Arize - customer pipeline required

    Args:
        video_path: Input video path
        output_dir: Directory to save frames
        frame_interval: Frame extraction interval

    Returns:
        List of extracted frame image paths
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    frame_paths = []
    frame_count = 0
    saved_count = 0

    video_name = Path(video_path).stem

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            frame_path = os.path.join(output_dir, f"{video_name}_frame_{saved_count:05d}.jpg")
            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Extracted {saved_count} frames from {video_path}")
    return frame_paths


# ============================================================================
# Step 2: Feature Extraction (Customer Business Logic)
# ============================================================================

def extract_image_features(image_path: str) -> dict:
    """
    Extract features from an image.

    Note: This part is also NOT automated by Arize - customer business logic required

    Args:
        image_path: Image file path

    Returns:
        Extracted feature dictionary
    """
    img = cv2.imread(image_path)
    if img is None:
        return {}

    # Basic image quality metrics
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Brightness (mean brightness)
    brightness = np.mean(gray) / 255.0

    # Sharpness (Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharpness = min(laplacian_var / 1000.0, 1.0)  # Normalized

    # Contrast (standard deviation)
    contrast = np.std(gray) / 128.0

    return {
        "brightness": round(brightness, 4),
        "sharpness": round(sharpness, 4),
        "contrast": round(contrast, 4),
    }


def get_phone_metadata(image_path: str) -> dict:
    """
    Extract phone metadata from image/video.

    Note: In practice, this should come from filename, separate DB, or classification model

    Args:
        image_path: Image file path

    Returns:
        Phone metadata dictionary
    """
    # Example: Parse metadata from filename
    # In real implementation, use DB lookup or classification model
    filename = Path(image_path).stem.lower()

    # Simple rule-based example
    phone_models = {
        "flip": "Galaxy Z Flip5",
        "fold": "Galaxy Z Fold5",
        "s24": "Galaxy S24 Ultra",
        "iphone": "iPhone 15 Pro",
    }

    detected_model = "Unknown"
    for key, model in phone_models.items():
        if key in filename:
            detected_model = model
            break

    return {
        "phone_model": detected_model,
        "manufacturer": "Samsung" if "Galaxy" in detected_model else "Apple" if "iPhone" in detected_model else "Unknown",
    }


# ============================================================================
# Step 3: DataFrame Construction + Arize Auto-Embeddings ✅
# ============================================================================

def build_dataframe_with_auto_embeddings(
    image_paths: list[str],
    predictions: Optional[list[str]] = None,
    actuals: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Build a DataFrame for Arize from a list of image paths.

    Key point: Embeddings are auto-generated by Arize Auto-Embeddings! ✅

    Args:
        image_paths: List of image file paths
        predictions: Model prediction results (defect/normal, etc.)
        actuals: Actual labels (if available)

    Returns:
        DataFrame ready for Arize
    """
    records = []

    for i, img_path in enumerate(image_paths):
        # Generate basic identifiers
        prediction_id = str(uuid.uuid4())
        timestamp = datetime.now() - timedelta(hours=len(image_paths) - i)

        # Feature extraction (manual - customer logic)
        image_features = extract_image_features(img_path)
        phone_metadata = get_phone_metadata(img_path)

        record = {
            "prediction_id": prediction_id,
            "prediction_ts": timestamp,
            "image_path": img_path,
            # Features
            **image_features,
            **phone_metadata,
            # Predictions (example)
            "prediction_label": predictions[i] if predictions else "normal",
            "prediction_score": np.random.uniform(0.7, 0.99),  # In practice, use model output
        }

        # Actual label (if available)
        if actuals:
            record["actual_label"] = actuals[i]

        records.append(record)

    df = pd.DataFrame(records)

    # ========================================
    # 🎯 Arize Auto-Embeddings - Core Section!
    # ========================================
    print("Generating embeddings with Arize Auto-Embeddings...")

    generator = EmbeddingGenerator.from_use_case(
        use_case=UseCases.CV.IMAGE_CLASSIFICATION,
        model_name=EMBEDDING_MODEL,
        batch_size=EMBEDDING_BATCH_SIZE,
    )

    # Just provide image paths and embeddings are auto-generated! ✅
    df["image_embedding"] = generator.generate_embeddings(
        local_image_path_col=df["image_path"]
    )

    print(f"Generated embeddings for {len(df)} images")
    print(f"Embedding dimension: {len(df['image_embedding'].iloc[0])}")

    return df


# ============================================================================
# Step 4: Send to Arize
# ============================================================================

def log_to_arize(
    df: pd.DataFrame,
    environment: Environments = Environments.PRODUCTION,
) -> None:
    """
    Send DataFrame to Arize.

    Args:
        df: DataFrame to send
        environment: Environment (PRODUCTION, STAGING, etc.)
    """
    client = Client(
        space_key=ARIZE_SPACE_KEY,
        api_key=ARIZE_API_KEY,
    )

    # Define schema
    schema = Schema(
        prediction_id_column_name="prediction_id",
        timestamp_column_name="prediction_ts",
        prediction_label_column_name="prediction_label",
        prediction_score_column_name="prediction_score",
        actual_label_column_name="actual_label" if "actual_label" in df.columns else None,
        feature_column_names=[
            "brightness",
            "sharpness",
            "contrast",
            "phone_model",
            "manufacturer",
        ],
        embedding_feature_column_names={
            "image_embedding": "image_embedding",
        },
    )

    # Log to Arize
    response = client.log(
        dataframe=df,
        schema=schema,
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        model_type=ModelTypes.SCORE_CATEGORICAL,
        environment=environment,
    )

    if response.status_code == 200:
        print(f"✅ Successfully logged {len(df)} records to Arize")
    else:
        print(f"❌ Failed to log to Arize: {response.text}")


# ============================================================================
# Main Pipeline
# ============================================================================

def run_pipeline(
    video_paths: Optional[list[str]] = None,
    image_paths: Optional[list[str]] = None,
    output_dir: str = "./extracted_frames",
) -> pd.DataFrame:
    """
    Run the complete pipeline.

    Args:
        video_paths: List of video paths to process
        image_paths: List of image paths to process (instead of videos)
        output_dir: Directory for extracted frames

    Returns:
        Generated DataFrame
    """
    all_image_paths = []

    # Extract frames from videos
    if video_paths:
        for video_path in video_paths:
            frames = extract_frames_from_video(video_path, output_dir)
            all_image_paths.extend(frames)

    # Use images directly
    if image_paths:
        all_image_paths.extend(image_paths)

    if not all_image_paths:
        raise ValueError("No images to process. Provide video_paths or image_paths.")

    # Build DataFrame + Auto-Embeddings
    df = build_dataframe_with_auto_embeddings(all_image_paths)

    # Send to Arize
    log_to_arize(df)

    return df


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Example 1: Process directly from image folder
    # image_folder = "./sample_images"
    # image_paths = list(Path(image_folder).glob("*.jpg"))
    # df = run_pipeline(image_paths=[str(p) for p in image_paths])

    # Example 2: Extract frames from video then process
    # video_paths = ["./videos/claim_001.mp4", "./videos/claim_002.mp4"]
    # df = run_pipeline(video_paths=video_paths)

    print("""
    ============================================================
    Phone Defect Detection - Arize Auto-Embeddings Pipeline
    ============================================================

    Usage:

    1. Set environment variables:
       export ARIZE_SPACE_KEY="your_space_key"
       export ARIZE_API_KEY="your_api_key"

    2. Process images:
       from phone_defect_arize_pipeline import run_pipeline
       df = run_pipeline(image_paths=["img1.jpg", "img2.jpg"])

    3. Process videos:
       df = run_pipeline(video_paths=["video1.mp4"])

    ============================================================

    What Arize Auto-Embeddings supports:
    ✅ Image -> Auto embedding generation

    What requires customer pipeline:
    ❌ Video -> Frame extraction
    ❌ Feature extraction (brightness, phone_model, etc.)
    ❌ DataFrame construction (prediction_id, timestamp, etc.)

    ============================================================
    """)
