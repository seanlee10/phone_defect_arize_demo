# Phone Damage Assessment Model - Arize Demo

## 📱 Use Case

An insurance company receives video submissions from customers filing damage claims. This CV model analyzes 1-minute videos to assess device condition and predict damage severity.

- **Input**: 1-minute customer-submitted video (60fps × 60sec = 3,600 frames)
- **Video Content**: Customer films all sides of phone (front, sides, back)
- **Output**: Damage classification (damaged / normal) with severity score
- **Business Impact**: Faster claim processing, fraud detection, consistent assessments

---

## 🎯 Demo Scenario: Detecting Drift

### The Story

The insurance company's ML model has been performing well—until a new product launches.

**Scenario: Launch of "Foldable Phone Protection Plan"**

```
[Normal Period]
- Phone models: Balanced mix (~25% each)
- Video quality: 70% filmed in optimal lighting
- Damage rate: ~8% of claims approved

        ↓ New insurance product launches ↓

[Drift Period]
- Phone models: Galaxy Z Flip5 surges to 65%
- Video quality: 40% filmed in dim lighting
- Damage rate: 20%+ flagged as damaged
- Model struggles with foldable phone assessments
```

### Why This Drift Occurs

1. **New customer segment**: Foldable phone owners have different filming habits
2. **Device complexity**: Hinges and flexible screens show different damage patterns
3. **Model training gap**: Original model had limited foldable phone examples

### Expected Drift Patterns

| Drift Type | Indicator | Baseline | Drifted |
|------------|-----------|----------|---------|
| Feature Drift | phone_model (Z Flip5 ratio) | 25% | 65% |
| Feature Drift | lighting_condition (dim ratio) | 10% | 40% |
| Feature Drift | video_brightness | 0.3–0.9 | 0.2–0.7 |
| Prediction Drift | Damage prediction ratio | 8% | 20%+ |

---

## 📁 File Structure

```
phone_damage_assessment/
├── 01_generate_sample_data.py   # Generate sample datasets
├── 02_upload_to_arize.py        # Upload to Arize
├── 03_analyze_drift_local.py    # Local drift analysis (no Arize needed)
├── train_data.parquet           # (generated) Training data
├── prod_data.parquet            # (generated) Production data
└── README.md                    # This file
```

---

## 🚀 Getting Started

### Step 1: Install Dependencies

```bash
pip install arize pandas numpy pyarrow scikit-learn scipy
```

### Step 2: Generate Sample Data

```bash
python 01_generate_sample_data.py
```

**Output:**
- `train_data.parquet`: 5,000 training samples
- `prod_data.parquet`: 4,000 production samples (2,000 normal + 2,000 drifted)

### Step 3: Local Drift Analysis (Optional)

```bash
python 03_analyze_drift_local.py
```

Analyze drift with PSI calculations without needing Arize.

### Step 4: Upload to Arize

1. Edit `02_upload_to_arize.py` with your credentials:
```python
SPACE_ID = "YOUR_SPACE_ID"  # From Arize Space Settings
API_KEY = "YOUR_API_KEY"    # From Arize Space Settings
```

2. Run the upload:
```bash
python 02_upload_to_arize.py
```

3. Configure model in Arize Console:
   - Set **Baseline** → Training Version v1.0
   - Set **Positive Class** → damaged
   - Wait 10–15 minutes for data indexing

---

## 📊 Data Schema

### Features (Model Inputs)

| Feature | Type | Description |
|---------|------|-------------|
| video_brightness | float | Average brightness (0–1) |
| video_sharpness | float | Focus clarity (0–1) |
| video_fps | int | Frame rate |
| phone_model | string | Device model name |
| phone_color | string | Device color |
| inspection_angle_coverage | float | Coverage of all sides (0–1) |
| lighting_condition | string | Lighting (optimal / bright / dim) |
| camera_distance_cm | float | Camera distance in cm |
| front_anomaly_score | float | Anomaly score for front |
| left_side_anomaly_score | float | Anomaly score for left side |
| right_side_anomaly_score | float | Anomaly score for right side |
| back_anomaly_score | float | Anomaly score for back |

### Embedding

| Feature | Dimension | Description |
|---------|-----------|-------------|
| video_embedding | 512 | Averaged frame embeddings from CNN/ViT |

### Prediction & Actual

| Column | Type | Description |
|--------|------|-------------|
| prediction_label | string | Model output (damaged / normal) |
| prediction_score | float | Damage probability (0–1) |
| actual_label | string | Ground truth (damaged / normal) |
| actual_score | float | Binary (0 or 1) |

---

## 🔍 What to Check in Arize

### 1. Performance Tab

- **Performance Over Time**: Watch for MAPE/error spikes around Day 15
- **Worst Performing Slices**: Identify struggling segments
  - Example: `phone_model = Galaxy_Z_Flip5` shows 14% higher error

### 2. Drift Tab

- **Feature Drift**: Check PSI for `phone_model`, `lighting_condition`
- **Prediction Drift**: Monitor damage prediction ratio changes
- **Distribution Comparison**: Compare baseline vs current distributions

| PSI Value | Status | Action |
|-----------|--------|--------|
| < 0.1 | Stable ✅ | No action needed |
| 0.1 – 0.25 | Moderate ⚠️ | Increase monitoring |
| > 0.25 | Significant 🚨 | Investigate immediately |

### 3. Data Quality Tab

- Cardinality changes (new phone models appearing?)
- Missing values monitoring

### 4. Embeddings Tab

- UMAP visualization of video embeddings
- Compare Training vs Production clusters
- Identify new patterns the model hasn't seen

---

## 💡 Why Prediction Drift Matters for Insurance

In insurance workflows, ground truth arrives with a delay—claims adjusters need time to verify damage.

```
Insurance Claim Timeline:

Day 1:  Customer submits video
        → Model predicts: damage_score = 0.72
        → Actual damage? Unknown (needs adjuster review)

Day 5:  Adjuster verifies claim
        → Actual confirmed
        → Now we can calculate accuracy

Day 1–5: BLIND PERIOD
         ├── Can't calculate Accuracy (no verified Actuals)
         └── CAN detect Prediction Drift!
             → Early warning signal before claims go wrong
```

**Prediction Drift = Early Warning System**

Without Arize: Wait days for adjusters → discover accuracy dropped → damage already done

With Arize: Detect drift in hours → investigate immediately → prevent incorrect payouts

---

## 📈 The Value of Arize

| Question | Arize Feature | What It Tells You |
|----------|---------------|-------------------|
| **WHEN** did accuracy drop? | Performance Tab | Exact date (correlate with product launches) |
| **WHY** did it drop? | Drift Tab | Customer segment shift, video quality change |
| **WHERE** is it struggling? | Worst Slices | Foldable phones, dim lighting videos |
| **WHAT** changed internally? | Embeddings | New damage patterns model hasn't seen |

### Before vs After Arize

| Traditional Approach | With Arize |
|---------------------|------------|
| Wait for adjusters to verify (days/weeks) | Detect drift within hours |
| Manually sample claims to find issues | Automated slice analysis |
| "Claims accuracy seems off lately" | "Z Flip5 accuracy dropped 14% on Jan 15" |
| Reactive firefighting | Proactive monitoring |

---

## 📞 Support

- **Arize Documentation**: https://docs.arize.com
- **Arize Support**: sean@arize.com