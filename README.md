# Sleep Health Quality Dashboard

## 🌙 Project Overview

A machine learning-powered interactive application that predicts sleep disorders and analyzes sleep health patterns using advanced classification algorithms. The application provides real-time predictions and comprehensive data visualizations to help users understand their sleep health status.

## 📋 Problem Formulation

### Objective
Develop a predictive model to classify sleep disorders (None, Insomnia, Sleep Apnea) based on lifestyle and health metrics, enabling early intervention and personalized health recommendations.

### Target Classes
1. **Normal Sleep** - No significant sleep disorders
2. **Insomnia** - Difficulty falling/staying asleep
3. **Sleep Apnea** - Breathing interruptions during sleep

### Key Features
- Gender, Age, Occupation
- Sleep Duration, Quality of Sleep
- Stress Level, Physical Activity
- BMI Category, Heart Rate
- Daily Steps, Blood Pressure

---

## 🔬 Methodology

### Data Preparation
- **Dataset**: Sleep_health_and_lifestyle_dataset.csv
- **Sample Size**: Filtered records (Age 20-60)
- **Train-Test Split**: 80-20 ratio
- **Preprocessing**: 
  - Label encoding for categorical variables
  - Standard scaling for numerical features
  - Missing value handling

### Feature Engineering
- Systolic and Diastolic BP separation from combined values
- Age-stratified analysis
- Occupation-based grouping
- Stress-sleep quality correlation analysis

### Models Implemented

#### 1. **Logistic Regression**
- **Concept**: Linear decision boundary classification
- **Hyperparameter**: Inverse Regularization Strength (C)
  - Controls model complexity and overfitting
  - Range: 0.01 to 10.0
- **Use Case**: Interpretable baseline model

#### 2. **Random Forest**
- **Concept**: Ensemble of decision trees with voting
- **Hyperparameter**: Number of Trees (n_estimators)
  - More trees = more stable predictions
  - Range: 10 to 200 trees
- **Use Case**: Handles non-linear relationships well

#### 3. **K-Nearest Neighbors (KNN)**
- **Concept**: Instance-based classification using proximity
- **Hyperparameter**: Number of Neighbors (k)
  - Lower k = sensitive to local patterns
  - Range: 1 to 15
- **Use Case**: Non-parametric flexible classification

---

## 📊 Evaluation Results

The application displays comprehensive evaluation metrics:

### Metrics Calculated
1. **Accuracy** - Overall correct predictions percentage
2. **Precision** - True positive rate among predictions
3. **Recall** - True positive rate among actual positives
4. **F1-Score** - Harmonic mean of precision and recall

### Model Comparison
- Compare across different hyperparameter values
- Confusion matrices for each model
- Classification reports with per-class metrics

---

## 🎨 User Interface Components

### Dashboard Features

#### 1. **Overview & Dataset Tab**
- Sleep disorder distribution visualization
- Age distribution histogram
- Dataset preview with filter by gender
- Key performance indicators (KPIs)

#### 2. **Sleep Profile Analytics Tab**
- Impact analysis boxplots
- Cross-factor analysis
- Correlation matrix heatmap
- Stress level vs. sleep quality relationships

#### 3. **Model Parameters & Prediction Tab**
- Real-time model performance metrics
- Confusion matrix visualization
- Classification reports
- Live prediction tool with patient input
- Interactive hyperparameter adjustment

### Sidebar Controls
- **Dashboard Filters**: Gender selection
- **Model Selection**: Choose ML algorithm
- **Hyperparameter Tuning**: Adjust model parameters
- **Concept Explanations**: Educational tooltips

---

## 🚀 Deployment Instructions

### Prerequisites
```bash
Python >= 3.8
pip install -r requirements.txt
```

### Local Testing
```bash
streamlit run app.py
```
Access at: `http://localhost:8501`

### Streamlit Community Cloud Deployment

#### Step 1: Prepare GitHub Repository
```bash
# Initialize git repository (if not already done)
git init
git add .
git commit -m "Initial commit: Sleep Health Dashboard"

# Create GitHub repository and push
git remote add origin https://github.com/YOUR_USERNAME/sleep-health-dashboard.git
git push -u origin main
```

#### Step 2: Create requirements.txt
```bash
streamlit>=1.28.0
pandas>=1.5.0
plotly>=5.13.0
scikit-learn>=1.3.0
numpy>=1.24.0
```

#### Step 3: Deploy on Streamlit Cloud
1. Go to [Streamlit Cloud](https://share.streamlit.io)
2. Click "New app"
3. Connect GitHub repository
4. Select this repository
5. Select branch: `main`
6. Select file: `app.py`
7. Click "Deploy"

#### Step 4: Configuration (Optional)
Create `.streamlit/config.toml`:
```toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#0B0F19"
secondaryBackgroundColor = "#1F2937"
textColor = "#FFFFFF"
font = "sans serif"

[server]
maxUploadSize = 200
```

### URL Access After Deployment
```
https://YOUR_USERNAME-sleep-health-dashboard.streamlit.app
```

---

## 📈 Key Insights

### Sleep Health Patterns
- **Low Stress Zone**: Stress Level < 4 → 90%+ Normal Sleep classification
- **Sleep Duration Impact**: 7-9 hours optimal; below 6 hours increases disorder risk
- **Quality vs. Duration**: Sleep quality more predictive than duration alone
- **BMI Factor**: Elevated BMI correlates with Sleep Apnea diagnosis

### Model Recommendations
1. **For Accuracy**: Random Forest with 100+ trees
2. **For Interpretability**: Logistic Regression with C=1.0
3. **For Real-Time**: KNN with k=3 (fastest inference)

---

## 📊 Project Structure
```
ALP data science/
├── app.py                                 # Main Streamlit application
├── Sleep_health_and_lifestyle_dataset.csv # Training data
├── requirements.txt                       # Python dependencies
├── README.md                              # This file
├── PROJECT_PRESENTATION.md                # Presentation guide
└── DEPLOYMENT_NOTES.md                    # Additional deployment info
```

---

## 🔧 Technical Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| ML Models | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Deployment | Streamlit Community Cloud |
| Version Control | Git/GitHub |

---

## 👥 Usage Instructions

### For End Users
1. Open the deployed application
2. Use sidebar filters to view specific demographics
3. Adjust model hyperparameters to see impact
4. Input patient data to get predictions
5. Interpret results with provided explanations

### For Developers
1. Modify models in lines 76-98
2. Add new features in the data preprocessing section
3. Customize visualizations using Plotly
4. Adjust styling in CSS section (lines 17-27)

---

## 📝 Presentation Talking Points

1. **Problem & Impact**
   - Sleep disorders affect 70 million Americans
   - Early detection enables preventive care
   - ML provides objective assessment

2. **Data & Methodology**
   - 374 samples across demographics
   - 11 lifestyle/health features
   - Multi-algorithm comparison approach

3. **Model Performance**
   - Demonstrate live hyperparameter effects
   - Show confusion matrices
   - Compare accuracy metrics

4. **Deployment**
   - Live cloud accessibility
   - Real-time predictions
   - Scalable infrastructure

5. **Future Enhancements**
   - Deep learning models
   - Real wearable data integration
   - Personalized recommendations
   - Mobile app version

---

## 📞 Support & Troubleshooting

### Common Issues

**Issue**: CSV file not found
```bash
# Ensure CSV is in same directory as app.py
ls -la Sleep_health_and_lifestyle_dataset.csv
```

**Issue**: Import errors
```bash
pip install --upgrade scikit-learn pandas plotly streamlit
```

**Issue**: Slow predictions on Streamlit Cloud
- Increase model training cache
- Reduce dataset size
- Optimize feature scaling

---

## 📜 License & Attribution

This project uses publicly available sleep health dataset for educational purposes in Applied Data Science course.

---

## 🎓 Learning Outcomes

Students will demonstrate:
- ✅ End-to-end ML pipeline development
- ✅ Interactive web application design
- ✅ Model hyperparameter tuning
- ✅ Performance evaluation and comparison
- ✅ Cloud deployment skills
- ✅ Technical communication abilities

---

**Last Updated**: June 2026  
**Version**: 1.0  
**Status**: Deployed on Streamlit Community Cloud
