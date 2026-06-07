import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import numpy as np

# 1. PAGE CONFIG & DARK THEME SETUP
st.set_page_config(page_title="Sleep Health Dashboard", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #0B0F19; color: #E5E7EB; }
    .dashboard-title { font-size: 32px; font-weight: 700; color: #FFFFFF; margin-bottom: 5px; }
    .dashboard-subtitle { font-size: 14px; color: #9CA3AF; margin-bottom: 25px; }
    .kpi-box { padding: 10px 0px; text-align: left; }
    .kpi-label { font-size: 13px; color: #9CA3AF; margin-bottom: 2px; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-value { font-size: 28px; font-weight: 700; color: #FFFFFF; }
    div.row-widget.stRadio > div { flex-direction: row; gap: 20px; border-bottom: 1px solid #1F2937; padding-bottom: 8px; }
    div.row-widget.stRadio [data-testid="stMarkdownContainer"] p { font-size: 14px; font-weight: 500; }
    .insight-banner { background-color: #064E3B; color: #A7F3D0; padding: 12px; border-radius: 6px; font-size: 14px; margin-top: 20px; }
    .criteria-box { background-color: #111827; padding: 15px; border-radius: 6px; border: 1px solid #374151; margin-top: 15px; }
    
    /* Filter Button Styling */
    [data-testid="stMultiSelect"] > div { 
        background-color: #1F2937 !important;
        border: 2px solid #60A5FA !important;
        border-radius: 6px;
    }
    
    [data-testid="stSelectbox"] > div { 
        background-color: #1F2937 !important;
        border: 2px solid #60A5FA !important;
        border-radius: 6px;
    }
    
    [data-testid="stNumberInput"] > div > div > input {
        background-color: #1F2937 !important;
        border: 2px solid #60A5FA !important;
        color: #FFFFFF !important;
    }
    
    /* Multiselect Tag/Pill Styling */
    [data-testid="stMultiSelect"] span[data-baseweb="tag"] {
        background-color: #3B82F6 !important;
        color: #FFFFFF !important;
    }
    </style>
""", unsafe_allow_html=True)

# 2. DATA LOADING 
@st.cache_data
def load_clean_data():
    df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv", keep_default_na=False)
    
    if 'Occupation' in df.columns:
        df['Occupation'] = df['Occupation'].str.strip()
        
    if 'Blood Pressure' in df.columns:
        df[['Systolic_BP', 'Diastolic_BP']] = df['Blood Pressure'].str.split('/', expand=True).astype(float)
    
    df = df[(df['Age'] >= 20) & (df['Age'] <= 60)].reset_index(drop=True)
    return df

df = load_clean_data()

X = df.drop(['Sleep Disorder', 'Blood Pressure', 'Person ID'], axis=1, errors='ignore')
y = df['Sleep Disorder']

cat_cols = X.select_dtypes(include=['object', 'string']).columns
encoders = {}
X_encoded = X.copy()

for col in cat_cols:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X[col])
    encoders[col] = le

X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# 3. HEADER 
st.markdown("<div class='dashboard-title'>Sleep Health Quality Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='dashboard-subtitle'>Analyze sleep quality, sleep disorders, stress levels, and lifestyle predictive models.</div>", unsafe_allow_html=True)

# SIDEBAR CONTROL (moved before KPIs so filtered_df is available)
st.sidebar.markdown("### Dashboard Filters")

# Gender Filter
selected_gender = st.sidebar.multiselect("Select Gender", options=sorted(df['Gender'].unique()), default=list(df['Gender'].unique()))

# Age Range Filter
age_range = st.sidebar.slider("Age Range", min_value=int(df['Age'].min()), max_value=int(df['Age'].max()), value=(int(df['Age'].min()), int(df['Age'].max())))

# Occupation Filter
selected_occupation = st.sidebar.multiselect("Occupation", options=sorted(df['Occupation'].unique()), default=list(df['Occupation'].unique()))

# BMI Category Filter
selected_bmi = st.sidebar.multiselect("BMI Category", options=sorted(df['BMI Category'].unique()), default=list(df['BMI Category'].unique()))

# Sleep Disorder Filter
selected_disorder = st.sidebar.multiselect("Sleep Disorder Status", options=sorted(df['Sleep Disorder'].unique()), default=list(df['Sleep Disorder'].unique()))

# Stress Level Range Filter
stress_range = st.sidebar.slider("Stress Level Range", min_value=int(df['Stress Level'].min()), max_value=int(df['Stress Level'].max()), value=(int(df['Stress Level'].min()), int(df['Stress Level'].max())))

# Apply all filters
filtered_df = df[
    (df['Gender'].isin(selected_gender)) &
    (df['Age'] >= age_range[0]) & (df['Age'] <= age_range[1]) &
    (df['Occupation'].isin(selected_occupation)) &
    (df['BMI Category'].isin(selected_bmi)) &
    (df['Sleep Disorder'].isin(selected_disorder)) &
    (df['Stress Level'] >= stress_range[0]) & (df['Stress Level'] <= stress_range[1])
]

m1, m2, m3, m4, m5, m6 = st.columns(6)
with m1:
    total_records = len(filtered_df)
    st.markdown("<div class='kpi-box'><div class='kpi-label'>Total Records</div><div class='kpi-value'>{}</div></div>".format(total_records), unsafe_allow_html=True)
with m2:
    avg_sleep = filtered_df['Sleep Duration'].mean()
    st.markdown("<div class='kpi-box'><div class='kpi-label'>Avg Sleep Hours</div><div class='kpi-value'>{:.1f}h</div></div>".format(avg_sleep), unsafe_allow_html=True)
with m3:
    avg_stress = filtered_df['Stress Level'].mean()
    st.markdown("<div class='kpi-box'><div class='kpi-label'>Avg Stress Level</div><div class='kpi-value'>{:.1f}/10</div></div>".format(avg_stress), unsafe_allow_html=True)
with m4:
    avg_quality = filtered_df['Quality of Sleep'].mean()
    st.markdown("<div class='kpi-box'><div class='kpi-label'>Avg Sleep Quality</div><div class='kpi-value'>{:.1f}/10</div></div>".format(avg_quality), unsafe_allow_html=True)
with m5:
    normal_pct = (filtered_df['Sleep Disorder'].value_counts(normalize=True).get('None', 0)) * 100
    st.markdown("<div class='kpi-box'><div class='kpi-label'>Normal Sleep %</div><div class='kpi-value'>{:.1f}%</div></div>".format(normal_pct), unsafe_allow_html=True)
with m6:
    disorder_count = len(filtered_df[filtered_df['Sleep Disorder'] != 'None'])
    st.markdown("<div class='kpi-box'><div class='kpi-label'>With Disorders</div><div class='kpi-value'>{}</div></div>".format(disorder_count), unsafe_allow_html=True)

# 4. NAVIGATION MENU
current_tab = st.radio("Navigation", ["Overview & Dataset", "Sleep Profile Analytics", "Model Parameters & Prediction"], label_visibility="collapsed")
st.markdown("<br>", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Parameters")
chosen_model = st.sidebar.selectbox("Select ML Model", ["Logistic Regression", "Random Forest", "K-Nearest Neighbors (KNN)"])

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

if chosen_model == "Logistic Regression":
    st.sidebar.markdown("**Concept:** Draws a clear line to separate clean data categories.")
    param_c = st.sidebar.slider("Inverse Regularization Strength (C)", 0.01, 10.0, 1.0, step=0.1)
    model = LogisticRegression(C=param_c, max_iter=1000, random_state=42).fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_scaled))

elif chosen_model == "Random Forest":
    st.sidebar.markdown("**Concept:** Combines a crowd of smart decision trees to vote for the best answer.")
    param_estimators = st.sidebar.slider("Number of Trees (n_estimators)", 10, 200, 100, step=10)
    st.sidebar.caption("💡 **What n_estimators does:** The total number of guessing trees built. **More trees** give highly stable results, but take more computer processing time.")
    model = RandomForestClassifier(n_estimators=param_estimators, random_state=42).fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

else:
    st.sidebar.markdown("**Concept:** Classifies new rows based on their closest matching neighbors.")
    param_k = st.sidebar.slider("Number of Neighbors (k)", 1, 15, 3)
    st.sidebar.caption("💡 **What K does:** Number of close data points checked for a vote. A **small K** (like 3) makes the system highly sensitive to local details and subtle patterns.")
    model = KNeighborsClassifier(n_neighbors=param_k).fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_scaled))

# TAB 1: OVERVIEW & DATASET
if current_tab == "Overview & Dataset":
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.write("#### **Distribution of Sleep Disorders**")
        disorder_counts = filtered_df['Sleep Disorder'].value_counts()
        if len(filtered_df) > 0:
            fig1 = px.histogram(filtered_df, x='Sleep Disorder', color='Sleep Disorder', template="plotly_dark")
            fig1.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False,
                              colorway=['#10B981', '#F59E0B', '#EF4444'])
            st.plotly_chart(fig1, width='stretch')
        else:
            st.warning("No data available for this filter selection")
        
    with col_g2:
        st.write("#### **Age Distribution (Filtered Cohort)**")
        fig2 = px.histogram(filtered_df, x='Age', nbins=15, color_discrete_sequence=['#3B82F6'], template="plotly_dark")
        fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', bargap=0.1)
        st.plotly_chart(fig2, width='stretch')
    
    # Add insights based on filters
    st.markdown("---")
    col_insight1, col_insight2 = st.columns(2)
    with col_insight1:
        avg_heart_rate = filtered_df['Heart Rate'].mean()
        st.metric("Average Heart Rate (BPM)", f"{avg_heart_rate:.1f}", delta=f"({filtered_df['Heart Rate'].std():.1f} std)")
    with col_insight2:
        avg_steps = filtered_df['Daily Steps'].mean()
        st.metric("Average Daily Steps", f"{avg_steps:.0f}", delta=f"({filtered_df['Daily Steps'].std():.0f} std)")
    
    st.write("#### **Dataset Logs** — Filtered Row Count: {}".format(len(filtered_df)))
    st.dataframe(filtered_df, hide_index=True, width='stretch')

# TAB 2: SLEEP PROFILE ANALYTICS
elif current_tab == "Sleep Profile Analytics":
    st.write("### **Sleep & Lifestyle Correlation Analysis**")
    st.markdown(f"Analyzing **{len(filtered_df)} records** based on your filter selections")
    
    col_an1, col_an2 = st.columns([2, 1])
    with col_an1:
        st.write("#### **Impact Analysis Boxplots**")
        factor = st.selectbox("Choose factor to cross-analyze with Sleep Disorders:", ['Sleep Duration', 'Stress Level', 'Quality of Sleep', 'Heart Rate'])
        
        if len(filtered_df) > 0:
            fig_box = px.box(filtered_df, x='Sleep Disorder', y=factor, color='Sleep Disorder',
                             color_discrete_map={'None': '#10B981', 'Insomnia': '#F59E0B', 'Sleep Apnea': '#EF4444'}, template="plotly_dark")
            fig_box.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
            st.plotly_chart(fig_box, width='stretch', config={'displayModeBar': False})
        else:
            st.warning("No data matches your filters. Adjust the filters above.")
    
    with col_an2:
        st.write("#### **Correlation Matrix**")
        if len(filtered_df) > 1:
            df_heat = filtered_df.copy()
            df_heat['Sleep Disorder'] = df_heat['Sleep Disorder'].replace({'None': 0, 'Insomnia': 1, 'Sleep Apnea': 2})
            corr_cols = ['Sleep Duration', 'Quality of Sleep', 'Stress Level', 'Heart Rate', 'Sleep Disorder']
            corr_matrix = df_heat[corr_cols].corr()
            fig_heat = px.imshow(corr_matrix, text_auto='.2f', color_continuous_scale='balance', template="plotly_dark")
            fig_heat.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_heat, width='stretch', config={'displayModeBar': False})
        else:
            st.warning("Not enough data for correlation analysis.")

# TAB 3: MODEL PARAMETERS & PREDICTION
elif current_tab == "Model Parameters & Prediction":
    st.write("### **Machine Learning Model Evaluation**")
    
    # Get predictions for evaluation metrics
    if chosen_model == "Logistic Regression" or chosen_model == "K-Nearest Neighbors (KNN)":
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Display metrics
    met1, met2, met3, met4 = st.columns(4)
    with met1:
        st.metric("Accuracy", f"{accuracy:.2%}", delta=f"{(accuracy-0.7)*100:.1f}%")
    with met2:
        st.metric("Precision", f"{precision:.2%}")
    with met3:
        st.metric("Recall", f"{recall:.2%}")
    with met4:
        st.metric("F1-Score", f"{f1:.2%}")
    
    st.markdown("---")
    
    # Confusion Matrix
    col_cm1, col_cm2 = st.columns(2)
    with col_cm1:
        st.write("#### **Confusion Matrix**")
        cm = confusion_matrix(y_test, y_pred)
        classes = sorted(y_test.unique())
        fig_cm = px.imshow(cm, labels=dict(x="Predicted", y="Actual", color="Count"),
                          x=classes, y=classes, color_continuous_scale="Blues", template="plotly_dark")
        fig_cm.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_cm, width='stretch')
    
    with col_cm2:
        st.write("#### **Classification Report**")
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, width='stretch')
    
    st.write("### **Interactive Prediction Tool**")
    st.info(f"Currently active: **{chosen_model}** | Accuracy: **{accuracy:.2%}** | Dataset: **{len(filtered_df)} filtered records**")
    st.markdown("---")
    
    # Show filter context
    st.write("#### **Filter Context for Prediction**")
    context_col1, context_col2, context_col3 = st.columns(3)
    with context_col1:
        st.write(f"**Genders:** {', '.join(selected_gender)}")
        st.write(f"**Occupations:** {len(selected_occupation)} selected")
    with context_col2:
        st.write(f"**Age Range:** {age_range[0]} - {age_range[1]} years")
        st.write(f"**BMI:** {', '.join(selected_bmi)}")
    with context_col3:
        st.write(f"**Stress Range:** {stress_range[0]} - {stress_range[1]}/10")
        st.write(f"**Disorders:** {', '.join(selected_disorder)}")
    
    st.write("#### Run Live Classification Simulation")
    c_in1, c_in2, c_in3 = st.columns(3)
    with c_in1:
        u_gender = c_in1.selectbox("Patient Gender", df['Gender'].unique())
        u_age = c_in1.slider("Patient Age", int(df['Age'].min()), int(df['Age'].max()), int(df['Age'].median()))
        u_job = c_in1.selectbox("Occupation", df['Occupation'].unique())
        
    with c_in2:
        u_duration = c_in2.slider(
        "Sleep Duration (Hours)",
        float(df['Sleep Duration'].min()),
        float(df['Sleep Duration'].max()),
        float(df['Sleep Duration'].median()),
        0.1
    )

        u_quality = c_in2.slider(
        "Sleep Quality Rating",
        int(df['Quality of Sleep'].min()),
        int(df['Quality of Sleep'].max()),
        int(df['Quality of Sleep'].median())
    )

        u_stress = c_in2.slider(
        "Stress Level Rating",
        int(df['Stress Level'].min()),
        int(df['Stress Level'].max()),
        int(df['Stress Level'].median())
    )

        u_activity = c_in2.slider(
        "Physical Activity Level (minutes/day)",
        int(df['Physical Activity Level'].min()),
        int(df['Physical Activity Level'].max()),
        int(df['Physical Activity Level'].median())
    )
    with c_in3:
        u_bmi = c_in3.selectbox("BMI Category", df['BMI Category'].unique())
        u_heart = c_in3.number_input("Heart Rate (BPM)", int(df['Heart Rate'].min()), int(df['Heart Rate'].max()), int(df['Heart Rate'].median()))
        u_steps = c_in3.number_input("Daily Steps Count", int(df['Daily Steps'].min()), int(df['Daily Steps'].max()), int(df['Daily Steps'].median()))
        
    u_sys = st.number_input("Systolic Blood Pressure", int(df['Systolic_BP'].min()), int(df['Systolic_BP'].max()), int(df['Systolic_BP'].median()))
    u_dia = st.number_input("Diastolic Blood Pressure", int(df['Diastolic_BP'].min()), int(df['Diastolic_BP'].max()), int(df['Diastolic_BP'].median()))
    
    st.info(
        "**Understanding Blood Pressure:**\n\n"
        "**1. Systolic pressure (top number)**\n"
        "- The pressure in your arteries when your heart **contracts and pumps blood out**.\n"
        "- Example: In a reading of **120/80 mmHg**, **120** is the systolic pressure.\n\n"
        "**2. Diastolic pressure (bottom number)**\n"
        "- The pressure in your arteries when your heart **relaxes between beats and fills with blood**.\n"
        "- Example: In **120/80 mmHg**, **80** is the diastolic pressure."
    )
    
    if st.button("Run Predictive Classification", type="primary", width='stretch'):
        user_df = pd.DataFrame([{
            'Gender': u_gender, 'Age': u_age, 'Occupation': u_job,
            'Sleep Duration': u_duration, 'Quality of Sleep': u_quality,
            'Physical Activity Level': u_activity, 'Stress Level': u_stress, 'BMI Category': u_bmi,
            'Heart Rate': u_heart, 'Daily Steps': u_steps, 'Systolic_BP': u_sys, 'Diastolic_BP': u_dia
        }])
        
        for col in cat_cols:
            user_df[col] = encoders[col].transform(user_df[col])
            
        if chosen_model in ["Logistic Regression", "K-Nearest Neighbors (KNN)"]:
            user_df_scaled = scaler.transform(user_df)
            prediction = model.predict(user_df_scaled)[0]
        else:
            prediction = model.predict(user_df)[0]
            
        st.markdown("### **Model Classification Output:**")
        if prediction == "None":
            st.success("**Condition: Normal.** No major sleep issues classified.")
        elif prediction == "Insomnia":
            st.warning("**Condition: Insomnia Risk.** Statistical indicators lean towards sleep latency.")
        else:
            st.error("**Condition: Sleep Apnea Risk.** Profile metrics show strong correlation with airway breathing index drops.")

    st.markdown("""
    <div class='criteria-box'>
        <h4>How Does the Model Classify the Output?</h4>
        <p>The model analyzes statistical patterns in the dataset to form boundaries:</p>
        <ul>
            <li><b>Normal Sleep:</b> Typically driven by low stress levels (below 5), high sleep duration (7-9 hours), and optimal sleep quality ratings (7-10).</li>
            <li><b>Insomnia Risk:</b> Strongly associated with low sleep hours, low quality ratings, and high subjective stress scales caused by active lifestyle or high workloads.</li>
            <li><b>Sleep Apnea Risk:</b> Heavily correlated with physical body spikes, such as elevated blood pressure ranges (systolic over 130) and overweight BMI categories.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div class='insight-banner'><b>Best sleep health zone:</b> Individuals with Stress Levels &lt; 4 consistently maintain a 90%+ Normal Sleep profile across dataset records.</div>", unsafe_allow_html=True)

# Dataset Documentation Section
with st.expander("Dataset Documentation", expanded=False):
    st.markdown("### Dataset Variables\n"
        "**Person ID:** An identifier for each individual.\n\n"
        "**Gender:** The gender of the person (Male/Female).\n\n"
        "**Age:** The age of the person in years.\n\n"
        "**Occupation:** The occupation or profession of the person.\n\n"
        "**Sleep Duration (hours):** The number of hours the person sleeps per day.\n\n"
        "**Quality of Sleep (scale: 1-10):** A subjective rating of the quality of sleep, ranging from 1 to 10.\n\n"
        "**Physical Activity Level (minutes/day):** The number of minutes the person engages in physical activity daily.\n\n"
        "**Stress Level (scale: 1-10):** A subjective rating of the stress level experienced by the person, ranging from 1 to 10.\n\n"
        "**BMI Category:** The BMI category of the person (e.g., Underweight, Normal, Overweight).\n\n"
        "**Blood Pressure (systolic/diastolic):** The blood pressure measurement of the person, indicated as systolic pressure over diastolic pressure.\n"
        "   - **1. Systolic pressure (top number):** The pressure in your arteries when your heart **contracts and pumps blood out**. Example: In a reading of **120/80 mmHg**, **120** is the systolic pressure.\n"
        "   - **2. Diastolic pressure (bottom number):** The pressure in your arteries when your heart **relaxes between beats and fills with blood**. Example: In **120/80 mmHg**, **80** is the diastolic pressure.\n\n"
        "**Heart Rate (bpm):** The resting heart rate of the person in beats per minute.\n\n"
        "**Daily Steps:** The number of steps the person takes per day.\n\n"
        "**Sleep Disorder:** The presence or absence of a sleep disorder in the person (None, Insomnia, Sleep Apnea).")
    
    st.markdown("### Sleep Disorder Definitions\n"
        "**None:** The individual does not exhibit any specific sleep disorder.\n\n"
        "**Insomnia:** The individual experiences difficulty falling asleep or staying asleep, leading to inadequate or poor-quality sleep.\n\n"
        "**Sleep Apnea:** The individual suffers from pauses in breathing during sleep, resulting in disrupted sleep patterns and potential health risks.")

# Add filter effectiveness analysis
st.markdown("---")
st.write("### **Filter Impact Analysis**")
col_impact1, col_impact2, col_impact3 = st.columns(3)

with col_impact1:
    full_normal_rate = (df['Sleep Disorder'].value_counts(normalize=True).get('None', 0)) * 100
    filtered_normal_rate = (filtered_df['Sleep Disorder'].value_counts(normalize=True).get('None', 0)) * 100
    st.metric("Normal Sleep Rate (Filtered)", f"{filtered_normal_rate:.1f}%", delta=f"{filtered_normal_rate - full_normal_rate:.1f}%")

with col_impact2:
    full_avg_stress = df['Stress Level'].mean()
    filtered_avg_stress = filtered_df['Stress Level'].mean()
    st.metric("Avg Stress Level (Filtered)", f"{filtered_avg_stress:.1f}/10", delta=f"{filtered_avg_stress - full_avg_stress:.1f}")

with col_impact3:
    full_avg_quality = df['Quality of Sleep'].mean()
    filtered_avg_quality = filtered_df['Quality of Sleep'].mean()
    st.metric("Avg Sleep Quality (Filtered)", f"{filtered_avg_quality:.1f}/10", delta=f"{filtered_avg_quality - full_avg_quality:.1f}")