import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt



from Pipeline import (
    StateNameStandardizer,ColumnNameStandardizer,
    WhitespaceTrimmmer,NumericCharacterCleaner,
    NumericConverter,MissingValueImputer,
    VoltageVoltageLevelTrendFeatureEngine,
    MonthlyConsumptionTrendFeatureEngine,
    DuplicateRemover,
)
st.set_page_config(
    page_title="Nigeria Electricity Access Classification",
    page_icon="⚡",
    layout="wide"
)

# ----------------------------------------------------------------------
# 1. LOAD ARTIFACTS
# ----------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    from pathlib import Path
import joblib
import streamlit as st


    
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- 1. DEFINE YOUR PATH & LOAD ARTIFACTS ---
# This gets the folder where app.py lives (Data sci)
APP_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    # Go straight into the Notebooks folder to find the files
    pipeline_path = os.path.join(APP_DIR, "Notebooks", "Supervised_full_production_pipeline.pkl")
    label_map_path = os.path.join(APP_DIR, "Notebooks", "cluster_label_map.pkl")
    
    # Load them
    pipeline = joblib.load(pipeline_path)
    cluster_label_map = joblib.load(label_map_path)
    return pipeline, cluster_label_map

# Run the loader once when the app starts
pipeline, cluster_label_map = load_artifacts()


# --- 2. THE REST OF YOUR STREAMLIT CODE ---
st.title("⚡ State Energy Cluster Predictor")
# ... your inputs and prediction code go here ...

@st.cache_data
def load_data():
    return pd.read_csv('../Data/Processed_Data/cleaned_data_clustered.csv')  

electricity_df = load_data()

# ----------------------------------------------------------------------
raw_features = [
    'Avg_Monthly_Consumption_Mw',
    'Total_Monthly_Consumption_Mw',
    'Grid_Reliability_Hours',
    'Population_Millions',
    'Industrial_Customers',
    'Billing_Efficiency_Pct',
    'Revenue_Collected_Million_Ngn',
    'Avg_Voltage_Level_Kv',
    'Total_Voltage_Level_Kv',
]

# ----------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------------
st.sidebar.title('⚡ Electricity Access Predictor')
page = st.sidebar.radio(
    'Navigation',
    ['Prediction', 'Data Information', 'About Model']
)

# ----------------------------------------------------------------------
# PAGE 1: PREDICTION
# ----------------------------------------------------------------------
if page == 'Prediction':
    st.title('Nigeria State Electricity Access Classification')

    tab_single, tab_batch = st.tabs(['Single State', 'Batch Prediction'])

    # ====================================================================
    # TAB 1: SINGLE STATE (one input at a time)
    # ====================================================================
    with tab_single:
        st.caption("Enter a state's characteristics to see which category it falls into.")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader('Input Features')
            st.caption("Trend features are calculated automatically by the pipeline. Since a "
                       "single new entry has no history, trend will come out as 0 — that's "
                       "expected, not a bug.")

            selected_state = st.selectbox(
                'State',
                sorted(electricity_df['State'].unique())
            )

            avg_monthly_consumption = st.number_input('Avg Monthly Consumption (MW)', 0.0, 5000.0, 500.0, 10.0)
            total_monthly_consumption = st.number_input('Total Monthly Consumption (MW)', 0.0, 50000.0, 5000.0, 100.0)
            grid_reliability = st.number_input('Grid Reliability (Hours/Day)', 0.0, 24.0, 12.0, 0.5)
            population = st.number_input('Population (Millions)', 0.0, 30.0, 3.0, 0.1)
            industrial_customers = st.number_input('Industrial Customers', 0, 100000, 500, 10)
            billing_efficiency = st.number_input('Billing Efficiency (%)', 0.0, 100.0, 60.0, 1.0)
            revenue_collected = st.number_input('Revenue Collected (Million NGN)', 0.0, 100000.0, 5000.0, 100.0)
            avg_voltage = st.number_input('Avg Voltage Level (kV)', 0.0, 500.0, 132.0, 1.0)
            total_voltage = st.number_input('Total Voltage Level (kV)', 0.0, 5000.0, 500.0, 10.0)

            prediction_btn = st.button('Predict Category', use_container_width=True)

        with col2:
            input_df = pd.DataFrame([[
                selected_state,
                avg_monthly_consumption,
                total_monthly_consumption,
                grid_reliability,
                population,
                industrial_customers,
                billing_efficiency,
                revenue_collected,
                avg_voltage,
                total_voltage,
            ]], columns=['State'] + raw_features)

            st.subheader('Input Data')
            st.dataframe(input_df)

            if prediction_btn:
                # Predict the class (highest probability class)
                predicted_class = pipeline.predict(input_df)[0]
                cluster_label = cluster_label_map.get(predicted_class, f"Class {predicted_class}")

                st.divider()
                st.subheader('Prediction Result')

                if "No" in cluster_label or "Limited" in cluster_label:
                    st.error(f'Predicted: {cluster_label} (Class {predicted_class})')
                else:
                    st.success(f'Predicted: {cluster_label} (Class {predicted_class})')

                # Calculate class prediction probabilities
                try:
                    # Get probability distributions
                    # shape: (1, n_classes)
                    probs = pipeline.predict_proba(input_df)[0]
                    
                    # Fetching target classes from Random Forest estimator
                    rf_step = pipeline.steps[-1][1]
                    classes = rf_step.classes_

                    # Map class labels to UI-friendly names
                    mapped_labels = [cluster_label_map.get(c, f"Class {c}") for c in classes]

                    # Create distribution DataFrame
                    prob_df = pd.DataFrame({
                        'Category': mapped_labels,
                        'Probability (%)': [round(p * 100, 2) for p in probs]
                    }).sort_values('Probability (%)', ascending=False)

                    st.subheader('Model Prediction Probabilities')
                    st.caption('Higher probability indicates stronger classification confidence.')
                    st.dataframe(prob_df)

                    # Plotting probability distribution bar chart
                    fig, ax = plt.subplots()
                    bars = ax.bar(prob_df['Category'], prob_df['Probability (%)'], color='#f4a300')
                    ax.set_title('Classification Confidence Levels')
                    ax.set_ylabel('Probability (%)')
                    ax.set_ylim(0, 105)
                    
                    # Add data values on top of bars
                    for bar in bars:
                        height = bar.get_height()
                        ax.annotate(f'{height}%',
                                    xy=(bar.get_x() + bar.get_width() / 2, height),
                                    xytext=(0, 3),  # 3 points vertical offset
                                    textcoords="offset points",
                                    ha='center', va='bottom')
                    
                    plt.xticks(rotation=15)
                    st.pyplot(fig)

                except (AttributeError, IndexError) as e:
                    st.caption("(Skipping confidence charts — pipeline's model step "
                               "might not support predict_proba or has an unexpected format.)")
            else:
                st.divider()
                st.info('Click the button to predict the electricity category.')

    # ====================================================================
    # TAB 2: BATCH PREDICTION (many states at once)
    # ====================================================================
    with tab_batch:
        st.caption("Predict classifications for multiple states at once — either upload a CSV "
                   "or fill in the editable table below.")

        batch_mode = st.radio(
            'Input method',
            ['Fill in a table', 'Upload a CSV'],
            horizontal=True
        )

        batch_input_df = None

        if batch_mode == 'Fill in a table':
            st.caption("Add or remove rows with the buttons in the bottom-right of the table. "
                       "'State' is optional — just for your own reference in the results.")

            # Start with a few blank rows the user can edit/add to
            starter_df = pd.DataFrame(
                [{'State': '', **{f: 0.0 for f in raw_features}} for _ in range(3)]
            )

            edited_df = st.data_editor(
                starter_df,
                num_rows='dynamic',
                use_container_width=True,
                key='batch_editor'
            )

            # Drop fully empty rows
            batch_input_df = edited_df[edited_df[raw_features].sum(axis=1) != 0].reset_index(drop=True)

            if not batch_input_df.empty:
                blank_mask = batch_input_df['State'].astype(str).str.strip() == ''
                batch_input_df.loc[blank_mask, 'State'] = [
                    f'Unnamed State {i+1}' for i in range(blank_mask.sum())
                ]

        else:
            st.caption(f"CSV must contain a 'State' column plus these feature columns: "
                       f"{', '.join(raw_features)}.")
            uploaded_file = st.file_uploader('Upload CSV', type=['csv'])
            if uploaded_file is not None:
                batch_input_df = pd.read_csv(uploaded_file)
                required_cols = ['State'] + raw_features
                missing_cols = [c for c in required_cols if c not in batch_input_df.columns]
                if missing_cols:
                    st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
                    batch_input_df = None

        if batch_input_df is not None and not batch_input_df.empty:
            st.subheader('Preview')
            st.dataframe(batch_input_df, use_container_width=True)

            if batch_input_df['State'].duplicated().any():
                st.warning(
                    "Some rows share the same State name. Your pipeline groups "
                    "rows by 'State' to compute trend features, so duplicate "
                    "State names will be treated as the same group and may "
                    "produce unexpected trend values. Consider giving each row "
                    "a unique State label unless that's intentional."
                )

            if st.button('Predict Categories for All Rows', use_container_width=True):
                model_input = batch_input_df[['State'] + raw_features]
                predictions = pipeline.predict(model_input)
                labels = [cluster_label_map.get(c, f"Class {c}") for c in predictions]

                results_df = batch_input_df.copy()
                results_df['Predicted Class'] = predictions
                results_df['Prediction Label'] = labels

                # Add prediction confidence for batch
                try:
                    probs = pipeline.predict_proba(model_input)
                    # Fetching the confidence (maximum probability) for the predicted class
                    max_probs = probs.max(axis=1)
                    results_df['Confidence (%)'] = [round(p * 100, 2) for p in max_probs]
                except AttributeError:
                    pass

                st.divider()
                st.subheader('Batch Prediction Results')
                st.dataframe(results_df, use_container_width=True)

                # Let the user download the results
                csv_bytes = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    'Download Results as CSV',
                    data=csv_bytes,
                    file_name='electricity_classifications.csv',
                    mime='text/csv',
                    use_container_width=True
                )


# ----------------------------------------------------------------------
# PAGE 2: DATA INFORMATION
# ----------------------------------------------------------------------
elif page == 'Data Information':
    st.title('Dataset Overview')

    st.subheader('Raw Data Sample')
    st.dataframe(electricity_df.head(20))

    st.subheader('Summary Statistics')
    st.dataframe(electricity_df.describe())

    st.subheader('Class Distribution')
    # Maps 'cluster' or classification column back to its real label name for display
    possible_target_cols = ['cluster', 'predicted_class', 'class']
    found_col = None
    for col in possible_target_cols:
        if col in electricity_df.columns:
            found_col = col
            break

    if found_col:
        class_counts = electricity_df[found_col].map(cluster_label_map).value_counts()
        fig, ax = plt.subplots()
        ax.bar(class_counts.index, class_counts.values, color='#4a90d9')
        ax.set_ylabel('Number of States')
        ax.set_title('States per Class')
        plt.xticks(rotation=15)
        st.pyplot(fig)
    else:
        st.warning("No classification target column found in the dataset. Run your model "
                   "against the dataset and save the predictions under a 'cluster' or 'class' column.")

# ----------------------------------------------------------------------
# PAGE 3: ABOUT MODEL
# ----------------------------------------------------------------------
else:
    st.title('About This Model')
    st.markdown("""
    This app uses a **supervised Random Forest Classifier** to assign and group Nigerian
    states based on physical electricity supply characteristics.

    **Pipeline:**
    1. Data cleaning
    2. Feature engineering
    3. Encoding (categorical features)
    4. Scaling (numeric features)
    5. Random Forest Classification (yielding class probabilities)
    """)

    st.subheader('Model Details')
    try:
        classifier_step = pipeline.steps[-1][1]
        st.write(f"Estimator Type: {type(classifier_step).__name__}")
        if hasattr(classifier_step, 'n_estimators'):
            st.write(f"Number of Decision Trees: {classifier_step.n_estimators}")
        
        # Display Feature Importance
        if hasattr(classifier_step, 'feature_importances_'):
            st.write("Overall Model Feature Importances:")
            # Note: Features can change if preprocessors drop/add columns.
            importances = pd.Series(classifier_step.feature_importances_).sort_values(ascending=False)
            st.dataframe(importances)
    except (KeyError, AttributeError):
        st.caption("Unable to load estimator details. Check pipeline definition step naming.")

    st.write("Class labels mapped in this app:")
    st.json(cluster_label_map)