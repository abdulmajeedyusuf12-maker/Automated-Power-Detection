import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

import Pipeline
from Pipeline import (
    StateNameStandardizer,ColumnNameStandardizer,
    WhitespaceTrimmmer,NumericCharacterCleaner,
    NumericConverter,MissingValueImputer,
    VoltageVoltageLevelTrendFeatureEngine,
    MonthlyConsumptionTrendFeatureEngine,
    DuplicateRemover,
)
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

st.set_page_config(
    page_title="Nigeria Electricity Access Clustering",
    page_icon="⚡",
    layout="wide"
)

# ----------------------------------------------------------------------
# 1. LOAD ARTIFACTS
# ----------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    pipeline = joblib.load('../Notebooks/Supervised_full_production_pipeline.pkl')       # your fitted full Pipeline
    cluster_label_map = joblib.load('../Notebooks/cluster_label_map.pkl')  # dict: {0: 'Has Electricity Access', 1: '...'}
    return pipeline, cluster_label_map

pipeline, cluster_label_map = load_artifacts()

@st.cache_data
def load_data():
    return pd.read_csv('../Data/Processed_Data/cleaned_data_clustered.csv')  # TODO: your dataset

electricity_df = load_data()

# ----------------------------------------------------------------------
# 2. FEATURE CONFIG — matches your actual dataset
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
    st.title('Nigeria State Electricity Access Clustering')

    tab_single, tab_batch = st.tabs(['Single State', 'Batch Prediction'])

    # ====================================================================
    # TAB 1: SINGLE STATE (one input at a time)
    # ====================================================================
    with tab_single:
        st.caption("Enter a state's characteristics to see which cluster it falls into.")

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

            # TODO: sanity-check these min/max/default values against your actual data ranges
            avg_monthly_consumption = st.number_input('Avg Monthly Consumption (MW)', 0.0, 5000.0, 500.0, 10.0)
            total_monthly_consumption = st.number_input('Total Monthly Consumption (MW)', 0.0, 50000.0, 5000.0, 100.0)
            grid_reliability = st.number_input('Grid Reliability (Hours/Day)', 0.0, 24.0, 12.0, 0.5)
            population = st.number_input('Population (Millions)', 0.0, 30.0, 3.0, 0.1)
            industrial_customers = st.number_input('Industrial Customers', 0, 100000, 500, 10)
            billing_efficiency = st.number_input('Billing Efficiency (%)', 0.0, 100.0, 60.0, 1.0)
            revenue_collected = st.number_input('Revenue Collected (Million NGN)', 0.0, 100000.0, 5000.0, 100.0)
            avg_voltage = st.number_input('Avg Voltage Level (kV)', 0.0, 500.0, 132.0, 1.0)
            total_voltage = st.number_input('Total Voltage Level (kV)', 0.0, 5000.0, 500.0, 10.0)

            prediction_btn = st.button('Predict Cluster', use_container_width=True)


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
                
                cluster = pipeline.predict(input_df)[0]
                cluster_label = cluster_label_map.get(cluster, f"Cluster {cluster}")

                st.divider()
                st.subheader('Prediction Result')

                if "No" in cluster_label or "Limited" in cluster_label:
                    st.error(f'Predicted: {cluster_label}')
                else:
                    st.success(f'Predicted: {cluster_label}')

            
                try:
                    rf_step = pipeline.named_steps['Model']  # TODO: match your step name
                    preprocessed_input = pipeline[:-1].transform(input_df)
                    probabilities = rf_step.predict_proba(preprocessed_input)[0]

                    proba_df = pd.DataFrame({
                        'Cluster': [cluster_label_map.get(c, f"Cluster {c}") for c in rf_step.classes_],
                        'Prediction Probability': probabilities
                    }).sort_values('Prediction Probability', ascending=False)

                    st.subheader('Prediction Probability by Cluster')
                    st.caption('Higher probability = stronger confidence the state belongs to that cluster.')
                    st.dataframe(proba_df)

                    fig, ax = plt.subplots()
                    ax.bar(proba_df['Cluster'], proba_df['Prediction Probability'], color='#f4a300')
                    ax.set_title('Prediction Probability by Cluster')
                    ax.set_ylabel('Probability')
                    ax.set_ylim(0, 1)
                    plt.xticks(rotation=15)
                    st.pyplot(fig)
                except (KeyError, AttributeError):
                    st.caption("(Skipping prediction probability chart — check the "
                               "'Model' step name in pipeline.named_steps, and make sure "
                               "that step is a classifier with predict_proba, e.g. "
                               "RandomForestClassifier)")
            else:
                st.divider()
                st.info('Click the button to predict the cluster.')

    # ====================================================================
    # TAB 2: BATCH PREDICTION (many states at once)
    # ====================================================================
    with tab_batch:
        st.caption("Predict clusters for multiple states at once — either upload a CSV "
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

            
            starter_df = pd.DataFrame(
                [{'State': '', **{f: 0.0 for f in raw_features}} for _ in range(3)]
            )

            edited_df = st.data_editor(
                starter_df,
                num_rows='dynamic',
                use_container_width=True,
                key='batch_editor'
            )

            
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

            if st.button('Predict Clusters for All Rows', use_container_width=True):
                
                model_input = batch_input_df[['State'] + raw_features]
                clusters = pipeline.predict(model_input)
                labels = [cluster_label_map.get(c, f"Cluster {c}") for c in clusters]

                results_df = batch_input_df.copy()
                results_df['Cluster'] = clusters
                results_df['Cluster Label'] = labels

                
                try:
                    rf_step = pipeline.named_steps['Model']  # TODO: match your step name
                    preprocessed_batch = pipeline[:-1].transform(model_input)
                    batch_probabilities = rf_step.predict_proba(preprocessed_batch)

                    class_labels = [cluster_label_map.get(c, f"Cluster {c}") for c in rf_step.classes_]

                    # Confidence in the predicted cluster
                    results_df['Prediction Probability'] = batch_probabilities.max(axis=1)

                    # Full probability breakdown, one column per cluster
                    for i, label in enumerate(class_labels):
                        results_df[f'Prob: {label}'] = batch_probabilities[:, i]
                except (KeyError, AttributeError):
                    st.caption("(Skipping prediction probabilities — check the "
                               "'Model' step name in pipeline.named_steps)")

                st.divider()
                st.subheader('Batch Prediction Results')
                st.dataframe(results_df, use_container_width=True)

                

                # Let the user download the results
                csv_bytes = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    'Download Results as CSV',
                    data=csv_bytes,
                    file_name='electricity_cluster_predictions.csv',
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

    st.subheader('Cluster Distribution')
    if 'cluster' in electricity_df.columns:  
        cluster_counts = electricity_df['cluster'].map(cluster_label_map).value_counts()
        fig, ax = plt.subplots()
        ax.bar(cluster_counts.index, cluster_counts.values, color='#4a90d9')
        ax.set_ylabel('Number of States')
        ax.set_title('States per Cluster')
        plt.xticks(rotation=15)
        st.pyplot(fig)
    else:
        st.warning("No 'cluster' column found in the dataset. Add one by running "
                    "model.predict() on your full feature set and saving it back to the CSV.")

# ----------------------------------------------------------------------
# PAGE 3: ABOUT MODEL
# ----------------------------------------------------------------------
else:
    st.title('About This Model')
    st.markdown("""
    This app uses a **supervised Random Forest classifier** to predict which
    cluster a Nigerian state belongs to, based on electricity supply
    characteristics such as consumption levels, grid reliability, voltage
    levels, and billing/revenue metrics.

    The cluster **labels themselves** were originally derived with an
    unsupervised **KMeans** model — KMeans grouped historical states into
    clusters based on similarity, and those cluster assignments were then
    manually inspected and named (e.g. "Has Electricity Access"). The
    **Random Forest** was then trained on that labeled data so that new,
    unseen states can be classified into one of those clusters directly,
    without needing to be re-clustered from scratch each time.

    **Pipeline:**
    1. Data cleaning
    2. Feature engineering
    3. Encoding (categorical features)
    4. Scaling (numeric features)
    5. KMeans clustering (offline, to generate training labels)
    6. Random Forest classifier (trained on those cluster labels, used for live prediction)

    **Why Random Forest instead of KMeans at prediction time:** unlike KMeans,
    a Random Forest is a genuine classifier, so it exposes `predict_proba()` —
    giving a real prediction probability for each cluster rather than a
    distance-to-centroid stand-in for confidence.

    **Important note on cluster labels:** the cluster labels shown in this app
    (e.g. "Has Electricity Access") were manually assigned after inspecting
    the original KMeans cluster centroids, and should be re-checked any time
    the model is retrained, since cluster numbering can shift.
    """)

    st.subheader('Model Details')
    try:
        rf_step = pipeline.named_steps['Model']  
        st.write(f"Model type: {type(rf_step).__name__}")
        st.write(f"Number of trees (n_estimators): {rf_step.n_estimators}")
        st.write(f"Number of classes/clusters: {len(rf_step.classes_)}")

        st.write("Feature importances:")
        try:
            feature_names = pipeline[:-1].get_feature_names_out()
        except AttributeError:
            feature_names = [f"Feature {i}" for i in range(len(rf_step.feature_importances_))]

        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': rf_step.feature_importances_
        }).sort_values('Importance', ascending=False)
        st.dataframe(importance_df)
    except (KeyError, AttributeError):
        st.caption("Update the 'Model' step name above to match your pipeline, "
                   "and make sure it points to your RandomForestClassifier.")

    st.write("Cluster labels used in this app:")
    st.json(cluster_label_map)