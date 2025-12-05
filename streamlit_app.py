# streamlit_app.py
import streamlit as st
import requests
import json
import pandas as pd
import time
from datetime import datetime

# Configuration
FASTAPI_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Churn Prediction App",
    page_icon="📊",
    layout="wide"
)

def check_api_health():
    """Check if FastAPI is running"""
    try:
        response = requests.get(f"{FASTAPI_URL}/health", timeout=5)
        return response.status_code == 200, response.json() if response.status_code == 200 else None
    except:
        return False, None

def make_prediction(data):
    """Make prediction using FastAPI endpoint"""
    try:
        response = requests.post(
            f"{FASTAPI_URL}/predict",
            json=data,
            timeout=10
        )
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, response.text
    except Exception as e:
        return False, str(e)

def start_retraining(params):
    """Start model retraining"""
    try:
        response = requests.post(
            f"{FASTAPI_URL}/retrain",
            json=params,
            timeout=5
        )
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, response.text
    except Exception as e:
        return False, str(e)

def get_retrain_status():
    """Get retraining status"""
    try:
        response = requests.get(f"{FASTAPI_URL}/retrain/status", timeout=5)
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, response.text
    except Exception as e:
        return False, str(e)

def retrain_sync(params):
    """Retrain model synchronously"""
    try:
        response = requests.post(
            f"{FASTAPI_URL}/retrain/sync",
            json=params,
            timeout=300  # 5 minutes timeout for training
        )
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, response.text
    except Exception as e:
        return False, str(e)

# Main app
st.title("📊 Customer Churn Prediction")
st.markdown("Predict customer churn using machine learning")

# Check API health
api_healthy, health_data = check_api_health()

if not api_healthy:
    st.error("❌ FastAPI server is not running. Please start the server with: `make api`")
    st.stop()

st.success(f"✅ API is running - Model status: {health_data.get('model_status', 'Unknown')}")

# Create tabs
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "🔄 Retrain Model", "📈 Model Status"])

with tab1:
    st.header("Make Prediction")
    st.markdown("Enter customer details to predict churn probability")
    
    # Create form for prediction
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            state = st.selectbox("State", [
                "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", 
                "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", 
                "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", 
                "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", 
                "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY"
            ])
            account_length = st.number_input("Account Length (days)", min_value=1, max_value=300, value=100)
            area_code = st.selectbox("Area Code", [408, 415, 510])
            international_plan = st.selectbox("International Plan", ["No", "Yes"])
            voice_mail_plan = st.selectbox("Voice Mail Plan", ["No", "Yes"])
            number_vmail_messages = st.number_input("Number of Voicemails", min_value=0, max_value=100, value=0)
        
        with col2:
            total_day_minutes = st.number_input("Day Minutes", min_value=0.0, max_value=400.0, value=200.0)
            total_day_calls = st.number_input("Day Calls", min_value=0, max_value=200, value=100)
            total_day_charge = st.number_input("Day Charge ($)", min_value=0.0, max_value=100.0, value=34.0)
            total_eve_minutes = st.number_input("Evening Minutes", min_value=0.0, max_value=400.0, value=200.0)
            total_eve_calls = st.number_input("Evening Calls", min_value=0, max_value=200, value=100)
            total_eve_charge = st.number_input("Evening Charge ($)", min_value=0.0, max_value=100.0, value=17.0)
        
        with col3:
            total_night_minutes = st.number_input("Night Minutes", min_value=0.0, max_value=400.0, value=200.0)
            total_night_calls = st.number_input("Night Calls", min_value=0, max_value=200, value=100)
            total_night_charge = st.number_input("Night Charge ($)", min_value=0.0, max_value=100.0, value=9.0)
            total_intl_minutes = st.number_input("International Minutes", min_value=0.0, max_value=20.0, value=10.0)
            total_intl_calls = st.number_input("International Calls", min_value=0, max_value=20, value=3)
            total_intl_charge = st.number_input("International Charge ($)", min_value=0.0, max_value=10.0, value=2.7)
            customer_service_calls = st.number_input("Customer Service Calls", min_value=0, max_value=10, value=1)
        
        submitted = st.form_submit_button("Predict Churn")
    
    if submitted:
        # Prepare data
        data = {
            "State": state,
            "Account_length": account_length,
            "Area_code": area_code,
            "International_plan": international_plan,
            "Voice_mail_plan": voice_mail_plan,
            "Number_vmail_messages": number_vmail_messages,
            "Total_day_minutes": total_day_minutes,
            "Total_day_calls": total_day_calls,
            "Total_day_charge": total_day_charge,
            "Total_eve_minutes": total_eve_minutes,
            "Total_eve_calls": total_eve_calls,
            "Total_eve_charge": total_eve_charge,
            "Total_night_minutes": total_night_minutes,
            "Total_night_calls": total_night_calls,
            "Total_night_charge": total_night_charge,
            "Total_intl_minutes": total_intl_minutes,
            "Total_intl_calls": total_intl_calls,
            "Total_intl_charge": total_intl_charge,
            "Customer_service_calls": customer_service_calls
        }
        
        # Show loading
        with st.spinner("Making prediction..."):
            success, result = make_prediction(data)
        
        if success:
            prediction = result["prediction"]
            probability = result["probability"]
            churn_status = result["churn_status"]
            
            # Display results
            st.success("Prediction completed!")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Churn Prediction", churn_status)
            
            with col2:
                st.metric("Churn Probability", f"{probability:.1%}")
            
            with col3:
                confidence = probability if prediction == 1 else (1 - probability)
                st.metric("Confidence", f"{confidence:.1%}")
            
            # Visual indicator
            if prediction == 1:
                st.error("🚨 High churn risk detected! This customer is likely to leave.")
            else:
                st.success("✅ Low churn risk. This customer is likely to stay.")
            
            # Show raw data
            with st.expander("Show prediction details"):
                st.json(result)
        
        else:
            st.error(f"Prediction failed: {result}")

with tab2:
    st.header("Retrain Model")
    st.markdown("Retrain the model with new data or different parameters")

    # ---------------------------
    # 1) STATUS CHECK (NO FORM)
    # ---------------------------
    st.subheader("Retraining Status")
    status_col1, status_col2 = st.columns([1, 3])

    with status_col1:
        if st.button("🔄 Check Status", key="check_status"):
            success, status = get_retrain_status()
            if success:
                st.session_state.last_status = status
                st.success("Status updated!")
            else:
                st.error(f"Failed to get status: {status}")

    with status_col2:
        if 'last_status' in st.session_state:
            status = st.session_state.last_status
            if status.get('status') == 'success':
                st.success("✅ Last training completed successfully!")
                if 'metrics' in status:
                    st.metric("Accuracy", f"{status['metrics'].get('accuracy', 0):.3f}")
            elif status.get('status') == 'error':
                st.error(f"❌ Last training failed: {status.get('message', 'Unknown error')}")
            elif status.get('status') == 'started':
                st.warning("⏳ Training in progress...")
            else:
                st.info("No recent training status available")

    # ---------------------------
    # 2) RETRAIN FORM (VALID)
    # ---------------------------
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Retraining Parameters")

        with st.form("retrain_form"):
            train_data_path = st.text_input("Training Data Path", value="churn-bigml-80.csv")
            test_data_path = st.text_input("Test Data Path", value="churn-bigml-20.csv")
            model_type = st.selectbox("Model Type", ["xgboost", "random_forest"])
            optimize = st.checkbox("Enable Hyperparameter Optimization", value=False)
            n_trials = st.number_input("Optimization Trials", min_value=1, max_value=200, value=20, disabled=not optimize)
            save_model = st.checkbox("Save Model After Training", value=True)

            c1, c2 = st.columns(2)
            with c1:
                async_train = st.form_submit_button("🚀 Start Async Retraining")
            with c2:
                sync_train = st.form_submit_button("⏳ Start Sync Retraining")

    # ---------------------------
    # 3) QUICK RETRAIN (NO FORM)
    # ---------------------------
    with col2:
        st.subheader("Quick Retrain Options")

        q1, q2 = st.columns(2)

        with q1:
            if st.button("🔄 Quick Retrain (Default)", key="quick_default"):
                params = {
                    "train_data_path": "churn-bigml-80.csv",
                    "test_data_path": "churn-bigml-20.csv",
                    "model_type": "xgboost",
                    "optimize": False,
                    "n_trials": 20,
                    "save_model": True
                }
                success, result = start_retraining(params)
                if success:
                    st.success("Retraining started in background!")
                    st.json(result)
                else:
                    st.error(f"Failed to start retraining: {result}")

        with q2:
            if st.button("⚡ Quick Retrain (Optimized)", key="quick_optimized"):
                params = {
                    "train_data_path": "churn-bigml-80.csv",
                    "test_data_path": "churn-bigml-20.csv",
                    "model_type": "xgboost",
                    "optimize": True,
                    "n_trials": 50,
                    "save_model": True
                }
                success, result = start_retraining(params)
                if success:
                    st.success("Optimized retraining started in background!")
                    st.json(result)
                else:
                    st.error(f"Failed to start retraining: {result}")

        st.subheader("Auto Refresh")
        auto_refresh = st.checkbox("Enable auto-refresh status every 10 seconds", value=False)

        if auto_refresh:
            st.info("Auto-refresh enabled - status will update automatically")
            time.sleep(10)
            st.rerun()

    # ---------------------------
    # 4) HANDLE FORM SUBMISSION
    # ---------------------------
    if async_train:
        params = {
            "train_data_path": train_data_path,
            "test_data_path": test_data_path,
            "model_type": model_type,
            "optimize": optimize,
            "n_trials": n_trials if optimize else 20,
            "save_model": save_model
        }

        success, result = start_retraining(params)
        if success:
            st.success("✅ Retraining started in background!")
            st.info("Use the 'Check Status' button to monitor progress.")
            st.json(result)
        else:
            st.error(f"❌ Failed to start retraining: {result}")

    if sync_train:
        params = {
            "train_data_path": train_data_path,
            "test_data_path": test_data_path,
            "model_type": model_type,
            "optimize": optimize,
            "n_trials": n_trials if optimize else 20,
            "save_model": save_model
        }

        with st.spinner("Training model... This may take several minutes."):
            success, result = retrain_sync(params)

        if success:
            st.success("✅ Retraining completed successfully!")

            if "metrics" in result:
                metrics = result["metrics"]
                st.subheader("Model Performance")

                c1, c2, c3, c4, c5 = st.columns(5)
                with c1:
                    st.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
                with c2:
                    st.metric("ROC AUC", f"{metrics.get('roc_auc', 0):.3f}")
                with c3:
                    st.metric("Log Loss", f"{metrics.get('log_loss', 0):.3f}")
                with c4:
                    st.metric("Kappa", f"{metrics.get('cohen_kappa', 0):.3f}")
                with c5:
                    st.metric("MCC", f"{metrics.get('mcc', 0):.3f}")

            st.json(result)
        else:
            st.error(f"❌ Retraining failed: {result}")


with tab3:
    st.header("Model Status & Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("API Health")
        st.json(health_data)
        
        st.subheader("Quick Actions")
        if st.button("🔄 Check Retrain Status", key="status_tab_check"):
            success, status = get_retrain_status()
            if success:
                st.session_state.last_status = status
                st.success("Status updated!")
                st.json(status)
            else:
                st.error(f"Failed to get status: {status}")
        
        if st.button("📊 Test Connection", key="test_connection"):
            success, _ = check_api_health()
            if success:
                st.success("✅ Connection successful!")
            else:
                st.error("❌ Connection failed!")
    
    with col2:
        st.subheader("System Information")
        st.info(f"FastAPI URL: {FASTAPI_URL}")
        st.info(f"Current Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        st.subheader("Usage Instructions")
        st.markdown("""
        1. **Prediction Tab**: Enter customer details to get churn predictions
        2. **Retrain Tab**: Retrain the model with new parameters
        3. **Status Tab**: Check system health and model status
        
        **Requirements**:
        - FastAPI server running on port 8000
        - Model files available in the working directory
        """)
        
        # Display last known status
        if 'last_status' in st.session_state:
            st.subheader("Last Training Status")
            status = st.session_state.last_status
            if status.get('status') == 'success':
                st.success("✅ Last training successful")
            elif status.get('status') == 'error':
                st.error("❌ Last training failed")
            elif status.get('status') == 'started':
                st.warning("⏳ Training in progress")
            else:
                st.info("No training status available")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit & FastAPI | Churn Prediction Model")

# Initialize session state for status
if 'last_status' not in st.session_state:
    success, status = get_retrain_status()
    if success:
        st.session_state.last_status = status
