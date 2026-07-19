import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from tensorflow import keras
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Multimodal Parkinson's Disease Progression Prediction",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded")

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .explanation-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
    }
    .stAlert {
        border-radius: 10px;
    }
    .severity-explanation {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def get_default_feature_names():
    """Generate default feature names (97 features)"""
    features = []
    features.extend(['visit_month', 'visit_number', 'time_since_first', 'time_to_last',
                     'visit_gap', 'visit_gap_std', 'visit_regularity'])
    features.extend(['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4'])
    for score in ['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4']:
        features.extend([f'{score}_delta', f'{score}_velocity',
                        f'{score}_cumchange', f'{score}_acceleration'])
    features.extend(['protein_mean', 'protein_std', 'protein_min', 'protein_max',
                     'protein_median', 'protein_range', 'protein_cv'])
    features.extend(['peptide_mean', 'peptide_std', 'peptide_min', 'peptide_max',
                     'peptide_median', 'peptide_range', 'peptide_count'])
    features.extend(['community', 'degree_centrality', 'betweenness_centrality',
                     'clustering_coef'])
    features.extend([f'latent_{i}' for i in range(32)])
    updrs_cols = ['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4']
    for i, col1 in enumerate(updrs_cols):
        for col2 in updrs_cols[i+1:]:
            if len(features) < 97:
                features.append(f'{col1}_{col2}_product')
    while len(features) < 97:
        features.append(f'feature_{len(features)}')
    return features[:97]

@st.cache_resource
def load_models(base_path):
    """Load all trained models"""
    models = {}
    loading_status = {'success': [], 'failed': [], 'missing': []}
    
    model_files = {
        'sequence_scaler': 'sequence_scaler.pkl',
        'protein_scaler': 'protein_scaler.pkl',
        'protein_imputer': 'protein_imputer.pkl',
    }
    
    for target in ['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4']:
        model_files[f'xgb_{target}'] = f'xgb_{target}.pkl'
        model_files[f'lgb_{target}'] = f'lgb_{target}.pkl'
        model_files[f'cat_{target}'] = f'cat_{target}.pkl'
        model_files[f'meta_ridge_{target}'] = f'meta_ridge_{target}.pkl'
        model_files[f'meta_mlp_{target}'] = f'meta_mlp_{target}.pkl'
    
    for key, filename in model_files.items():
        filepath = Path(base_path) / filename
        if not filepath.exists():
            loading_status['missing'].append(key)
            continue
        try:
            if filepath.suffix == '.keras':
                models[key] = keras.models.load_model(filepath)
            elif filepath.suffix == '.pkl':
                models[key] = joblib.load(filepath)
            loading_status['success'].append(key)
        except Exception as e:
            loading_status['failed'].append((key, str(e)))
    
    try:
        feature_path = Path(base_path).parent / 'feature_names.json'
        if feature_path.exists():
            with open(feature_path, 'r') as f:
                models['feature_names'] = json.load(f)
                loading_status['success'].append('feature_names')
        else:
            models['feature_names'] = get_default_feature_names()
            loading_status['success'].append('feature_names (default)')
    except:
        models['feature_names'] = get_default_feature_names()
        loading_status['success'].append('feature_names (default)')
    
    return models, loading_status

def create_feature_vector(input_data, models):
    """Create feature vector - ensures NO None values"""
    expected_features = models.get('feature_names', get_default_feature_names())
    
    # Initialize with 0.0 (not None)
    features = {}
    for feat in expected_features:
        features[feat] = 0.0
    
    # Mapping with explicit None handling
    feature_mapping = {
        'visit_month': input_data.get('visit_month', 0),
        'visit_number': input_data.get('visit_number', 1),
        'time_since_first': input_data.get('visit_month', 0),
        'updrs_1': input_data.get('updrs_1', 0),
        'updrs_2': input_data.get('updrs_2', 0),
        'updrs_3': input_data.get('updrs_3', 0),
        'updrs_4': input_data.get('updrs_4', 0),
        'visit_gap': input_data.get('visit_gap', 0),
        'visit_regularity': input_data.get('visit_regularity', 1.0),
        'protein_mean': input_data.get('protein_mean', 0),
        'protein_std': input_data.get('protein_std', 0),
        'peptide_mean': input_data.get('peptide_mean', 0),
        'peptide_count': input_data.get('peptide_count', 0),
        'community': input_data.get('community', 0),
        'degree_centrality': input_data.get('degree_centrality', 0.5),
        'betweenness_centrality': input_data.get('betweenness_centrality', 0.3),
        'clustering_coef': input_data.get('clustering_coef', 0.4),
    }
    
    # Update features, converting None to 0.0
    for key, value in feature_mapping.items():
        if key in features:
            if value is None or pd.isna(value):
                features[key] = 0.0
            else:
                try:
                    features[key] = float(value)
                except:
                    features[key] = 0.0
    
    # Create DataFrame with exact column order
    df = pd.DataFrame([features])
    df = df[expected_features]
    
    # Final safety: ensure no None/NaN in DataFrame
    df = df.fillna(0.0)
    
    return df

def predict_with_ensemble(features_df, models, target):
    """Generate predictions - SKIP LightGBM if it fails"""
    predictions = []
    model_names = []
    
    try:
        xgb_model = models.get(f'xgb_{target}')
        if xgb_model is None:
            return None
        
        # Get expected features
        try:
            expected_features = xgb_model.get_booster().feature_names
            if not expected_features:
                expected_features = models.get('feature_names')
        except:
            expected_features = models.get('feature_names')
        
        # Prepare features
        X = features_df.copy()
        for feat in expected_features:
            if feat not in X.columns:
                X[feat] = 0.0
        X = X[expected_features]
        
        # Ensure no None/NaN
        X = X.fillna(0.0)
        X_array = X.values.astype('float64')
        
        # Reshape if needed
        if len(X_array.shape) == 1:
            X_array = X_array.reshape(1, -1)
        
        # XGBoost prediction (primary)
        try:
            xgb_pred = float(xgb_model.predict(X_array)[0])
            predictions.append(xgb_pred)
            model_names.append('xgb')
        except Exception as e:
            st.error(f"XGBoost failed for {target}: {str(e)}")
            return None
        
        # LightGBM - wrapped in comprehensive try-except
        lgb_model = models.get(f'lgb_{target}')
        if lgb_model:
            try:
                # LightGBM has internal None checks - convert to list then back
                X_list = X_array.tolist()
                X_clean = np.array(X_list, dtype=np.float64)
                
                lgb_pred = lgb_model.predict(X_clean)[0]
                lgb_pred = float(lgb_pred)
                predictions.append(lgb_pred)
                model_names.append('lgb')
            except Exception as e:
                # Silently skip LightGBM if it fails
                pass
        
        # CatBoost
        cat_model = models.get(f'cat_{target}')
        if cat_model:
            try:
                cat_pred = float(cat_model.predict(X_array)[0])
                predictions.append(cat_pred)
                model_names.append('cat')
            except:
                pass
        
        if predictions:
            return {
                'ensemble': float(np.mean(predictions)),
                'predictions': predictions,
                'model_names': model_names,
                'num_models': len(predictions)
            }
        return None
    
    except Exception as e:
        st.error(f"Ensemble error for {target}: {str(e)}")
        return None

def predict_with_meta_learner(features_df, base_predictions, models, target):
    """Meta-learner with correct feature count"""
    try:
        ridge_model = models.get(f'meta_ridge_{target}')
        if ridge_model is None:
            return {'final': float(base_predictions['ensemble']), 'fallback': True}
        
        # Get expected features
        try:
            n_features_expected = ridge_model.n_features_in_
        except:
            n_features_expected = 25
        
        # Create meta features (essential features + base prediction)
        meta_input = []
        essential_cols = ['visit_month', 'visit_number', 'updrs_1', 'updrs_2', 
                         'updrs_3', 'updrs_4', 'protein_mean', 'protein_std',
                         'peptide_mean', 'peptide_count']
        
        for col in essential_cols:
            if col in features_df.columns:
                val = features_df[col].iloc[0]
                meta_input.append(0.0 if pd.isna(val) or val is None else float(val))
            else:
                meta_input.append(0.0)
        
        # Add base prediction
        meta_input.append(float(base_predictions['ensemble']))
        
        # Pad to expected size
        while len(meta_input) < n_features_expected:
            meta_input.append(0.0)
        meta_input = meta_input[:n_features_expected]
        
        X_meta = np.array(meta_input, dtype=np.float64).reshape(1, -1)
        
        # Ridge prediction
        meta_predictions = []
        try:
            ridge_pred = float(ridge_model.predict(X_meta)[0])
            meta_predictions.append(ridge_pred)
        except:
            pass
        
        # MLP prediction
        mlp_model = models.get(f'meta_mlp_{target}')
        if mlp_model:
            try:
                mlp_pred = float(mlp_model.predict(X_meta)[0])
                meta_predictions.append(mlp_pred)
            except:
                pass
        
        if meta_predictions:
            final_pred = np.average(meta_predictions, weights=[0.6, 0.4][:len(meta_predictions)])
            return {
                'final': float(final_pred),
                'num_meta': len(meta_predictions),
                'fallback': False
            }
        
        return {'final': float(base_predictions['ensemble']), 'fallback': True}
    
    except:
        return {'final': float(base_predictions['ensemble']), 'fallback': True}

def get_severity_info(score, target_type):
    """Get severity level with detailed explanation of WHY"""
    explanations = {
        'updrs_1': {
            'mild': {
                'label': 'Mild Cognitive/Behavioral Impact',
                'range': '< 5 points',
                'meaning': 'Minimal or no cognitive and behavioral symptoms. Patient maintains good mental function with little to no impact on daily activities.',
                'why_this_severity': f'Score of {score:.1f} is below the 5-point threshold. This indicates preserved cognitive function with minimal memory issues, mood stability, and normal motivation levels. The patient can make decisions independently and maintain social interactions.',
                'clinical_indicators': [
                    '✓ Good memory and attention',
                    '✓ Stable mood and motivation',
                    '✓ No hallucinations or delusions',
                    '✓ Independent decision-making'
                ],
                'recommendation': 'Continue routine monitoring. Focus on preventive care and lifestyle management.'
            },
            'moderate': {
                'label': 'Moderate Cognitive/Behavioral Impact',
                'range': '5-10 points',
                'meaning': 'Noticeable cognitive changes such as mild memory issues, mood changes, or motivation difficulties. Some impact on complex daily tasks.',
                'why_this_severity': f'Score of {score:.1f} falls in the 5-10 range, indicating emerging cognitive-behavioral challenges. The patient may experience occasional memory lapses, mild depression or anxiety, reduced motivation, or slight changes in judgment that begin to affect complex activities.',
                'clinical_indicators': [
                    '⚠ Occasional memory problems',
                    '⚠ Mild mood changes (depression/anxiety)',
                    '⚠ Reduced initiative or apathy',
                    '⚠ Some difficulty with complex tasks'
                ],
                'recommendation': 'Consider cognitive assessment and support strategies. May benefit from counseling or cognitive therapy.'
            },
            'severe': {
                'label': 'Severe Cognitive/Behavioral Impact',
                'range': '> 10 points',
                'meaning': 'Significant cognitive and behavioral symptoms affecting quality of life. May include confusion, depression, or apathy requiring assistance.',
                'why_this_severity': f'Score of {score:.1f} exceeds 10 points, indicating substantial cognitive-behavioral impairment. The patient likely experiences significant memory deficits, confusion, severe depression or anxiety, hallucinations, or marked apathy that substantially interferes with daily functioning and quality of life.',
                'clinical_indicators': [
                    '✗ Significant memory and attention deficits',
                    '✗ Severe depression, anxiety, or psychosis',
                    '✗ Marked apathy or loss of motivation',
                    '✗ May require supervision for safety'
                ],
                'recommendation': 'Immediate clinical review needed. Consider medication adjustments and caregiver support programs.'
            }
        },
        'updrs_2': {
            'mild': {
                'label': 'Mild Impact on Daily Activities',
                'range': '< 5 points',
                'meaning': 'Patient can perform most daily activities independently with minimal difficulty. Minor slowness or clumsiness may be present.',
                'why_this_severity': f'Score of {score:.1f} is below 5, indicating the patient maintains strong independence in daily living. They can dress, eat, bathe, and manage personal hygiene with minimal to no assistance. Any difficulties are minor and don\'t significantly slow down daily routines.',
                'clinical_indicators': [
                    '✓ Independent in self-care',
                    '✓ Can dress and eat without help',
                    '✓ Maintains personal hygiene',
                    '✓ Minimal impact on daily routines'
                ],
                'recommendation': 'Maintain physical activity and independence. Encourage regular exercise and occupational therapy.'
            },
            'moderate': {
                'label': 'Moderate Impact on Daily Activities',
                'range': '5-10 points',
                'meaning': 'Noticeable difficulty with daily tasks like dressing, eating, or hygiene. May need occasional assistance or more time to complete activities.',
                'why_this_severity': f'Score of {score:.1f} in the 5-10 range shows clear functional limitations. The patient experiences noticeable difficulty with buttons, zippers, cutting food, handwriting, or hygiene tasks. They may need extra time or occasional help, particularly with fine motor tasks.',
                'clinical_indicators': [
                    '⚠ Difficulty with buttons, fasteners',
                    '⚠ Slower eating, may need food cut',
                    '⚠ Handwriting deterioration',
                    '⚠ Needs extra time for tasks'
                ],
                'recommendation': 'Occupational therapy assessment recommended. Consider assistive devices and home modifications.'
            },
            'severe': {
                'label': 'Severe Impact on Daily Activities',
                'range': '> 10 points',
                'meaning': 'Significant dependence on others for daily activities. Considerable difficulty with basic self-care tasks.',
                'why_this_severity': f'Score of {score:.1f} above 10 indicates substantial dependence on caregivers. The patient requires regular assistance with dressing, eating, bathing, and toileting. Activities that were once automatic now require help or considerable time and effort.',
                'clinical_indicators': [
                    '✗ Needs help with dressing',
                    '✗ Requires assistance with eating',
                    '✗ Bathing and hygiene need support',
                    '✗ Significant caregiver involvement'
                ],
                'recommendation': 'Comprehensive care plan needed. Caregiver training and support services essential.'
            }
        },
        'updrs_3': {
            'mild': {
                'label': 'Mild Motor Symptoms',
                'range': '< 20 points',
                'meaning': 'Subtle motor signs like slight tremor, mild rigidity, or minor slowness. Movement difficulties are minimal and don\'t significantly affect function.',
                'why_this_severity': f'Score of {score:.1f} below 20 indicates early or well-controlled motor symptoms. The patient may have a barely noticeable tremor at rest, slight stiffness, or minimal slowness of movement (bradykinesia). Walking and balance are largely preserved, and they can perform motor tasks with near-normal speed.',
                'clinical_indicators': [
                    '✓ Minimal or no tremor',
                    '✓ Slight rigidity only',
                    '✓ Near-normal movement speed',
                    '✓ Good balance and gait'
                ],
                'recommendation': 'Continue current treatment. Regular physical therapy and exercise program beneficial.'
            },
            'moderate': {
                'label': 'Moderate Motor Symptoms',
                'range': '20-35 points',
                'meaning': 'Noticeable motor symptoms affecting movement and coordination. May include visible tremors, stiffness, balance issues, or gait problems.',
                'why_this_severity': f'Score of {score:.1f} in the 20-35 range shows clear motor impairment that affects daily function. The patient has visible tremor, moderate rigidity causing stiffness, noticeable slowness (bradykinesia), and may experience balance problems or shuffling gait. Fine motor control is impaired.',
                'clinical_indicators': [
                    '⚠ Visible tremor at rest or with action',
                    '⚠ Moderate rigidity and stiffness',
                    '⚠ Obvious movement slowness',
                    '⚠ Balance issues, shuffling gait'
                ],
                'recommendation': 'Medication review and adjustment may be needed. Physical therapy intensification recommended.'
            },
            'severe': {
                'label': 'Severe Motor Symptoms',
                'range': '> 35 points',
                'meaning': 'Significant motor impairment limiting mobility and function. May include severe tremors, rigidity, frequent falls, or difficulty walking.',
                'why_this_severity': f'Score of {score:.1f} above 35 indicates severe motor disability. The patient experiences marked tremor, severe rigidity making movement difficult, profound slowness, postural instability with fall risk, and may have freezing of gait. Mobility is significantly compromised and may require assistive devices.',
                'clinical_indicators': [
                    '✗ Severe tremor interfering with function',
                    '✗ Marked rigidity throughout body',
                    '✗ Profound bradykinesia',
                    '✗ High fall risk, may need walker/wheelchair'
                ],
                'recommendation': 'Urgent neurologist consultation. Consider advanced therapies and fall prevention strategies.'
            }
        },
        'updrs_4': {
            'mild': {
                'label': 'Mild Treatment Complications',
                'range': '< 1 point',
                'meaning': 'Little to no motor complications from medication. Treatment is well-tolerated with minimal side effects.',
                'why_this_severity': f'Score of {score:.1f} below 1 shows excellent medication response with minimal complications. The patient has consistent "on" time with good symptom control throughout the day. There are no or minimal involuntary movements (dyskinesias) and no unpredictable wearing-off of medication effects.',
                'clinical_indicators': [
                    '✓ No dyskinesias',
                    '✓ Stable response to medication',
                    '✓ No "off" periods',
                    '✓ Predictable symptom control'
                ],
                'recommendation': 'Current treatment regimen is effective. Continue regular monitoring.'
            },
            'moderate': {
                'label': 'Moderate Treatment Complications',
                'range': '1-3 points',
                'meaning': 'Some medication-related motor fluctuations or involuntary movements (dyskinesias). "Off" periods may occur when medication wears off.',
                'why_this_severity': f'Score of {score:.1f} in the 1-3 range indicates emerging medication complications. The patient experiences noticeable dyskinesias (involuntary writhing movements) or motor fluctuations with predictable "off" periods before next dose. These complications impact but don\'t disable daily activities.',
                'clinical_indicators': [
                    '⚠ Noticeable dyskinesias present',
                    '⚠ Predictable wearing-off effects',
                    '⚠ Some "off" time during day',
                    '⚠ Medication timing becomes critical'
                ],
                'recommendation': 'Medication timing and dosage optimization needed. Consider extended-release formulations.'
            },
            'severe': {
                'label': 'Severe Treatment Complications',
                'range': '> 3 points',
                'meaning': 'Significant motor fluctuations and dyskinesias impacting daily life. Unpredictable "on-off" episodes affecting function.',
                'why_this_severity': f'Score of {score:.1f} above 3 indicates severe medication complications. The patient experiences disabling dyskinesias, unpredictable and sudden "on-off" fluctuations, early morning dystonia, or painful "off" periods. These complications significantly interfere with function and quality of life.',
                'clinical_indicators': [
                    '✗ Disabling dyskinesias',
                    '✗ Unpredictable on-off fluctuations',
                    '✗ Substantial daily "off" time',
                    '✗ May need advanced therapies (pump, DBS)'
                ],
                'recommendation': 'Comprehensive medication review urgently needed. Consider advanced treatment options like device-aided therapies.'
            }
        }
    }
    
    if target_type in ['updrs_1', 'updrs_2']:
        if score < 5:
            severity = 'mild'
        elif score < 10:
            severity = 'moderate'
        else:
            severity = 'severe'
    elif target_type == 'updrs_3':
        if score < 20:
            severity = 'mild'
        elif score < 35:
            severity = 'moderate'
        else:
            severity = 'severe'
    else:  # updrs_4
        if score < 1:
            severity = 'mild'
        elif score < 3:
            severity = 'moderate'
        else:
            severity = 'severe'
    
    info = explanations[target_type][severity]
    color = 'green' if severity == 'mild' else 'orange' if severity == 'moderate' else 'red'
    
    return severity, color, info

def main():
    # Initialize session state
    if 'loaded' not in st.session_state:
        st.session_state.loaded = False
    if 'current_tab' not in st.session_state:
        st.session_state.current_tab = 0
    
    st.markdown('<p class="main-header">🧠 Multimodal Parkinson\'s Disease Progression Prediction</p>',
                unsafe_allow_html=True)
    st.markdown("**AI-Powered Clinical Decision Support with Explainable Predictions**")
    
    st.info("""
    **Advanced Ensemble Architecture:**
    - Base Models: XGBoost (primary) + LightGBM + CatBoost
    - Meta-Learning: Ridge Regression + Neural Network
    - Explainable AI: Detailed severity explanations and clinical recommendations
    """)
    
    st.sidebar.title("🔧 Configuration")
    model_path = st.sidebar.text_input(
        "Models Directory",
        value=r"C:\Users\JAYA SOORYA\Downloads\parkinson\kaggle\working\outputs\models"
    )
    
    if st.sidebar.button("🔄 Load Models", type="primary"):
        with st.spinner("Loading models..."):
            models, status = load_models(model_path)
            st.session_state.models = models
            st.session_state.status = status
            
            if any('xgb_updrs' in s for s in status['success']):
                st.session_state.loaded = True
                st.sidebar.success(f"✅ Loaded {len(status['success'])} components")
            else:
                st.session_state.loaded = False
                st.sidebar.error("❌ Critical models missing")
    
    if not st.session_state.loaded:
        st.warning("⚠️ Please load models from sidebar to continue")
        st.stop()
    
    # Main tabs with preserved state
    tab1, tab2 = st.tabs(["📝 Single Patient Prediction", "📤 Batch Prediction"])
    
    with tab1:
        st.subheader("Patient Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Clinical Data**")
            visit_month = st.number_input("Visit Month (months since baseline)", 0, value=0)
            visit_number = st.number_input("Visit Number", 1, value=1)
            
            st.markdown("**Previous UPDRS Scores (if available)**")
            updrs_1 = st.number_input("UPDRS-I (Cognitive/Behavioral)", 0.0, value=0.0, help="Mental function score")
            updrs_2 = st.number_input("UPDRS-II (Daily Activities)", 0.0, value=0.0, help="Activities of daily living")
            updrs_3 = st.number_input("UPDRS-III (Motor Function)", 0.0, value=0.0, help="Motor examination score")
        
        with col2:
            st.markdown("**Biomarkers (Optional)**")
            protein_mean = st.number_input("Average Protein Level", value=0.0)
            peptide_mean = st.number_input("Average Peptide Level", value=0.0)
            
            st.markdown("**Network Analysis (Optional)**")
            community = st.selectbox("Patient Community Cluster", range(8))
            degree_centrality = st.slider("Network Centrality", 0.0, 1.0, 0.5)
        
        if st.button("🔮 Predict Disease Progression", type="primary", use_container_width=True):
            input_data = {
                'visit_month': visit_month,
                'visit_number': visit_number,
                'updrs_1': updrs_1,
                'updrs_2': updrs_2,
                'updrs_3': updrs_3,
                'protein_mean': protein_mean,
                'peptide_mean': peptide_mean,
                'community': community,
                'degree_centrality': degree_centrality,
            }
            
            features_df = create_feature_vector(input_data, st.session_state.models)
            
            st.markdown("---")
            st.subheader("🎯 Prediction Results")
            
            results = {}
            cols = st.columns(4)
            
            for idx, target in enumerate(['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4']):
                with cols[idx]:
                    with st.spinner(f"Analyzing {target.upper()}..."):
                        base_pred = predict_with_ensemble(
                            features_df, st.session_state.models, target
                        )
                        
                        if base_pred:
                            meta_pred = predict_with_meta_learner(
                                features_df, base_pred, st.session_state.models, target
                            )
                            
                            if meta_pred:
                                score = meta_pred['final']
                                severity, color, info = get_severity_info(score, target)
                                
                                st.markdown(f"### {target.upper().replace('_', '-')}")
                                st.metric("Predicted Score", f"{score:.1f}", delta=info['label'])
                                
                                results[target] = {
                                    'score': score,
                                    'severity': severity,
                                    'color': color,
                                    'info': info,
                                    'base_pred': base_pred
                                }
            
            # Detailed Explanations
            if results:
                st.markdown("---")
                st.subheader("📊 Detailed Analysis & Clinical Explanations")
                
                for target, data in results.items():
                    with st.expander(f"📋 {target.upper().replace('_', '-')} - {data['info']['label']}", expanded=True):
                        
                        # Main severity badge
                        severity_colors = {'mild': '#28a745', 'moderate': '#ffc107', 'severe': '#dc3545'}
                        st.markdown(f"""
                        <div style='background-color: {severity_colors[data['severity']]}20; 
                                    padding: 1rem; border-radius: 10px; border-left: 5px solid {severity_colors[data['severity']]}; margin-bottom: 1rem;'>
                            <h3 style='color: {severity_colors[data['severity']]}; margin: 0;'>
                                {data['severity'].upper()} SEVERITY
                            </h3>
                            <p style='font-size: 1.2rem; margin: 0.5rem 0;'><strong>Score: {data['score']:.1f}</strong> (Range: {data['info']['range']})</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        col1, col2 = st.columns([3, 2])
                        
                        with col1:
                            # Why this severity?
                            st.markdown("### 🔍 Why This Severity Level?")
                            st.markdown(f"""
                            <div class='severity-explanation'>
                                {data['info']['why_this_severity']}
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Clinical indicators
                            st.markdown("### 📌 Clinical Indicators")
                            for indicator in data['info']['clinical_indicators']:
                                st.markdown(indicator)
                            
                            # What this means
                            st.markdown("### 💡 Clinical Interpretation")
                            st.info(data['info']['meaning'])
                            
                            # Recommendation
                            st.markdown("### 🏥 Recommended Actions")
                            if data['severity'] == 'severe':
                                st.error(f"**URGENT:** {data['info']['recommendation']}")
                            elif data['severity'] == 'moderate':
                                st.warning(f"**ACTION NEEDED:** {data['info']['recommendation']}")
                            else:
                                st.success(f"**CONTINUE:** {data['info']['recommendation']}")
                        
                        with col2:
                            # Severity gauge
                            max_range = 50 if target != 'updrs_3' else 100
                            fig = go.Figure(go.Indicator(
                                mode="gauge+number+delta",
                                value=data['score'],
                                title={'text': f"Severity Score<br><span style='font-size:0.8em'>out of {max_range}</span>"},
                                delta={'reference': 0},
                                gauge={
                                    'axis': {'range': [None, max_range]},
                                    'bar': {'color': data['color']},
                                    'steps': [
                                        {'range': [0, 5], 'color': "lightgreen"},
                                        {'range': [5, 10], 'color': "lightyellow"},
                                        {'range': [10, max_range], 'color': "lightcoral"}
                                    ] if target != 'updrs_3' else [
                                        {'range': [0, 20], 'color': "lightgreen"},
                                        {'range': [20, 35], 'color': "lightyellow"},
                                        {'range': [35, 100], 'color': "lightcoral"}
                                    ],
                                    'threshold': {
                                        'line': {'color': "red", 'width': 4},
                                        'thickness': 0.75,
                                        'value': data['score']
                                    }
                                }
                            ))
                            fig.update_layout(height=250, margin=dict(l=10, r=10, t=50, b=10))
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Model confidence
                            st.markdown("### 🎯 Prediction Confidence")
                            st.metric("Models Used", f"{data['base_pred']['num_models']}/3")
                            st.caption(f"Base models: {', '.join(data['base_pred']['model_names']).upper()}")
                            
                            # Score breakdown
                            if len(data['base_pred']['predictions']) > 1:
                                st.markdown("### 📊 Model Agreement")
                                pred_df = pd.DataFrame({
                                    'Model': data['base_pred']['model_names'],
                                    'Prediction': data['base_pred']['predictions']
                                })
                                st.dataframe(pred_df, use_container_width=True)
                                
                                std_dev = np.std(data['base_pred']['predictions'])
                                if std_dev < 2:
                                    st.success(f"✓ High agreement (σ={std_dev:.2f})")
                                elif std_dev < 5:
                                    st.warning(f"⚠ Moderate agreement (σ={std_dev:.2f})")
                                else:
                                    st.error(f"✗ Low agreement (σ={std_dev:.2f})")
                
                # Overall summary visualization
                st.markdown("---")
                st.subheader("📈 Overall Assessment Dashboard")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = go.Figure(data=[go.Bar(
                        x=[k.replace('_', '-').upper() for k in results.keys()],
                        y=[v['score'] for v in results.values()],
                        marker_color=[v['color'] for v in results.values()],
                        text=[f"{v['score']:.1f}<br>{v['severity'].title()}" for v in results.values()],
                        textposition='outside',
                        hovertemplate='<b>%{x}</b><br>Score: %{y:.1f}<extra></extra>'
                    )])
                    fig.update_layout(
                        title="UPDRS Score Comparison",
                        yaxis_title="Score",
                        height=400,
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    severity_counts = {}
                    for v in results.values():
                        severity_counts[v['severity'].title()] = severity_counts.get(v['severity'].title(), 0) + 1
                    
                    colors_map = {'Mild': 'green', 'Moderate': 'orange', 'Severe': 'red'}
                    fig = go.Figure(data=[go.Pie(
                        labels=list(severity_counts.keys()),
                        values=list(severity_counts.values()),
                        marker=dict(colors=[colors_map.get(k, 'gray') for k in severity_counts.keys()]),
                        hole=0.4,
                        textinfo='label+value',
                        hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
                    )])
                    fig.update_layout(
                        title="Severity Distribution Across All UPDRS",
                        height=400,
                        annotations=[dict(text='Overall<br>Status', x=0.5, y=0.5, font_size=16, showarrow=False)]
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Overall clinical summary with detailed reasoning
                max_severity = max(v['severity'] for v in results.values())
                severe_areas = [k.replace('_', '-').upper() for k, v in results.items() if v['severity'] == 'severe']
                moderate_areas = [k.replace('_', '-').upper() for k, v in results.items() if v['severity'] == 'moderate']
                
                st.markdown("---")
                st.markdown("### 🏥 Overall Clinical Summary & Priority Assessment")
                
                if max_severity == 'severe':
                    st.error(f"""
                    **⚠️ HIGH PRIORITY PATIENT - URGENT INTERVENTION NEEDED**
                    
                    **Severe symptoms detected in:** {', '.join(severe_areas)}
                    
                    **Why this is urgent:**
                    - Scores in these areas exceed critical thresholds
                    - Significant impact on patient's quality of life and safety
                    - Risk of further rapid deterioration without intervention
                    - May require immediate medication adjustment or advanced therapies
                    
                    **Immediate Actions Required:**
                    1. Schedule urgent neurologist consultation within 1-2 weeks
                    2. Comprehensive medication review and optimization
                    3. Evaluate need for advanced therapies (DBS, pump therapy)
                    4. Assess caregiver support and safety at home
                    5. Consider referral to Parkinson's specialty clinic
                    6. Implement fall prevention strategies if motor symptoms severe
                    
                    **Follow-up:** Weekly monitoring recommended until stabilized
                    """)
                elif max_severity == 'moderate':
                    st.warning(f"""
                    **⚡ MODERATE PRIORITY - ACTIVE MANAGEMENT REQUIRED**
                    
                    **Moderate symptoms in:** {', '.join(moderate_areas)}
                    
                    **Why intervention is needed:**
                    - Symptoms are progressing beyond early-stage management
                    - Current treatment may need optimization
                    - Functional limitations beginning to impact daily life
                    - Window of opportunity to prevent progression to severe stage
                    
                    **Recommended Actions:**
                    1. Schedule follow-up appointment within 4-6 weeks
                    2. Review and optimize medication timing/dosing
                    3. Initiate or intensify physical/occupational therapy
                    4. Consider assistive devices or home modifications
                    5. Evaluate need for speech or swallowing assessment
                    6. Provide patient/caregiver education on symptom management
                    
                    **Follow-up:** Monthly monitoring recommended
                    """)
                else:
                    st.success(f"""
                    **✅ STABLE MANAGEMENT - CONTINUE CURRENT APPROACH**
                    
                    **Why this indicates good control:**
                    - All UPDRS scores are below moderate thresholds
                    - Symptoms are well-managed with current treatment
                    - Patient maintains good independence and quality of life
                    - No immediate safety concerns or rapid progression
                    
                    **Maintenance Strategy:**
                    1. Continue current medication regimen
                    2. Maintain regular exercise program (150 min/week recommended)
                    3. Routine follow-up in 3-6 months
                    4. Focus on lifestyle optimization (sleep, diet, stress)
                    5. Encourage social engagement and cognitive activities
                    6. Monitor for any new symptoms between visits
                    
                    **Follow-up:** Routine 3-6 month intervals adequate
                    """)
                
                # Risk factors and considerations
                st.markdown("### ⚠️ Additional Considerations")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Risk Factors to Monitor:**")
                    st.markdown("""
                    - Rate of progression over time
                    - Response to medication adjustments
                    - Emergence of new symptoms
                    - Impact on quality of life
                    - Caregiver stress and burden
                    """)
                
                with col2:
                    st.markdown("**Supportive Care Recommendations:**")
                    st.markdown("""
                    - Regular exercise (especially boxing, dancing, tai chi)
                    - Speech therapy if communication affected
                    - Nutritional assessment and support
                    - Mental health screening (depression common)
                    - Support group participation
                    """)
    
    with tab2:
        st.subheader("Batch Prediction Analysis")
        st.markdown("Upload a CSV file with patient data for batch processing")
        
        with st.expander("📋 CSV Format Requirements", expanded=False):
            st.markdown("""
            Your CSV should include these columns (optional columns can be omitted):
            - `patient_id`: Unique identifier
            - `visit_month`: Months since baseline
            - `visit_number`: Visit sequence number
            - `updrs_1`, `updrs_2`, `updrs_3`, `updrs_4`: Previous UPDRS scores
            - `protein_mean`, `peptide_mean`: Biomarker values
            - `community`, `degree_centrality`: Network features
            """)
        
        uploaded_file = st.file_uploader("Choose CSV file", type=['csv'], key='batch_upload')
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df)} patients")
            st.dataframe(df.head(10), use_container_width=True)
            
            if st.button("🔮 Analyze All Patients", type="primary"):
                progress = st.progress(0)
                status_text = st.empty()
                results_list = []
                
                for idx, row in df.iterrows():
                    status_text.text(f"Processing patient {idx + 1} of {len(df)}...")
                    
                    input_data = row.to_dict()
                    features_df = create_feature_vector(input_data, st.session_state.models)
                    
                    row_result = {'patient_id': row.get('patient_id', f'Patient_{idx}')}
                    
                    for target in ['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4']:
                        base = predict_with_ensemble(features_df, st.session_state.models, target)
                        if base:
                            meta = predict_with_meta_learner(features_df, base, st.session_state.models, target)
                            if meta:
                                score = meta['final']
                                row_result[f'pred_{target}'] = round(score, 2)
                                
                                severity, _, info = get_severity_info(score, target)
                                row_result[f'{target}_severity'] = severity.title()
                                row_result[f'{target}_category'] = info['label']
                                row_result[f'{target}_recommendation'] = info['recommendation']
                    
                    results_list.append(row_result)
                    progress.progress((idx + 1) / len(df))
                
                status_text.text("✅ Analysis complete!")
                
                results_df = pd.DataFrame(results_list)
                
                st.markdown("---")
                st.subheader("📊 Batch Results Summary")
                
                # Summary statistics with detailed counting
                col1, col2, col3, col4 = st.columns(4)
                
                severe_count = 0
                moderate_count = 0
                mild_count = 0
                
                for idx, row in results_df.iterrows():
                    row_dict = row.to_dict()
                    has_severe = any('Severe' in str(v) for v in row_dict.values())
                    has_moderate = any('Moderate' in str(v) for v in row_dict.values())
                    
                    if has_severe:
                        severe_count += 1
                    elif has_moderate:
                        moderate_count += 1
                    else:
                        mild_count += 1
                
                with col1:
                    st.metric("🚨 High Priority", severe_count, help="Patients with at least one severe score")
                
                with col2:
                    st.metric("⚠️ Moderate Priority", moderate_count, help="Patients with moderate scores but no severe")
                
                with col3:
                    st.metric("✅ Stable Patients", mild_count, help="All scores in mild range")
                
                with col4:
                    st.metric("📋 Total Analyzed", len(results_df))
                
                # Priority breakdown visualization
                st.markdown("### 📈 Patient Priority Distribution")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    priority_data = pd.DataFrame({
                        'Priority': ['High Priority', 'Moderate Priority', 'Stable'],
                        'Count': [severe_count, moderate_count, mild_count],
                        'Percentage': [
                            f"{severe_count/len(results_df)*100:.1f}%",
                            f"{moderate_count/len(results_df)*100:.1f}%",
                            f"{mild_count/len(results_df)*100:.1f}%"
                        ]
                    })
                    
                    fig = go.Figure(data=[go.Bar(
                        x=priority_data['Priority'],
                        y=priority_data['Count'],
                        marker_color=['#dc3545', '#ffc107', '#28a745'],
                        text=priority_data['Percentage'],
                        textposition='outside'
                    )])
                    fig.update_layout(
                        title="Patient Priority Categories",
                        yaxis_title="Number of Patients",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Severity by UPDRS type
                    severity_by_type = {}
                    for target in ['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4']:
                        col_name = f'{target}_severity'
                        if col_name in results_df.columns:
                            severity_by_type[target.upper().replace('_', '-')] = results_df[col_name].value_counts().to_dict()
                    
                    if severity_by_type:
                        fig = go.Figure()
                        for severity in ['Mild', 'Moderate', 'Severe']:
                            counts = [severity_by_type.get(updrs, {}).get(severity, 0) for updrs in severity_by_type.keys()]
                            fig.add_trace(go.Bar(
                                name=severity,
                                x=list(severity_by_type.keys()),
                                y=counts,
                                marker_color='green' if severity == 'Mild' else 'orange' if severity == 'Moderate' else 'red'
                            ))
                        
                        fig.update_layout(
                            title="Severity Distribution by UPDRS Type",
                            barmode='stack',
                            height=400,
                            yaxis_title="Number of Patients"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                
                # Full results table with filtering
                st.markdown("### 📋 Detailed Patient Results")
                
                filter_col1, filter_col2 = st.columns(2)
                with filter_col1:
                    priority_filter = st.multiselect(
                        "Filter by Priority",
                        options=['High Priority', 'Moderate Priority', 'Stable'],
                        default=['High Priority', 'Moderate Priority', 'Stable']
                    )
                
                # Apply filter
                filtered_df = results_df.copy()
                if 'High Priority' not in priority_filter:
                    for idx, row in results_df.iterrows():
                        if any('Severe' in str(v) for v in row.to_dict().values()):
                            filtered_df = filtered_df.drop(idx)
                
                if 'Moderate Priority' not in priority_filter:
                    for idx, row in results_df.iterrows():
                        row_dict = row.to_dict()
                        if any('Moderate' in str(v) for v in row_dict.values()) and not any('Severe' in str(v) for v in row_dict.values()):
                            if idx in filtered_df.index:
                                filtered_df = filtered_df.drop(idx)
                
                st.dataframe(filtered_df, use_container_width=True, height=400)
                
                # Download options
                col1, col2 = st.columns(2)
                
                with col1:
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        "📥 Download Complete Results (CSV)",
                        csv,
                        "parkinsons_predictions_complete.csv",
                        "text/csv",
                        use_container_width=True
                    )
                
                with col2:
                    # Summary report
                    summary_data = {
                        'Metric': ['Total Patients', 'High Priority', 'Moderate Priority', 'Stable', 'Avg UPDRS-I', 'Avg UPDRS-II', 'Avg UPDRS-III', 'Avg UPDRS-IV'],
                        'Value': [
                            len(results_df),
                            severe_count,
                            moderate_count,
                            mild_count,
                            results_df['pred_updrs_1'].mean() if 'pred_updrs_1' in results_df.columns else 0,
                            results_df['pred_updrs_2'].mean() if 'pred_updrs_2' in results_df.columns else 0,
                            results_df['pred_updrs_3'].mean() if 'pred_updrs_3' in results_df.columns else 0,
                            results_df['pred_updrs_4'].mean() if 'pred_updrs_4' in results_df.columns else 0,
                        ]
                    }
                    summary_csv = pd.DataFrame(summary_data).to_csv(index=False)
                    st.download_button(
                        "📊 Download Summary Report (CSV)",
                        summary_csv,
                        "parkinsons_summary.csv",
                        "text/csv",
                        use_container_width=True
                    )

if __name__ == "__main__":
    main()