import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
import os
import cv2
import numpy as np

from model import DeepFractureModel, EfficientNetModel
from utils import get_transforms, extract_image_features
from gradcam import GradCAM, overlay_heatmap
from risk_model import RiskStratificationModel

st.set_page_config(
    page_title="DeepFracture: Research Edition",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #1E3A8A; font-weight: bold; text-align: center; margin-bottom: 2rem; }
    .prediction-box { padding: 20px; border-radius: 10px; background-color: #F3F4F6; color: #1F2937; border-left: 5px solid #3B82F6; margin-bottom: 20px;}
    .risk-box { padding: 15px; border-radius: 8px; font-weight: bold; text-align: center; font-size: 1.2rem; }
    .risk-low { background-color: #D1FAE5; color: #065F46; border: 1px solid #34D399; }
    .risk-medium { background-color: #FEF3C7; color: #92400E; border: 1px solid #FBBF24; }
    .risk-high { background-color: #FEE2E2; color: #991B1B; border: 1px solid #F87171; }
    .xai-box { padding: 15px; background-color: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models(model_type, _cache_buster="v3"):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    if 'DenseNet169' in model_type:
        model = DeepFractureModel(num_classes=2, freeze_layers=True)
        weight_path = 'best_resnet.pth'
    else:
        model = EfficientNetModel(num_classes=2, freeze_layers=False)
        weight_path = 'best_baseline.pth'
        
    if os.path.exists(weight_path):
        model.load_state_dict(
            torch.load(weight_path, map_location=device, weights_only=True)
        )
    
    model.to(device)
    model.eval()
    
    risk_model = RiskStratificationModel()
    return model, risk_model, device

def main():
    st.markdown("<div class='main-header'>🦴 DeepFracture: XAI & Risk-Aware Framework</div>", unsafe_allow_html=True)
    
    st.sidebar.title("Research Settings")
    model_choice = st.sidebar.radio("Select Model Architecture:", ['DenseNet169 (Transfer Learning)', 'EfficientNet-B0 (Lightweight)'])
    
    st.sidebar.info("""
    **DeepFracture (Research Edition)** integrates:
    1. **Rigorous Pipelines**: CLAHE, Imbalance Handling.
    2. **XAI**: Grad-CAM for clinical trust.
    3. **Structural Risk**: Random Forest over GLCM, Density, Intensity features.
    """)
    
    st.sidebar.title("Patient Baseline")
    age = st.sidebar.slider("Age", 18, 100, 50)
    sex = st.sidebar.selectbox("Sex", ["Male", "Female"])
    sex_val = 1 if sex == "Male" else 0
    bmi = st.sidebar.number_input("BMI", 10.0, 50.0, 25.0)
    
    model, risk_model, device = load_models(model_choice)
    # Target layer logic
    if 'DenseNet169' in model_choice:
        target_layer = model.model.features.norm5
    else:
        target_layer = model.model.features[-1]  # EfficientNet last ConvBNAct block
        
    classes = ['Fractured', 'Normal'] 
    
    tab1, tab2, tab3 = st.tabs(["🩺 Diagnosis", "📊 Performance Metrics", "🧠 XAI Details"])
    
    with tab1:
        st.write("### Upload Radiograph")
        uploaded_file = st.file_uploader("Choose X-ray image", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file is not None:
            col1, col2 = st.columns(2)
            image = Image.open(uploaded_file).convert('RGB')
            temp_img_path = "temp_uploaded_img.jpg"
            image.save(temp_img_path)
            
            with col1:
                st.image(image, caption="Uploaded X-Ray", use_container_width=True)
                
            transform = get_transforms(is_train=False)
            input_tensor = transform(image).unsqueeze(0).to(device)
            
            with st.spinner(f'Running framework using {model_choice}...'):
                # Step 1: Prediction — no gradients needed
                with torch.no_grad():
                    output = model(input_tensor)
                    probs = F.softmax(output, dim=1)
                    conf_score, pred_class = torch.max(probs, 1)
                    pred_label = classes[pred_class.item()]
                    conf_val = conf_score.item()
                
                # Step 2: Grad-CAM — must run WITH gradients (outside no_grad)
                try:
                    grad_cam = GradCAM(model, target_layer)
                    heatmap, _ = grad_cam.generate_heatmap(input_tensor, target_class=pred_class.item())
                    heatmap_path = f"heatmap_{pred_label}.jpg"
                    overlay_heatmap(temp_img_path, heatmap, save_path=heatmap_path)
                    gradcam_ok = True
                except Exception as e:
                    gradcam_ok = False
                    st.error(f"Grad-CAM Error: {type(e).__name__}: {e}")
                
                # Step 3: Risk Module
                mean_int, std_dev, edge_density, contrast, homogeneity = extract_image_features(temp_img_path)
                fracture_prob = probs[0][0].item() if classes[0] == 'Fractured' else probs[0][1].item()
                risk_category = risk_model.predict_risk(fracture_prob, mean_int, std_dev, edge_density, contrast, homogeneity, age, sex_val, bmi)
                
            with col2:
                st.markdown(f"""
                <div class="prediction-box">
                    <h4>Diagnosis: <strong>{pred_label}</strong></h4>
                    <p>Confidence: <strong>{conf_val:.2%}</strong></p>
                    <progress value="{conf_val}" max="1" style="width: 100%;"></progress>
                </div>
                """, unsafe_allow_html=True)
                
                risk_class = {"Low Risk": "risk-low", "Medium Risk": "risk-medium", "High Risk": "risk-high"}.get(risk_category, "risk-low")
                    
                st.markdown("#### Structural Risk Factor")
                st.markdown(f'<div class="risk-box {risk_class}">{risk_category}</div>', unsafe_allow_html=True)
                
                with st.expander("View Extracted Biomarkers"):
                    st.write(f"- Fracture Probability: **{fracture_prob:.4f}**")
                    st.write(f"- GLCM Contrast: **{contrast:.2f}**")
                    st.write(f"- GLCM Homogeneity: **{homogeneity:.4f}**")
                    st.write(f"- Edge Density: **{edge_density:.4f}**")
                    st.write(f"- Intensity (Mean / Std): **{mean_int:.1f} / {std_dev:.1f}**")
                
            st.write("---")
            st.write("### Explainable AI (Grad-CAM)")
            hcol1, hcol2 = st.columns(2)
            with hcol1:
                st.image(image, caption="Original", use_container_width=True)
            with hcol2:
                if gradcam_ok and os.path.exists(heatmap_path):
                    st.image(heatmap_path, caption=f"Grad-CAM Heatmap via {model_choice}", use_container_width=True)
                else:
                    st.info("Grad-CAM heatmap could not be generated for this image.")

                
            if os.path.exists(temp_img_path): os.remove(temp_img_path)

    with tab2:
        model_key = 'resnet' if 'DenseNet169' in model_choice else 'baseline'
        model_label = 'DenseNet169' if 'DenseNet169' in model_choice else 'EfficientNet-B0'
        st.write(f"### Performance Dashboard ({model_choice})")
        
        col_cm, col_roc = st.columns(2)
        has_metrics = False
        if os.path.exists(f'confusion_matrix_{model_key}.png'):
            col_cm.image(f'confusion_matrix_{model_key}.png', caption="Confusion Matrix", use_container_width=True)
            has_metrics = True
        if os.path.exists(f'roc_curve_{model_key}.png'):
            col_roc.image(f'roc_curve_{model_key}.png', caption="ROC Curve", use_container_width=True)
            has_metrics = True
            
        if not has_metrics:
            st.info(f"Metrics not found for {model_choice}. Run `python train.py --model {model_key}` locally.")
            
        st.write("### Error Analysis")
        error_dir = f'error_analysis_{model_key}'
        if os.path.exists(error_dir) and len(os.listdir(error_dir)) > 0:
            all_errors = os.listdir(error_dir)

            # Separate into False Negatives and False Positives by filename prefix
            false_negatives = sorted([f for f in all_errors if f.startswith('true_Fractured_pred_Normal')])
            false_positives = sorted([f for f in all_errors if f.startswith('true_Normal_pred_Fractured')])
            total = len(all_errors)

            st.error(f"**{total} misclassified images** found in last evaluation run.")

            # Summary metrics row
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Errors", total)
            m2.metric("False Negatives (Missed Fractures)", len(false_negatives),
                      help="Model predicted Normal but the X-ray was actually Fractured — the more dangerous error.")
            m3.metric("False Positives (Over-diagnosed)", len(false_positives),
                      help="Model predicted Fractured but the X-ray was actually Normal.")

            st.write("---")

            # False Negatives — clinically most dangerous
            st.markdown("#### 🔴 False Negatives — Missed Fractures")
            st.caption("Ground truth: **Fractured** → Model predicted: **Normal** — these are the most critical errors as a missed fracture can delay treatment.")
            if false_negatives:
                fn_show = false_negatives[:4]
                fn_cols = st.columns(len(fn_show))
                for i, fname in enumerate(fn_show):
                    fn_cols[i].image(os.path.join(error_dir, fname),
                                     caption="Missed Fracture",
                                     use_container_width=True)
            else:
                st.success("No false negatives — all fractures were correctly identified.")

            st.write("")

            # False Positives
            st.markdown("#### 🟡 False Positives — Over-diagnosed")
            st.caption("Ground truth: **Normal** → Model predicted: **Fractured** — leads to unnecessary follow-up but less dangerous than false negatives.")
            if false_positives:
                fp_show = false_positives[:4]
                fp_cols = st.columns(len(fp_show))
                for i, fname in enumerate(fp_show):
                    fp_cols[i].image(os.path.join(error_dir, fname),
                                     caption="Normal Misclassified",
                                     use_container_width=True)
            else:
                st.success("No false positives — no normal X-rays were misclassified as fractured.")

            st.write("---")
            st.markdown("""
            **Common causes of misclassification:**
            - **False Negatives:** Hairline / stress fractures with very subtle cortical discontinuity, poor image contrast, fractures partially obscured by overlapping bone
            - **False Positives:** Bone spurs, growth plates in younger patients, surgical implants or casts disrupting texture features, severe osteoporosis mimicking fracture patterns
            """)
        else:
            st.info("No error analysis logs yet. Run training with `python3 train_mura.py` to generate misclassification examples.")

    with tab3:
        st.write("### The Importance of Explainable AI (XAI) in Medicine")
        st.markdown("""
        <div class="xai-box">
            <h4>Why do we need Grad-CAM?</h4>
            <p>Black-box neural networks often achieve high accuracy but fail to build <b>clinical trust</b>. In medical imaging, a model predicting "Fracture" is not enough; the physician must know <i>why</i> the model made that decision to rule out <b>spurious correlations</b> (e.g., the model looking at text markers on the X-ray instead of the bone).</p>
            <ul>
                <li><b>Transparency:</b> Grad-CAM highlights the exact spatial regions influencing the fully-connected layers.</li>
                <li><b>Verification:</b> Allows radiologists to verify if the AI focuses on actual cortical discontinuities or joint effusions.</li>
                <li><b>Error Diagnostics:</b> Helps AI engineers during error analysis to understand if misclassifications are due to model blindness or dataset bias.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

if __name__ == '__main__':
    main()
