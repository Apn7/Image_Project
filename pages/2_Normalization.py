"""
Page 2: Image Normalization using Adaptive Histogram Equalization
"""

import streamlit as st
import sys
import os
import numpy as np

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from image_processing import normalize_image
from visualization import create_comparison_plot, create_histogram_comparison, fig_to_bytes
from quality_metrics import calculate_normalization_quality

st.set_page_config(page_title="Normalization", page_icon="", layout="wide")

# Custom CSS with improved readability
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .step-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #FFFFFF;
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(16, 185, 129, 0.3);
    }
    
    .info-box {
        background: linear-gradient(135deg, #e0e7ff 0%, #cffafe 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 6px solid #3b82f6;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.15);
    }
    
    .info-box h3, .info-box h4 {
        color: #1e3a8a;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }
    
    .info-box p, .info-box li {
        color: #1e40af;
        line-height: 1.6;
    }
    
    .success-box {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 6px solid #10b981;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.15);
    }
    
    .success-box p, .success-box li {
        color: #065f46;
        line-height: 1.6;
    }
    
    .success-box strong {
        color: #064e3b;
        font-weight: 600;
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 6px solid #f59e0b;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(245, 158, 11, 0.15);
    }
    
    .warning-box h3 {
        color: #92400e;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }
    
    .warning-box p, .warning-box li {
        color: #78350f;
        line-height: 1.6;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(16, 185, 129, 0.35);
    }
    
    .metric-label {
        color: rgba(255, 255, 255, 0.95);
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        color: #ffffff;
        font-size: 1.75rem;
        font-weight: 700;
    }
    
    h2, h3 {
        color: #1e293b;
        font-weight: 700;
    }
    
    .stMarkdown p {
        color: #334155;
    }
    </style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<div class="step-header">⚙️ Step 2: Image Normalization (AHE)</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
        <h3>Purpose</h3>
        <p>Apply Adaptive Histogram Equalization (CLAHE) to standardize image intensity and improve 
        ridge-valley contrast. This step creates a uniform histogram distribution for optimal enhancement 
        and prepares the image for accurate orientation field estimation.</p>
        
        <h4>What This Step Does:</h4>
        <ul>
            <li>Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)</li>
            <li>Normalize to target mean and variance values for consistency</li>
            <li>Improve ridge-valley contrast without changing ridge structure</li>
            <li>Reduce gray value variation along ridges and valleys</li>
            <li>Create uniform histogram distribution across the image</li>
            <li>Prepare optimized input for orientation field estimation</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # Check if image is uploaded
    if 'original_image' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>No Image Uploaded</h3>
            <p>Please go to <strong>Step 1: Upload & Preprocess</strong> to upload a fingerprint image first.</p>
            <p>The normalization step requires a loaded image to process.</p>
            </div>
        """, unsafe_allow_html=True)
        return
    
    original_image = st.session_state.original_image
    
    # Sidebar controls
    with st.sidebar:
        st.header("Normalization Parameters")
        
        st.markdown("---")
        st.subheader("Target Values")
        st.markdown("*Adjust these to control output brightness and contrast*")
        
        target_mean = st.slider(
            "Target Mean", 50, 150, 100, 5,
            help="Target mean intensity value (higher = brighter image)"
        )
        target_variance = st.slider(
            "Target Variance", 50, 200, 100, 10,
            help="Target variance for contrast (higher = more contrast)"
        )
        
        st.markdown("---")
        st.subheader("CLAHE Parameters")
        st.markdown("*Fine-tune the enhancement algorithm*")
        
        clip_limit = st.slider(
            "Clip Limit", 1.0, 4.0, 2.0, 0.1,
            help="Contrast limiting (lower = more aggressive enhancement)"
        )
        
        st.markdown("**Grid Size (for local adaptation):**")
        tile_grid_x = st.selectbox("Grid Width", [4, 6, 8, 10, 12], index=2)
        tile_grid_y = st.selectbox("Grid Height", [4, 6, 8, 10, 12], index=2)
        
        st.markdown("---")
        st.subheader("Display Options")
        show_histograms = st.checkbox("Show Histograms", value=True)
        show_statistics = st.checkbox("Show Detailed Statistics", value=True)
        
        st.markdown("---")
        st.info("**Tip:** Adjust parameters and see results update in real-time!")
    
    # Apply normalization
    with st.spinner("Applying Adaptive Histogram Equalization..."):
        normalized_image = normalize_image(
            original_image,
            target_mean=target_mean,
            target_variance=target_variance,
            clip_limit=clip_limit,
            tile_grid_size=(tile_grid_x, tile_grid_y)
        )
    
    # Save to session state
    st.session_state.normalized_image = normalized_image
    st.session_state.normalization_applied = True
    
    # Success message
    st.markdown("""
        <div class="success-box">
        <p><strong>Normalization Complete!</strong> The image has been enhanced using Adaptive Histogram 
        Equalization (CLAHE) to improve ridge-valley contrast and create a uniform histogram distribution. 
        The normalized image is now ready for orientation field estimation.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Display comparison
    st.subheader("Before & After Comparison")
    fig_comparison = create_comparison_plot(
        original_image, normalized_image,
        "Original Image", "Normalized Image (CLAHE)"
    )
    st.pyplot(fig_comparison)
    
    # Download button for comparison
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.download_button(
            label="Download Comparison Image",
            data=fig_to_bytes(fig_comparison),
            file_name="normalization_comparison.png",
            mime="image/png",
            use_container_width=True
        )
    
    # Histogram analysis
    if show_histograms:
        st.subheader("Histogram Analysis")
        fig_hist = create_histogram_comparison(original_image, normalized_image)
        st.pyplot(fig_hist)
        
        st.markdown("""
            <div class="info-box">
            <p><strong>Histogram Interpretation:</strong></p>
            <ul>
                <li><strong>Original (Blue):</strong> May show dominant peaks indicating uneven intensity distribution</li>
                <li><strong>Normalized (Green):</strong> More uniform distribution with improved dynamic range</li>
                <li><strong>Red Dashed Lines:</strong> Show mean intensity values for easy comparison</li>
                <li><strong>Goal:</strong> Spread out the histogram for better contrast and detail visibility</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Quality assessment
    quality_metrics = calculate_normalization_quality(
        normalized_image, target_mean, target_variance
    )
    
    # Save quality to session state
    st.session_state.normalization_quality = quality_metrics['quality_score']
    
    if show_statistics:
        st.subheader("Quality Assessment")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Quality Score</div>
                    <div class="metric-value">{quality_metrics['quality_score']:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Mean Error</div>
                    <div class="metric-value">{quality_metrics['mean_error']:.2f}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Variance Error</div>
                    <div class="metric-value">{quality_metrics['variance_error']:.2f}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            status_icon = "✅" if quality_metrics['quality_score'] > 80 else "⚠️"
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Target Achievement</div>
                    <div class="metric-value">{status_icon}</div>
                </div>
            """, unsafe_allow_html=True)
        
        # Detailed statistics comparison
        st.subheader("Detailed Statistics Comparison")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**📷 Original Image:**")
            st.write(f"• Mean: {np.mean(original_image):.2f}")
            st.write(f"• Std Dev: {np.std(original_image):.2f}")
            st.write(f"• Variance: {np.var(original_image):.2f}")
            st.write(f"• Range: [{original_image.min()}, {original_image.max()}]")
            
            # Additional metrics
            contrast = np.std(original_image) / np.mean(original_image)
            st.write(f"• Contrast Ratio: {contrast:.3f}")
        
        with col2:
            st.markdown("**Normalized Image:**")
            st.write(f"• Mean: {quality_metrics['actual_mean']:.2f} (target: {target_mean})")
            st.write(f"• Std Dev: {np.sqrt(quality_metrics['actual_variance']):.2f}")
            st.write(f"• Variance: {quality_metrics['actual_variance']:.2f} (target: {target_variance})")
            st.write(f"• Range: [{normalized_image.min()}, {normalized_image.max()}]")
            
            # Additional metrics
            contrast = np.std(normalized_image) / np.mean(normalized_image)
            st.write(f"• Contrast Ratio: {contrast:.3f}")
        
        # Quality interpretation with better styling
        st.markdown("---")
        if quality_metrics['quality_score'] > 90:
            st.success("🎉 **Excellent normalization quality!** The image has been normalized very close to target parameters.")
        elif quality_metrics['quality_score'] > 70:
            st.info("**Good normalization quality.** The image enhancement is within acceptable parameters.")
        else:
            st.warning("**Consider adjusting parameters** for better target achievement. Try different clip limit or grid size values.")
    
    # Parameter guidance
    st.subheader("Parameter Tuning Guide")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="info-box">
            <h4>Target Parameters</h4>
            <ul>
                <li><strong>Target Mean (50-150):</strong>
                    <br/>• 50-80: Darker output (good for bright images)
                    <br/>• 100: Standard brightness (recommended)
                    <br/>• 120-150: Brighter output (good for dark images)</li>
                <br/>
                <li><strong>Target Variance (50-200):</strong>
                    <br/>• 50-80: Low contrast (smoother appearance)
                    <br/>• 100: Standard contrast (recommended)
                    <br/>• 150-200: High contrast (more dramatic)</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="info-box">
            <h4>CLAHE Parameters</h4>
            <ul>
                <li><strong>Clip Limit (1.0-4.0):</strong>
                    <br/>• 1.0-1.5: Aggressive enhancement (may amplify noise)
                    <br/>• 2.0: Balanced approach (recommended)
                    <br/>• 3.0-4.0: Conservative enhancement (smoother)</li>
                <br/>
                <li><strong>Grid Size (4×4 to 12×12):</strong>
                    <br/>• Smaller (4×4, 6×6): More local adaptation
                    <br/>• Medium (8×8): Standard (recommended)
                    <br/>• Larger (10×10, 12×12): Smoother results</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Next steps
    st.markdown("---")
    st.subheader("Next Steps")
    st.markdown("""
        <div class="success-box">
        <p><strong>Ready for Orientation Analysis!</strong></p>
        <p>Your image has been successfully normalized with improved ridge-valley contrast. You can now proceed to:</p>
        <ul>
            <li><strong>Step 3:</strong> Orientation Field - Estimate ridge direction patterns using gradient analysis</li>
            <li><strong>Step 4:</strong> Gabor Filters - Create orientation-aligned enhancement filter bank</li>
        </ul>
        <p><strong>Pro Tip:</strong> The normalized image provides optimal input for gradient-based 
        orientation estimation algorithms. The uniform histogram distribution ensures consistent gradient calculations 
        across different regions of the fingerprint.</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()