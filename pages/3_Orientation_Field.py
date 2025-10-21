"""
Page 3: Orientation Field Estimation using Gradient-based Methods
"""

import streamlit as st
import sys
import os
import numpy as np

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from image_processing import estimate_orientation_field
from visualization import create_orientation_visualization, fig_to_bytes
from quality_metrics import calculate_orientation_consistency

st.set_page_config(page_title="Orientation Field", page_icon="🧭", layout="wide")

# Custom CSS with excellent readability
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
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(249, 115, 22, 0.3);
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
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(249, 115, 22, 0.25);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(249, 115, 22, 0.35);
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
    
    .algorithm-box {
        background: linear-gradient(135deg, #fef3c7 0%, #fcd34d 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 6px solid #f59e0b;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(245, 158, 11, 0.15);
    }
    
    .algorithm-box h4 {
        color: #92400e;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }
    
    .algorithm-box p, .algorithm-box li {
        color: #78350f;
        line-height: 1.6;
    }
    
    .algorithm-box strong {
        color: #92400e;
        font-weight: 600;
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
    st.markdown('<div class="step-header">🧭 Step 3: Orientation Field Estimation</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
        <h3>🎯 Purpose</h3>
        <p>Estimate the ridge orientation field using gradient-based methods with Sobel operators. 
        This step identifies the local direction of fingerprint ridges, which is essential for 
        subsequent Gabor filtering and ridge enhancement processes.</p>
        
        <h4>📋 What This Step Does:</h4>
        <ul>
            <li>Apply Sobel operators to compute image gradients in X and Y directions</li>
            <li>Divide image into non-overlapping blocks for local analysis</li>
            <li>Calculate orientation using gradient statistics: Vx = 2×Σ(Gx×Gy), Vy = Σ(Gx²-Gy²)</li>
            <li>Compute orientation angles using θ = 0.5×arctan2(Vx, Vy) formula</li>
            <li>Apply Gaussian smoothing (σ=1.0) for noise reduction</li>
            <li>Generate 2D orientation field array for Gabor filter alignment</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # Check if normalized image is available
    if 'normalized_image' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>⚠️ No Normalized Image Available</h3>
            <p>Please complete the previous steps first:</p>
            <ol>
                <li><strong>Step 1:</strong> Upload & Preprocess - Upload your fingerprint image</li>
                <li><strong>Step 2:</strong> Normalization - Apply CLAHE normalization</li>
            </ol>
            <p>The orientation field estimation requires a normalized image for accurate gradient calculation.</p>
            </div>
        """, unsafe_allow_html=True)
        return
    
    normalized_image = st.session_state.normalized_image
    
    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Orientation Parameters")
        
        st.markdown("---")
        st.subheader("📊 Block Processing")
        st.markdown("*Controls spatial resolution of orientation field*")
        
        block_size = st.selectbox(
            "Block Size (pixels)", [8, 12, 16, 20, 24, 32], index=2,
            help="Size of blocks for orientation estimation - smaller = more detail, larger = smoother"
        )
        
        st.markdown("---")
        st.subheader("🔧 Advanced Options")
        st.markdown("*Fine-tune the estimation algorithm*")
        
        sigma = st.slider(
            "Gaussian Smoothing σ", 0.5, 2.0, 1.0, 0.1,
            help="Standard deviation for Gaussian smoothing - higher = smoother field"
        )
        
        st.markdown("---")
        st.subheader("📊 Display Options")
        show_statistics = st.checkbox("Show Detailed Statistics", value=True)
        show_interpretation = st.checkbox("Show Color Interpretation Guide", value=True)
        show_algorithm = st.checkbox("Show Algorithm Details", value=False)
        
        st.markdown("---")
        st.info("💡 **Tip:** Standard block size is 16×16 pixels for most fingerprints.")
        
        # Show expected output size
        blocks_h = normalized_image.shape[0] // block_size
        blocks_w = normalized_image.shape[1] // block_size
        st.markdown(f"**Expected Output:** {blocks_w}×{blocks_h} orientation field")
    
    # Estimate orientation field
    with st.spinner("🔄 Estimating ridge orientation field using gradient analysis..."):
        orientation_field = estimate_orientation_field(normalized_image, block_size=block_size)
    
    # Save to session state
    st.session_state.orientation_field = orientation_field
    st.session_state.orientation_block_size = block_size
    st.session_state.orientation_applied = True
    
    # Success message
    st.markdown("""
        <div class="success-box">
        <p>✅ <strong>Orientation Field Computed!</strong> The ridge orientation has been estimated using 
        gradient-based methods with Sobel operators. Each block shows the local ridge direction, which will 
        guide the Gabor filter alignment in the next step.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Display orientation field
    st.subheader("🗺️ Orientation Field Visualization")
    fig_orientation = create_orientation_visualization(
        normalized_image, orientation_field, block_size
    )
    st.pyplot(fig_orientation)
    
    # Download button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.download_button(
            label="📥 Download Orientation Field",
            data=fig_to_bytes(fig_orientation),
            file_name="orientation_field.png",
            mime="image/png",
            use_container_width=True
        )
    
    # Quality assessment
    orientation_metrics = calculate_orientation_consistency(orientation_field)
    
    # Save quality to session state
    st.session_state.orientation_consistency = orientation_metrics['consistency_score']
    
    if show_statistics:
        st.subheader("📊 Orientation Field Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">📏 Field Size</div>
                    <div class="metric-value">{orientation_field.shape[1]}×{orientation_field.shape[0]}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Total Blocks</div>
                    <div class="metric-value">{orientation_field.shape[0] * orientation_field.shape[1]}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Angular Std</div>
                    <div class="metric-value">{orientation_metrics['angular_std_degrees']:.1f}°</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Consistency</div>
                    <div class="metric-value">{orientation_metrics['consistency_score']:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)
        
        # Detailed analysis
        st.subheader("📈 Detailed Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**🧭 Orientation Statistics:**")
            st.write(f"• Mean Angle: {np.mean(orientation_field):.3f} radians ({np.degrees(np.mean(orientation_field)):.1f}°)")
            st.write(f"• Standard Deviation: {orientation_metrics['angular_std']:.3f} radians ({orientation_metrics['angular_std_degrees']:.1f}°)")
            st.write(f"• Angular Range: {orientation_metrics['angular_range']:.3f} radians ({orientation_metrics['angular_range_degrees']:.1f}°)")
            st.write(f"• Consistency Score: {orientation_metrics['consistency_score']:.1f}%")
            
            # Additional coverage info
            total_pixels = normalized_image.shape[0] * normalized_image.shape[1]
            blocks_count = orientation_field.shape[0] * orientation_field.shape[1]
            coverage = (blocks_count * block_size * block_size) / total_pixels
            st.write(f"• Image Coverage: {coverage:.1%}")
        
        with col2:
            st.markdown("**🎯 Quality Assessment:**")
            st.write(f"• Quality Level: **{orientation_metrics['quality_level']}**")
            
            if orientation_metrics['angular_std'] < 0.5:
                st.success("✅ **Low variation** - consistent ridge directions\n\nThis indicates excellent quality with uniform ridge patterns.")
            elif orientation_metrics['angular_std'] < 1.0:
                st.info("👍 **Moderate variation** - normal ridge pattern\n\nThis is typical for good quality fingerprints.")
            else:
                st.warning("⚠️ **High variation** - complex or noisy pattern\n\nMay indicate poor quality or complex whorl patterns.")
            
            # Interpretation
            if orientation_metrics['consistency_score'] > 80:
                st.success("🎉 Excellent orientation field quality!")
            elif orientation_metrics['consistency_score'] > 60:
                st.info("👍 Good orientation field quality")
            else:
                st.warning("⚠️ Consider using a larger block size")
    
    if show_interpretation:
        st.subheader("🎨 Color Map Interpretation")
        st.markdown("""
            <div class="info-box">
            <h4>🌈 HSV Color Mapping</h4>
            <p>The orientation field uses HSV (Hue-Saturation-Value) color mapping where different colors 
            represent different ridge orientations:</p>
            <ul>
                <li><strong>🔴 Red/Pink Regions:</strong> ~0° (horizontal ridges running left-right)</li>
                <li><strong>🟡 Yellow Regions:</strong> ~45° (diagonal ridges, top-left to bottom-right)</li>
                <li><strong>🟢 Green Regions:</strong> ~90° (vertical ridges running top-bottom)</li>
                <li><strong>🔵 Blue/Cyan Regions:</strong> ~135° (diagonal ridges, top-right to bottom-left)</li>
                <li><strong>🟣 Purple Regions:</strong> ~180° (horizontal ridges, opposite direction)</li>
            </ul>
            <br/>
            <p><strong>What to Look For:</strong></p>
            <ul>
                <li><strong>Consistent Colors:</strong> Indicate uniform ridge direction in that region</li>
                <li><strong>Smooth Transitions:</strong> Show natural ridge flow patterns</li>
                <li><strong>Abrupt Changes:</strong> May indicate ridge bifurcations, endings, or pattern anomalies</li>
                <li><strong>Concentric Patterns:</strong> Typical in whorl-type fingerprints</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    if show_algorithm:
        # Algorithm explanation
        st.subheader("🔬 Algorithm Implementation Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
                <div class="algorithm-box">
                <h4>📐 Gradient Computation</h4>
                <ul>
                    <li><strong>Sobel X Operator:</strong> Detects vertical edges (horizontal gradients)<br/>
                    Used for finding changes in horizontal direction</li>
                    <li><strong>Sobel Y Operator:</strong> Detects horizontal edges (vertical gradients)<br/>
                    Used for finding changes in vertical direction</li>
                    <li><strong>3×3 Kernel Size:</strong> Optimal for ridge-valley detection<br/>
                    Balances detail vs noise sensitivity</li>
                    <li><strong>CV_64F Precision:</strong> High-precision floating point calculations<br/>
                    Prevents numerical errors in gradient computation</li>
                </ul>
                
                <h4>📊 Block Processing</h4>
                <ul>
                    <li><strong>Non-overlapping Blocks:</strong> {block_size}×{block_size} pixel regions<br/>
                    Divides image into {blocks_count} independent blocks</li>
                    <li><strong>Local Analysis:</strong> Adapts to varying fingerprint regions<br/>
                    Each block computed independently</li>
                    <li><strong>Coverage:</strong> {coverage:.1%} of original image<br/>
                    Remaining pixels at edges are ignored</li>
                </ul>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="algorithm-box">
                <h4>🧮 Mathematical Formulation</h4>
                <ul>
                    <li><strong>Vx = 2 × Σ(Gx × Gy):</strong><br/>
                    Gradient correlation measure - captures ridge orientation</li>
                    <li><strong>Vy = Σ(Gx² - Gy²):</strong><br/>
                    Gradient difference measure - determines angle quadrant</li>
                    <li><strong>θ = 0.5 × arctan2(Vx, Vy):</strong><br/>
                    Orientation angle calculation with proper quadrant handling</li>
                    <li><strong>Factor 0.5:</strong> Accounts for 180° ridge symmetry<br/>
                    Ridges appear identical when rotated 180°</li>
                </ul>
                
                <h4>🔧 Post-processing</h4>
                <ul>
                    <li><strong>Gaussian Smoothing:</strong> σ = {sigma} for noise reduction<br/>
                    Reduces orientation estimation noise</li>
                    <li><strong>Boundary Handling:</strong> Constant mode for edge blocks<br/>
                    Prevents edge artifacts</li>
                    <li><strong>Output Range:</strong> [-π/2, π/2] radians ([-90°, 90°])<br/>
                    Covers all possible ridge orientations</li>
                    <li><strong>Smoothing Mode:</strong> Gaussian filter with constant padding<br/>
                    Preserves edge orientations</li>
                </ul>
                </div>
            """, unsafe_allow_html=True)
    
    # Parameter guidance
    st.subheader("💡 Parameter Tuning Guide")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="info-box">
            <h4>📊 Block Size Selection</h4>
            <ul>
                <li><strong>8×8 pixels:</strong>
                    <br/>✅ High spatial resolution
                    <br/>⚠️ May capture noise
                    <br/>📋 Use for: High-quality images with fine details</li>
                <br/>
                <li><strong>16×16 pixels (Recommended):</strong>
                    <br/>✅ Good balance of detail vs stability
                    <br/>✅ Standard for most fingerprints
                    <br/>📋 Use for: Normal quality fingerprints</li>
                <br/>
                <li><strong>24×24 or 32×32 pixels:</strong>
                    <br/>✅ Very smooth results
                    <br/>⚠️ May lose fine details
                    <br/>📋 Use for: Noisy or low-quality images</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="info-box">
            <h4>🔧 Gaussian Smoothing (σ)</h4>
            <ul>
                <li><strong>σ = 0.5:</strong>
                    <br/>• Minimal smoothing
                    <br/>• Preserves all detail
                    <br/>• May retain some noise</li>
                <br/>
                <li><strong>σ = 1.0 (Recommended):</strong>
                    <br/>• Balanced smoothing
                    <br/>• Reduces noise effectively
                    <br/>• Preserves ridge structure</li>
                <br/>
                <li><strong>σ = 2.0:</strong>
                    <br/>• Heavy smoothing
                    <br/>• Very smooth orientation field
                    <br/>• May over-smooth details</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Next steps
    st.markdown("---")
    st.subheader("➡️ Next Steps")
    st.markdown("""
        <div class="success-box">
        <p><strong>🎯 Ready for Gabor Filter Enhancement!</strong></p>
        <p>Your orientation field has been successfully computed. You can now proceed to:</p>
        <ul>
            <li><strong>Step 4:</strong> Gabor Filter Bank - Create orientation-aligned filters using this orientation field</li>
            <li><strong>Step 5:</strong> Ridge Enhancement - Apply Gabor filters for ridge structure improvement</li>
        </ul>
        <p>💡 <strong>Pro Tip:</strong> The orientation field will guide the Gabor filter alignment, 
        ensuring that filters are perpendicular to ridge flow for optimal enhancement. Each block's 
        orientation value determines the filter angle at that location.</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()