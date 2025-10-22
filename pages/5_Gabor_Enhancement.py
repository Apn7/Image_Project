"""
Page 5: Gabor Filter Enhancement
Adaptive ridge enhancement using orientation and frequency-tuned Gabor filters
"""

import streamlit as st
import sys
import os
import numpy as np

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from image_processing import enhance_fingerprint_gabor
from visualization import (create_triple_comparison, visualize_gabor_kernels,
                          create_enhancement_metrics_plot, fig_to_bytes)
from quality_metrics import calculate_enhancement_quality

st.set_page_config(page_title="Gabor Enhancement", page_icon="wave", layout="wide")

# Custom CSS with teal theme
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
        background: linear-gradient(135deg, #14b8a6 0%, #0d9488 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(20, 184, 166, 0.3);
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
        background: linear-gradient(135deg, #14b8a6 0%, #0d9488 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(20, 184, 166, 0.25);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(20, 184, 166, 0.35);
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
    st.markdown('<div class="step-header">Step 5: Gabor Filter Enhancement</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
        <h3>Purpose</h3>
        <p>Apply adaptive Gabor filtering to enhance fingerprint ridge structures. Gabor filters 
        are sinusoidal plane waves modulated by Gaussian envelopes, tuned to local orientation 
        and frequency for optimal ridge enhancement.</p>
        
        <h4>What This Step Does:</h4>
        <ul>
            <li>Create Gabor filters tuned to local orientation angles from Step 3</li>
            <li>Adjust filter wavelength based on local ridge frequency from Step 4</li>
            <li>Apply filters block-by-block for adaptive enhancement</li>
            <li>Enhance ridge-valley separation and clarity</li>
            <li>Reduce noise while preserving ridge structure</li>
            <li>Prepare enhanced image for binarization</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # Check prerequisites
    if 'normalized_image' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>No Normalized Image Available</h3>
            <p>Please complete previous steps first:</p>
            <ol>
                <li>Step 1: Upload and Preprocess</li>
                <li>Step 2: Normalization</li>
                <li>Step 3: Orientation Field</li>
                <li>Step 4: Ridge Frequency</li>
            </ol>
            </div>
        """, unsafe_allow_html=True)
        return
    
    if 'orientation_field' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>No Orientation Field Available</h3>
            <p>Please complete Step 3: Orientation Field Estimation first.</p>
            </div>
        """, unsafe_allow_html=True)
        return
    
    if 'frequency_map' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>No Frequency Map Available</h3>
            <p>Please complete Step 4: Ridge Frequency Estimation first.</p>
            </div>
        """, unsafe_allow_html=True)
        return
    
    normalized_image = st.session_state.normalized_image
    orientation_field = st.session_state.orientation_field
    frequency_map = st.session_state.frequency_map
    block_size = st.session_state.get('orientation_block_size', 16)
    
    # Sidebar controls
    with st.sidebar:
        st.header("Gabor Filter Parameters")
        
        st.markdown("---")
        st.subheader("Gaussian Envelope Parameters")
        st.markdown("*Standard deviation values from research literature*")
        
        sigma_x = st.slider(
            "Sigma X", 2.0, 8.0, 4.0, 0.5,
            help="Standard deviation along x-axis (typically 4.0 for 500 DPI fingerprints)"
        )
        
        sigma_y = st.slider(
            "Sigma Y", 2.0, 8.0, 4.0, 0.5,
            help="Standard deviation along y-axis (typically 4.0 for 500 DPI fingerprints)"
        )
        
        use_fixed_sigma = st.checkbox(
            "Use Fixed Sigma Values", value=True,
            help="Use fixed sigma values (recommended) vs adaptive sigma based on wavelength"
        )
        
        st.markdown("---")
        st.subheader("Enhancement Control")
        
        enhancement_strength = st.slider(
            "Enhancement Strength", 0.5, 2.0, 1.0, 0.1,
            help="Amplification factor for filter response (1.0 = standard)"
        )
        
        st.markdown("---")
        st.subheader("Display Options")
        show_kernels = st.checkbox("Show Sample Gabor Kernels", value=True)
        show_metrics = st.checkbox("Show Enhancement Metrics", value=True)
        show_statistics = st.checkbox("Show Detailed Statistics", value=True)
        
        st.markdown("---")
        st.info("Research paper standard: sigma_x = sigma_y = 4.0 pixels")
    
    # Apply Gabor enhancement
    with st.spinner("Applying adaptive Gabor filtering based on local orientation and frequency..."):
        enhanced_image = enhance_fingerprint_gabor(
            normalized_image,
            orientation_field,
            frequency_map,
            block_size=block_size,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            use_fixed_sigma=use_fixed_sigma,
            enhancement_strength=enhancement_strength
        )
    
    # Save to session state
    st.session_state.enhanced_image = enhanced_image
    st.session_state.enhancement_applied = True
    
    # Success message
    st.markdown("""
        <div class="success-box">
        <p><strong>Enhancement Complete</strong></p>
        <p>Gabor filtering has been applied successfully. Ridge structures have been enhanced 
        using filters tuned to local orientation and frequency. The enhanced image shows improved 
        ridge-valley separation and reduced noise.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Display enhancement comparison
    st.subheader("Enhancement Results")
    
    if 'original_image' in st.session_state:
        fig_comparison = create_triple_comparison(
            st.session_state.original_image,
            normalized_image,
            enhanced_image
        )
    else:
        from visualization import create_comparison_plot
        fig_comparison = create_comparison_plot(
            normalized_image, enhanced_image,
            "Normalized", "Gabor Enhanced"
        )
    
    st.pyplot(fig_comparison)
    
    # Download button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.download_button(
            label="Download Enhancement Comparison",
            data=fig_to_bytes(fig_comparison),
            file_name="gabor_enhancement.png",
            mime="image/png",
            use_container_width=True
        )
    
    # Quality assessment
    enhancement_metrics = calculate_enhancement_quality(normalized_image, enhanced_image)
    
    # Save quality to session state
    st.session_state.enhancement_quality = enhancement_metrics['enhancement_score']
    
    if show_statistics:
        st.subheader("Enhancement Quality Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Contrast Improvement</div>
                    <div class="metric-value">{enhancement_metrics['contrast_improvement']:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Clarity Improvement</div>
                    <div class="metric-value">{enhancement_metrics['clarity_improvement']:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Enhancement Score</div>
                    <div class="metric-value">{enhancement_metrics['enhancement_score']:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Quality Level</div>
                    <div class="metric-value">{enhancement_metrics['quality_level']}</div>
                </div>
            """, unsafe_allow_html=True)
        
        # Detailed statistics
        st.subheader("Detailed Statistical Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Before Enhancement (Normalized Image):**")
            st.write(f"Mean Intensity: {np.mean(normalized_image):.2f}")
            st.write(f"Standard Deviation: {np.std(normalized_image):.2f}")
            st.write(f"Contrast Ratio: {enhancement_metrics['contrast_before']:.4f}")
            st.write(f"Ridge Clarity Score: {enhancement_metrics['clarity_before']:.2f}")
            st.write(f"Intensity Range: [{normalized_image.min()}, {normalized_image.max()}]")
        
        with col2:
            st.markdown("**After Enhancement (Gabor Filtered):**")
            st.write(f"Mean Intensity: {np.mean(enhanced_image):.2f}")
            st.write(f"Standard Deviation: {np.std(enhanced_image):.2f}")
            st.write(f"Contrast Ratio: {enhancement_metrics['contrast_after']:.4f}")
            st.write(f"Ridge Clarity Score: {enhancement_metrics['clarity_after']:.2f}")
            st.write(f"Intensity Range: [{enhanced_image.min()}, {enhanced_image.max()}]")
        
        # Quality interpretation
        st.markdown("---")
        if enhancement_metrics['enhancement_score'] > 40:
            st.success("Excellent enhancement quality - significant improvement in ridge clarity and contrast")
        elif enhancement_metrics['enhancement_score'] > 20:
            st.info("Good enhancement quality - noticeable improvement in ridge structure")
        elif enhancement_metrics['enhancement_score'] > 0:
            st.warning("Fair enhancement quality - some improvement visible, consider parameter adjustment")
        else:
            st.error("Poor enhancement quality - check normalization and try different parameters")
    
    # Show Gabor kernels
    if show_kernels:
        st.subheader("Sample Gabor Filter Kernels")
        
        # Create custom visualization since we need to pass sigma values
        from image_processing import create_gabor_kernel
        import matplotlib.pyplot as plt
        
        blocks_h, blocks_w = orientation_field.shape
        num_samples = 6
        
        # Select sample positions
        positions = []
        rows = int(np.sqrt(num_samples))
        cols = int(np.ceil(num_samples / rows))
        
        for i in range(rows):
            for j in range(cols):
                if len(positions) >= num_samples:
                    break
                pos_i = int((i + 0.5) * blocks_h / rows)
                pos_j = int((j + 0.5) * blocks_w / cols)
                positions.append((pos_i, pos_j))
        
        fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
        if num_samples == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        for idx, (i, j) in enumerate(positions):
            theta = orientation_field[i, j]
            freq = frequency_map[i, j]
            wavelength = 1.0 / freq if freq > 0 else 10.0
            
            # Create kernel
            kernel = create_gabor_kernel(wavelength, theta, sigma_x, sigma_y)
            
            # Display kernel
            im = axes[idx].imshow(kernel, cmap='RdBu_r', interpolation='bilinear')
            axes[idx].set_title(f'Block ({i},{j})\ntheta={np.degrees(theta):.1f} deg, f={freq:.3f}',
                               fontsize=9)
            axes[idx].axis('off')
            plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
        
        # Hide extra subplots
        for idx in range(len(positions), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        st.markdown("""
            <div class="info-box">
            <p><strong>Kernel Interpretation:</strong></p>
            <ul>
                <li><strong>Red and Blue Regions:</strong> Positive and negative phases of sinusoidal carrier</li>
                <li><strong>Filter Orientation:</strong> Aligned perpendicular to ridge direction</li>
                <li><strong>Wavelength:</strong> Tuned to match local ridge spacing (1/frequency)</li>
                <li><strong>Gaussian Envelope:</strong> Provides spatial localization and smooth tapering</li>
                <li><strong>Zero DC Component:</strong> Mean of kernel is zero (DC removed)</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Show enhancement metrics plot
    if show_metrics:
        st.subheader("Enhancement Metrics Visualization")
        fig_metrics = create_enhancement_metrics_plot(normalized_image, enhanced_image)
        st.pyplot(fig_metrics)
        
        st.markdown("""
            <div class="info-box">
            <p><strong>Metrics Explanation:</strong></p>
            <ul>
                <li><strong>Top Row Histograms:</strong> Show changes in intensity distribution</li>
                <li><strong>Bottom Row Gradient Maps:</strong> Indicate edge clarity and ridge sharpness</li>
                <li><strong>Hot Colors (Yellow/White):</strong> Stronger gradients indicating clearer ridges</li>
                <li><strong>Enhancement Goal:</strong> Stronger, more uniform gradients in ridge regions</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Parameter guidance
    st.subheader("Parameter Tuning Guide")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="info-box">
            <h4>Sigma Parameters (2.0-8.0 pixels)</h4>
            <ul>
                <li><strong>Small Values (2.0-3.0):</strong><br/>
                Smaller filters, more localized response<br/>
                Use for: High-quality images with fine ridge details<br/>
                Risk: May be sensitive to noise</li>
                <br/>
                <li><strong>Standard Values (4.0):</strong><br/>
                Balanced approach, works for most fingerprints<br/>
                Use for: Normal quality 500 DPI fingerprints<br/>
                Recommended: sigma_x = sigma_y = 4.0</li>
                <br/>
                <li><strong>Large Values (5.0-8.0):</strong><br/>
                Larger filters, more smoothing<br/>
                Use for: Noisy images needing more averaging<br/>
                Risk: May lose fine details</li>
            </ul>
            
            <h4>Fixed vs Adaptive Sigma</h4>
            <ul>
                <li><strong>Fixed Sigma (Recommended):</strong><br/>
                Uses constant sigma values across entire image<br/>
                More stable, consistent results<br/>
                Follows research literature standards</li>
                <br/>
                <li><strong>Adaptive Sigma:</strong><br/>
                Scales sigma with local wavelength<br/>
                May work better for varying ridge density<br/>
                More experimental approach</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="info-box">
            <h4>Enhancement Strength (0.5-2.0)</h4>
            <ul>
                <li><strong>Low Strength (0.5-0.8):</strong><br/>
                Subtle enhancement, preserves original range<br/>
                Use for: Already good quality images<br/>
                Result: Conservative improvement</li>
                <br/>
                <li><strong>Standard Strength (1.0):</strong><br/>
                Normal enhancement, balanced approach<br/>
                Use for: Most fingerprints<br/>
                Result: Good improvement without artifacts</li>
                <br/>
                <li><strong>High Strength (1.2-2.0):</strong><br/>
                Aggressive enhancement, maximum contrast<br/>
                Use for: Poor quality or faint ridges<br/>
                Risk: May introduce artifacts or over-enhance</li>
            </ul>
            
            <h4>Troubleshooting</h4>
            <ul>
                <li><strong>Pixelated Output:</strong> Increase sigma values (try 5.0 or 6.0)</li>
                <li><strong>Unclear Ridges:</strong> Check Steps 2-4 quality first</li>
                <li><strong>Over-enhancement:</strong> Reduce enhancement strength</li>
                <li><strong>Blocky Artifacts:</strong> Increase smoothing in Step 3 or 4</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Algorithm details
    st.subheader("Gabor Filter Mathematical Formulation")
    
    st.markdown("""
        <div class="info-box">
        <h4>Gabor Function (Research Paper Formulation)</h4>
        <p><strong>Formula:</strong></p>
        <p>G(x, y; θ, f) = exp(-1/2 × [x_θ²/σ_x² + y_θ²/σ_y²]) × cos(2πf × x_θ)</p>
        
        <p><strong>Coordinate Rotation:</strong></p>
        <ul>
            <li>x_θ = x × cos(θ) - y × sin(θ)</li>
            <li>y_θ = x × sin(θ) + y × cos(θ)</li>
        </ul>
        
        <p><strong>Parameters:</strong></p>
        <ul>
            <li><strong>θ (theta):</strong> Orientation angle from orientation field (radians)</li>
            <li><strong>f (frequency):</strong> Ridge frequency from frequency map (cycles/pixel)</li>
            <li><strong>σ_x (sigma_x):</strong> Standard deviation along x-axis (pixels)</li>
            <li><strong>σ_y (sigma_y):</strong> Standard deviation along y-axis (pixels)</li>
        </ul>
        
        <p><strong>Two Components:</strong></p>
        <ul>
            <li><strong>Gaussian Envelope:</strong> exp(-1/2 × [x_θ²/σ_x² + y_θ²/σ_y²])<br/>
            Provides spatial localization and smooth tapering to zero at edges</li>
            <li><strong>Sinusoidal Carrier:</strong> cos(2πf × x_θ)<br/>
            Creates oscillating pattern matching local ridge frequency</li>
        </ul>
        
        <p><strong>Normalization:</strong></p>
        <ul>
            <li>DC component removed: kernel mean subtracted</li>
            <li>L1 normalization: sum of absolute values = 1</li>
            <li>Energy preservation during filtering</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # Next steps
    st.markdown("---")
    st.subheader("Next Steps")
    st.markdown("""
        <div class="success-box">
        <p><strong>Ready for Binarization</strong></p>
        <p>Your fingerprint has been successfully enhanced using adaptive Gabor filtering. 
        The improved ridge-valley separation makes subsequent processing more accurate.</p>
        
        <p><strong>You can now proceed to:</strong></p>
        <ul>
            <li><strong>Step 6:</strong> Binarization - Convert to binary black-white representation</li>
            <li><strong>Step 7:</strong> Ridge Thinning - Extract one-pixel-wide ridge skeletons</li>
            <li><strong>Step 8:</strong> Minutiae Extraction - Identify ridge endings and bifurcations</li>
        </ul>
        
        <p><strong>Why Enhancement Matters:</strong></p>
        <ul>
            <li>Better binarization: Clearer ridge-valley boundaries enable more accurate thresholding</li>
            <li>Reduced noise: Smoother valley regions prevent false minutiae</li>
            <li>Preserved structure: Ridge connectivity maintained for accurate thinning</li>
            <li>Higher accuracy: Overall improvement in minutiae extraction quality</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # Additional information
    with st.expander("Understanding Gabor Filters for Fingerprints"):
        st.markdown("""
        **Why Gabor Filters are Optimal:**
        
        Gabor filters are considered optimal for fingerprint enhancement because they provide:
        1. **Frequency Selectivity:** Can be tuned to specific ridge wavelengths
        2. **Orientation Selectivity:** Can be aligned with ridge directions
        3. **Spatial Localization:** Gaussian envelope provides local processing
        4. **Optimal Joint Resolution:** Best simultaneous resolution in spatial and frequency domains
        
        **Adaptive vs Fixed Filtering:**
        
        **Adaptive Filtering (Our Implementation):**
        - Each block gets a unique filter tuned to its orientation and frequency
        - Handles varying ridge patterns across the fingerprint
        - More computationally intensive but significantly better results
        - Essential for real-world fingerprints with varying quality
        
        **Fixed Filtering:**
        - Same filter parameters across entire image
        - Simpler and faster but poor results for real fingerprints
        - Only works well on synthetic or ideal images
        
        **Physical Interpretation:**
        
        When a Gabor filter is convolved with the fingerprint:
        - **Strong positive response:** Ridge aligned with filter orientation
        - **Strong negative response:** Valley aligned with filter orientation
        - **Weak response:** No clear ridge-valley pattern (noise region)
        
        By tuning wavelength to local frequency and orientation to local ridge direction, 
        we maximize the response for actual ridges while suppressing noise.
        
        **Research Foundation:**
        
        This implementation follows the formulation from fingerprint enhancement research papers:
        - Hong, L., Wan, Y., & Jain, A. K. (1998). Fingerprint image enhancement
        - Uses fixed sigma values (typically 4.0 pixels for 500 DPI)
        - Block-wise adaptive processing for varying ridge characteristics
        - Proven effective across diverse fingerprint databases
        """)

if __name__ == "__main__":
    main()