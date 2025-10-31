"""
Page 4: Ridge Frequency Estimation using X-Signature Method
"""

import streamlit as st
import sys
import os
import numpy as np

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from image_processing import estimate_ridge_frequency
from visualization import (create_frequency_visualization, create_frequency_histogram,
                          create_3d_frequency_surface, create_combined_orientation_frequency,
                          visualize_sample_xsignatures, fig_to_bytes)
from quality_metrics import calculate_frequency_quality

st.set_page_config(page_title="Ridge Frequency", page_icon="signal", layout="wide")

# Custom CSS with pink/magenta theme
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
        background: linear-gradient(135deg, #ec4899 0%, #db2777 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(236, 72, 153, 0.3);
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
        background: linear-gradient(135deg, #ec4899 0%, #db2777 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(236, 72, 153, 0.25);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(236, 72, 153, 0.35);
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
    st.markdown('<div class="step-header">Step 4: Ridge Frequency Estimation</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
        <h3>Purpose</h3>
        <p>Estimate local ridge frequency (spacing) for each block using the x-signature method. 
        Ridge frequency information is essential for adaptive Gabor filtering, as filters must 
        match the local wavelength of ridge patterns for optimal enhancement.</p>
        
        <h4>What This Step Does:</h4>
        <ul>
            <li>Compute ridge spacing (frequency) for each block in the fingerprint</li>
            <li>Use x-signature method: project ridges along orientation direction</li>
            <li>Detect peaks in x-signature signal to count ridges</li>
            <li>Calculate frequency as inverse of average ridge spacing</li>
            <li>Apply smoothing to create consistent frequency map</li>
            <li>Validate frequencies are within acceptable physiological range</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # Check if previous steps are complete
    if 'normalized_image' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>No Normalized Image Available</h3>
            <p>Please complete the previous steps first:</p>
            <ol>
                <li><strong>Step 1:</strong> Upload and Preprocess - Upload your fingerprint image</li>
                <li><strong>Step 2:</strong> Normalization - Apply CLAHE normalization</li>
                <li><strong>Step 3:</strong> Orientation Field - Estimate ridge directions</li>
            </ol>
            </div>
        """, unsafe_allow_html=True)
        return
    
    if 'orientation_field' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>No Orientation Field Available</h3>
            <p>Please complete <strong>Step 3: Orientation Field Estimation</strong> before proceeding.</p>
            <p>Ridge frequency estimation requires orientation information to properly analyze ridge patterns.</p>
            </div>
        """, unsafe_allow_html=True)
        return
    
    normalized_image = st.session_state.normalized_image
    orientation_field = st.session_state.orientation_field
    block_size = st.session_state.get('orientation_block_size', 16)
    
    # Sidebar controls
    with st.sidebar:
        st.header("Ridge Frequency Parameters")
        
        st.markdown("---")
        st.subheader("Block Processing")
        st.markdown("*Must match orientation field settings*")
        
        st.info(f"Block Size: {block_size} x {block_size} pixels (from Step 3)")
        
        st.markdown("---")
        st.subheader("X-Signature Parameters")
        st.markdown("*Controls frequency estimation algorithm*")
        
        window_size = st.slider(
            "Window Size (blocks)", 3, 9, 5, 2,
            help="Size of neighborhood for frequency computation - larger = smoother"
        )
        
        st.markdown("---")
        st.subheader("Frequency Bounds")
        st.markdown("*Valid frequency range (cycles/pixel)*")
        
        min_freq = st.slider(
            "Minimum Frequency", 0.03, 0.10, 0.05, 0.01,
            help="Lower bound for valid frequencies"
        )
        
        max_freq = st.slider(
            "Maximum Frequency", 0.15, 0.35, 0.25, 0.01,
            help="Upper bound for valid frequencies"
        )
        
        st.markdown("---")
        st.subheader("Display Options")
        show_statistics = st.checkbox("Show Detailed Statistics", value=False)
        show_histogram = st.checkbox("Show Frequency Distribution", value=True)
        show_3d = st.checkbox("Show 3D Surface Plot", value=False)
        show_xsignatures = st.checkbox("Show Sample X-Signatures", value=True)
        show_combined = st.checkbox("Show Combined View", value=True)
        
        st.markdown("---")
        st.info("Typical ridge frequency: 0.10 - 0.15 cycles/pixel")
        
        # Show expected wavelength
        st.markdown("**Expected Ridge Wavelength:**")
        st.write(f"Min: {1/max_freq:.1f} pixels")
        st.write(f"Max: {1/min_freq:.1f} pixels")
    
    # Estimate ridge frequency
    with st.spinner("Computing ridge frequency using x-signature method..."):
        frequency_map = estimate_ridge_frequency(
            normalized_image, 
            orientation_field,
            block_size=block_size,
            window_size=window_size,
            min_freq=min_freq,
            max_freq=max_freq
        )
    
    # Save to session state
    st.session_state.frequency_map = frequency_map
    st.session_state.frequency_applied = True
    
    # Success message
    st.markdown("""
        <div class="success-box">
        <p><strong>Frequency Estimation Complete</strong></p>
        <p>Ridge frequency has been computed for all blocks using the x-signature method. 
        Each block now has an associated frequency value representing local ridge spacing, 
        which will be used for adaptive Gabor filter design in the next step.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Display frequency visualization
    st.subheader("Ridge Frequency Map")
    fig_freq = create_frequency_visualization(normalized_image, frequency_map, block_size)
    st.pyplot(fig_freq)
    
    # Download button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.download_button(
            label="Download Frequency Map",
            data=fig_to_bytes(fig_freq),
            file_name="frequency_map.png",
            mime="image/png",
            use_container_width=True
        )
    
    # Quality assessment
    freq_metrics = calculate_frequency_quality(frequency_map, min_freq, max_freq)
    
    # Save quality to session state
    st.session_state.frequency_quality = freq_metrics['quality_score']
    
    if show_statistics:
        st.subheader("Frequency Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Mean Frequency</div>
                    <div class="metric-value">{freq_metrics['mean_frequency']:.3f}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Std Deviation</div>
                    <div class="metric-value">{freq_metrics['std_frequency']:.3f}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Valid Blocks</div>
                    <div class="metric-value">{freq_metrics['valid_percentage']:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Quality Score</div>
                    <div class="metric-value">{freq_metrics['quality_score']:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)
        
        # Detailed analysis
        st.subheader("Detailed Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Frequency Statistics:**")
            st.write(f"Mean Frequency: {freq_metrics['mean_frequency']:.4f} cycles/pixel")
            st.write(f"Standard Deviation: {freq_metrics['std_frequency']:.4f}")
            st.write(f"Minimum: {freq_metrics['min_frequency']:.4f}")
            st.write(f"Maximum: {freq_metrics['max_frequency']:.4f}")
            st.write(f"Range: {freq_metrics['max_frequency'] - freq_metrics['min_frequency']:.4f}")
            
            # Convert to wavelength
            mean_wavelength = 1 / freq_metrics['mean_frequency']
            st.write(f"Mean Wavelength: {mean_wavelength:.2f} pixels")
        
        with col2:
            st.markdown("**Quality Assessment:**")
            st.write(f"Quality Level: **{freq_metrics['quality_level']}**")
            st.write(f"Valid Blocks: {freq_metrics['valid_percentage']:.1f}%")
            st.write(f"Consistency Score: {freq_metrics['consistency_score']:.1f}%")
            
            if freq_metrics['quality_score'] > 80:
                st.success("Excellent frequency estimation quality")
            elif freq_metrics['quality_score'] > 60:
                st.info("Good frequency estimation quality")
            else:
                st.warning("Consider adjusting window size or frequency bounds")
    
    # Histogram
    if show_histogram:
        st.subheader("Frequency Distribution")
        fig_hist = create_frequency_histogram(frequency_map)
        st.pyplot(fig_hist)
        
        st.markdown("""
            <div class="info-box">
            <p><strong>Histogram Interpretation:</strong></p>
            <ul>
                <li><strong>Red Line:</strong> Mean frequency across all blocks</li>
                <li><strong>Orange Line:</strong> Median frequency (robust to outliers)</li>
                <li><strong>Peak Location:</strong> Most common ridge spacing in fingerprint</li>
                <li><strong>Distribution Width:</strong> Indicates variability of ridge spacing</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # 3D Surface
    if show_3d:
        st.subheader("3D Frequency Surface")
        fig_3d = create_3d_frequency_surface(frequency_map)
        st.pyplot(fig_3d)
    
    # X-Signature Examples
    if show_xsignatures:
        st.subheader("Sample X-Signature Analysis")
        fig_xsig = visualize_sample_xsignatures(
            normalized_image, orientation_field, frequency_map, block_size, num_samples=4
        )
        st.pyplot(fig_xsig)
        
        st.markdown("""
            <div class="info-box">
            <p><strong>X-Signature Explanation:</strong></p>
            <ul>
                <li><strong>Top Row:</strong> Sample blocks from different fingerprint regions</li>
                <li><strong>Bottom Row:</strong> Corresponding x-signatures (1D wave patterns)</li>
                <li><strong>Peaks:</strong> Represent ridge positions after projection</li>
                <li><strong>Peak Spacing:</strong> Indicates local ridge frequency</li>
                <li><strong>Regular Patterns:</strong> Indicate good quality ridges</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Combined view
    if show_combined:
        st.subheader("Combined Orientation and Frequency")
        fig_combined = create_combined_orientation_frequency(
            normalized_image, orientation_field, frequency_map, block_size
        )
        st.pyplot(fig_combined)
    
    # Algorithm details
    st.subheader("Algorithm Implementation Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
            <div class="algorithm-box">
            <h4>X-Signature Method</h4>
            <ul>
                <li><strong>Step 1:</strong> Extract window around each block ({window_size}x{window_size} blocks)</li>
                <li><strong>Step 2:</strong> Rotate window to align ridges horizontally using orientation angle</li>
                <li><strong>Step 3:</strong> Sum pixel values along columns to create 1D signal (x-signature)</li>
                <li><strong>Step 4:</strong> Normalize x-signature to zero mean and unit variance</li>
                <li><strong>Step 5:</strong> Apply Savitzky-Golay filter for smoothing</li>
                <li><strong>Step 6:</strong> Detect peaks in smoothed signal using scipy.signal.find_peaks</li>
                <li><strong>Step 7:</strong> Calculate distances between consecutive peaks</li>
                <li><strong>Step 8:</strong> Filter outliers using median-based thresholding</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="algorithm-box">
            <h4>Frequency Calculation</h4>
            <ul>
                <li><strong>Formula:</strong> Frequency = 1 / Average_Peak_Distance</li>
                <li><strong>Valid Range:</strong> [{min_freq:.3f}, {max_freq:.3f}] cycles/pixel</li>
                <li><strong>Wavelength Range:</strong> [{1/max_freq:.1f}, {1/min_freq:.1f}] pixels</li>
                <li><strong>Outlier Filtering:</strong> Peaks must be within 0.5-2.0 times median distance</li>
                <li><strong>Default Frequency:</strong> 0.10 cycles/pixel for blocks with insufficient data</li>
                <li><strong>Post-processing:</strong> Median filter (3x3) followed by Gaussian smoothing</li>
                <li><strong>Interpolation:</strong> Cubic interpolation used for rotation to preserve ridge structure</li>
                <li><strong>Peak Detection:</strong> Minimum distance of 5 pixels, prominence threshold of 0.2</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Parameter tuning guide
    st.subheader("Parameter Tuning Guide")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="info-box">
            <h4>Window Size Selection</h4>
            <ul>
                <li><strong>3 blocks:</strong>
                    <br/>Local adaptation, captures fine variations
                    <br/>May be noisy for poor quality images
                    <br/>Use for: High quality fingerprints</li>
                <br/>
                <li><strong>5 blocks (Recommended):</strong>
                    <br/>Balanced between detail and stability
                    <br/>Standard for most fingerprints
                    <br/>Use for: Normal quality images</li>
                <br/>
                <li><strong>7-9 blocks:</strong>
                    <br/>Very smooth frequency estimates
                    <br/>Less sensitive to local noise
                    <br/>Use for: Noisy or low quality images</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="info-box">
            <h4>Frequency Bounds</h4>
            <ul>
                <li><strong>Minimum Frequency (0.03-0.10):</strong>
                    <br/>Lower = allows wider ridge spacing
                    <br/>Typical: 0.05 cycles/pixel
                    <br/>Wavelength: Up to 20 pixels between ridges</li>
                <br/>
                <li><strong>Maximum Frequency (0.15-0.35):</strong>
                    <br/>Higher = allows tighter ridge spacing
                    <br/>Typical: 0.25 cycles/pixel
                    <br/>Wavelength: Down to 4 pixels between ridges</li>
                <br/>
                <li><strong>Physiological Range:</strong>
                    <br/>Most fingerprints: 0.08 - 0.18 cycles/pixel
                    <br/>Wavelength: 5-12 pixels (typical scanner resolution)</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Troubleshooting
    st.subheader("Quality Assessment and Troubleshooting")
    
    st.markdown("""
        <div class="info-box">
        <h4>Common Issues and Solutions</h4>
        <ul>
            <li><strong>Low Valid Blocks Percentage (below 80%):</strong>
                <br/>Problem: Many blocks have frequencies outside valid range
                <br/>Solution: Adjust min/max frequency bounds or increase window size</li>
            <br/>
            <li><strong>High Standard Deviation (above 0.04):</strong>
                <br/>Problem: Inconsistent frequency estimates across fingerprint
                <br/>Solution: Increase window size for more smoothing, or check image quality</li>
            <br/>
            <li><strong>Uniform Frequency Map:</strong>
                <br/>Problem: All blocks have similar frequency (lack of adaptation)
                <br/>Solution: Decrease window size for more local adaptation</li>
            <br/>
            <li><strong>Noisy Frequency Map:</strong>
                <br/>Problem: Abrupt changes between adjacent blocks
                <br/>Solution: Increase window size or apply additional smoothing</li>
            <br/>
            <li><strong>No X-Signature Peaks:</strong>
                <br/>Problem: Poor ridge quality or incorrect orientation
                <br/>Solution: Check normalization and orientation field quality</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # Expected results
    st.subheader("Expected Results for Good Quality Fingerprints")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="info-box">
            <h4>Frequency Statistics</h4>
            <ul>
                <li>Mean: 0.10 - 0.15 cycles/pixel</li>
                <li>Std Dev: Less than 0.03</li>
                <li>Range: 0.08 - 0.18</li>
                <li>Valid Blocks: Greater than 90%</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="info-box">
            <h4>Quality Scores</h4>
            <ul>
                <li>Overall: Greater than 80%</li>
                <li>Consistency: Greater than 85%</li>
                <li>Quality Level: Excellent or Good</li>
                <li>No outliers beyond bounds</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="info-box">
            <h4>Visual Characteristics</h4>
            <ul>
                <li>Smooth frequency transitions</li>
                <li>Gradual color changes in heatmap</li>
                <li>Clear peaks in x-signatures</li>
                <li>Regular peak spacing patterns</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Next steps
    st.markdown("---")
    st.subheader("Next Steps")
    st.markdown("""
        <div class="success-box">
        <p><strong>Ready for Gabor Filtering</strong></p>
        <p>Your frequency map has been successfully computed. You can now proceed to:</p>
        <ul>
            <li><strong>Step 5:</strong> Gabor Filter Bank - Create adaptive filters using both orientation and frequency</li>
            <li><strong>Step 6:</strong> Ridge Enhancement - Apply Gabor filters for optimal ridge structure improvement</li>
        </ul>
        <p><strong>Important Note:</strong> The Gabor filters will be aligned to the orientation field 
        and tuned to the frequency map, ensuring that each filter matches the local ridge characteristics. 
        This adaptive approach produces significantly better enhancement than fixed-parameter filtering.</p>
        
        <p><strong>Technical Details:</strong></p>
        <ul>
            <li>Filter wavelength (lambda) = 1 / frequency for each block</li>
            <li>Filter orientation (theta) = orientation field value for each block</li>
            <li>This ensures filters are perpendicular to ridges with matching wavelength</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # Additional information
    st.markdown("---")
    st.subheader("Additional Information")
    
    with st.expander("Understanding Ridge Frequency"):
        st.markdown("""
        **What is Ridge Frequency?**
        
        Ridge frequency represents the number of ridge-valley cycles per unit distance in a fingerprint. 
        It is expressed in cycles per pixel and is the inverse of ridge wavelength (spacing).
        
        **Why is it Important?**
        
        1. **Adaptive Filtering:** Gabor filters must match local ridge spacing for optimal enhancement
        2. **Quality Assessment:** Consistent frequency indicates good ridge structure
        3. **Feature Extraction:** Frequency is a discriminative feature for fingerprint matching
        4. **Liveness Detection:** Frequency patterns can help detect fake fingerprints
        
        **Typical Values:**
        
        - High-resolution scanners (500+ DPI): 0.08 - 0.12 cycles/pixel
        - Standard scanners (500 DPI): 0.10 - 0.15 cycles/pixel
        - Low-resolution images: 0.15 - 0.20 cycles/pixel
        
        **Physical Interpretation:**
        
        A frequency of 0.10 cycles/pixel means:
        - One complete ridge-valley cycle every 10 pixels
        - Ridge wavelength = 10 pixels
        - At 500 DPI: ~0.5mm ridge spacing (physiologically accurate)
        """)
    
    with st.expander("X-Signature Method Details"):
        st.markdown("""
        **Algorithm Overview:**
        
        The x-signature method is a robust technique for estimating ridge frequency:
        
        1. **Region Selection:** Extract a window around each block
        2. **Rotation:** Align ridges horizontally using the orientation angle
        3. **Projection:** Sum pixel values along columns to create 1D signal
        4. **Normalization:** Remove mean and normalize to unit variance
        5. **Smoothing:** Apply Savitzky-Golay filter to reduce noise
        6. **Peak Detection:** Find ridge positions in the smoothed signal
        7. **Distance Calculation:** Measure spacing between consecutive peaks
        8. **Frequency Estimation:** Calculate as inverse of average spacing
        
        **Advantages:**
        
        - Robust to noise due to averaging over multiple ridges
        - Adapts to local ridge patterns through block-wise processing
        - Works well with orientation information from previous step
        - Handles varying ridge quality through outlier filtering
        
        **Limitations:**
        
        - Requires accurate orientation estimation
        - Needs sufficient ridge-valley contrast
        - May fail in regions with very poor quality or scars
        - Sensitive to rotation quality (cubic interpolation used)
        """)
    
    with st.expander("Performance Metrics"):
        st.markdown(f"""
        **Current Session Metrics:**
        
        - Total Blocks Processed: {frequency_map.size}
        - Valid Frequency Blocks: {int(freq_metrics['valid_percentage'] * frequency_map.size / 100)}
        - Mean Computation Time: ~0.1-0.3 seconds per block
        - Total Processing Time: Varies with image size and parameters
        
        **Quality Benchmarks:**
        
        - Excellent (80-100%): Very consistent frequency, minimal outliers
        - Good (60-80%): Acceptable frequency estimates, some variation
        - Fair (40-60%): Noisy estimates, consider parameter adjustment
        - Poor (below 40%): Significant issues, check image quality
        
        **Algorithm Complexity:**
        
        - Time Complexity: O(n × m × w²) where n×m is frequency map size, w is window size
        - Space Complexity: O(h × w) where h×w is image size
        - Parallelization: Can be parallelized at block level for faster processing
        """)

if __name__ == "__main__":
    main()