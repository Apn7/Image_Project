"""
Page 6: Image Binarization
Convert enhanced fingerprint to binary using Otsu's adaptive thresholding
"""

import streamlit as st
import sys
import os
import numpy as np

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from image_processing import binarize_fingerprint
from visualization import fig_to_bytes
import matplotlib.pyplot as plt

st.set_page_config(page_title="Binarization", page_icon="🎯", layout="wide")

# Custom CSS with purple theme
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
        background: linear-gradient(135deg, #a855f7 0%, #9333ea 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(168, 85, 247, 0.3);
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
        background: linear-gradient(135deg, #a855f7 0%, #9333ea 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(168, 85, 247, 0.25);
        transition: transform 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(168, 85, 247, 0.35);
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
    st.markdown('<div class="step-header">Step 6: Image Binarization</div>',
                unsafe_allow_html=True)

    st.markdown("""
        <div class="info-box">
        <h3>Purpose</h3>
        <p>Convert enhanced image to binary using Otsu's threshold. This step transforms the
        grayscale enhanced fingerprint into a binary (black and white) image where ridges are
        black (0) and valleys are white (255), making it ready for thinning and minutiae extraction.</p>

        <h4>What This Step Does:</h4>
        <ul>
            <li>Apply Otsu's adaptive thresholding algorithm</li>
            <li>Automatically determine optimal threshold value</li>
            <li>Convert grayscale pixels to binary (0 or 255)</li>
            <li>Maximize inter-class variance for separation</li>
            <li>Create clear ridge-valley distinction</li>
            <li>Prepare binary image for ridge thinning</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    # Check prerequisites
    if 'enhanced_image' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>No Enhanced Image Available</h3>
            <p>Please complete previous steps first:</p>
            <ol>
                <li>Step 1: Upload and Preprocess</li>
                <li>Step 2: Normalization</li>
                <li>Step 3: Orientation Field</li>
                <li>Step 4: Ridge Frequency</li>
                <li>Step 5: Gabor Enhancement</li>
            </ol>
            </div>
        """, unsafe_allow_html=True)
        return

    enhanced_image = st.session_state.enhanced_image

    # Apply Otsu's thresholding
    with st.spinner("Applying Otsu's adaptive thresholding..."):
        binary_image, threshold_value, metrics = binarize_fingerprint(enhanced_image)

    # Save to session state
    st.session_state.binary_image = binary_image
    st.session_state.threshold_value = threshold_value
    st.session_state.binarization_metrics = metrics
    st.session_state.binarization_applied = True

    # Extract metrics for easy access
    black_percentage = metrics['black_percentage']
    white_percentage = metrics['white_percentage']
    quality_score = metrics['quality_score']
    black_pixels = metrics['black_pixels']
    white_pixels = metrics['white_pixels']

    # Success message
    st.markdown("""
        <div class="success-box">
        <p><strong>Binarization Complete!</strong></p>
        <p>Binary image ready for thinning. Otsu's method has automatically determined the optimal
        threshold value to separate ridges from valleys, creating a clean binary representation.</p>
        </div>
    """, unsafe_allow_html=True)

    # Display binarization comparison
    st.subheader("Binarization Results")

    # Create custom triple comparison for binarization
    fig_comparison, axes = plt.subplots(1, 3, figsize=(18, 6))

    if 'original_image' in st.session_state:
        axes[0].imshow(st.session_state.original_image, cmap='gray')
        axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
    else:
        axes[0].imshow(enhanced_image, cmap='gray')
        axes[0].set_title('Enhanced Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')

    axes[1].imshow(enhanced_image, cmap='gray')
    axes[1].set_title('Gabor Enhanced', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(binary_image, cmap='gray')
    axes[2].set_title('Binary Image', fontsize=14, fontweight='bold')
    axes[2].axis('off')

    plt.tight_layout()
    st.pyplot(fig_comparison)

    # Download button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.download_button(
            label="Download Binarization Comparison",
            data=fig_to_bytes(fig_comparison),
            file_name="binarization_result.png",
            mime="image/png",
            use_container_width=True
        )

    # Quality metrics
    st.subheader("Binarization Metrics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Threshold Value</div>
                <div class="metric-value">{threshold_value:.0f}</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Black Pixels</div>
                <div class="metric-value">{black_percentage:.1f}%</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">White Pixels</div>
                <div class="metric-value">{white_percentage:.1f}%</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Quality Score</div>
                <div class="metric-value">{quality_score:.1f}</div>
            </div>
        """, unsafe_allow_html=True)

    # Histogram comparison
    st.subheader("Histogram Comparison")

    fig_hist, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Enhanced image histogram
    axes[0].hist(enhanced_image.ravel(), bins=256, range=(0, 256), color='teal', alpha=0.7)
    axes[0].axvline(threshold_value, color='red', linestyle='--', linewidth=2,
                    label=f'Otsu Threshold = {threshold_value:.0f}')
    axes[0].set_title('Enhanced Image Histogram', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Pixel Intensity')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Binary image histogram
    axes[1].hist(binary_image.ravel(), bins=256, range=(0, 256), color='purple', alpha=0.7)
    axes[1].set_title('Binary Image Histogram', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Pixel Intensity')
    axes[1].set_ylabel('Frequency')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig_hist)

    # Detailed statistics
    st.subheader("Detailed Statistical Analysis")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Before Binarization (Enhanced Image):**")
        st.write(f"Mean Intensity: {np.mean(enhanced_image):.2f}")
        st.write(f"Standard Deviation: {np.std(enhanced_image):.2f}")
        st.write(f"Min Intensity: {enhanced_image.min()}")
        st.write(f"Max Intensity: {enhanced_image.max()}")
        st.write(f"Median Intensity: {np.median(enhanced_image):.2f}")

    with col2:
        st.markdown("**After Binarization (Binary Image):**")
        st.write(f"Threshold Value: {threshold_value:.0f}")
        st.write(f"Black Pixels (Ridges): {black_pixels:,} ({black_percentage:.1f}%)")
        st.write(f"White Pixels (Valleys): {white_pixels:,} ({white_percentage:.1f}%)")
        st.write(f"Total Pixels: {binary_image.size:,}")
        st.write(f"Quality Score: {quality_score:.1f}/100")

    # Quality interpretation
    st.markdown("---")
    if quality_score > 90:
        st.success("Excellent binarization quality - well-balanced ridge-valley distribution")
    elif quality_score > 75:
        st.info("Good binarization quality - acceptable ridge-valley balance")
    elif quality_score > 60:
        st.warning("Fair binarization quality - somewhat imbalanced distribution")
    else:
        st.error("Poor binarization quality - highly imbalanced ridge-valley ratio")

    # Algorithm explanation
    st.subheader("Otsu's Thresholding Algorithm")

    st.markdown("""
        <div class="info-box">
        <h4>How Otsu's Method Works:</h4>
        <p><strong>Objective:</strong> Automatically find the optimal threshold that maximizes
        the variance between ridge and valley pixel classes.</p>

        <p><strong>Algorithm Steps:</strong></p>
        <ol>
            <li>Compute histogram of the grayscale enhanced image</li>
            <li>Calculate probabilities for each intensity level</li>
            <li>For each possible threshold (0-255):
                <ul>
                    <li>Split pixels into two classes (below/above threshold)</li>
                    <li>Calculate within-class variance</li>
                    <li>Calculate between-class variance</li>
                </ul>
            </li>
            <li>Select threshold that maximizes between-class variance</li>
            <li>Apply threshold: pixels below → 0 (black), pixels above → 255 (white)</li>
        </ol>

        <p><strong>Mathematical Formulation:</strong></p>
        <p>σ²<sub>between</sub>(t) = w₀(t) × w₁(t) × [μ₀(t) - μ₁(t)]²</p>

        <p><strong>Where:</strong></p>
        <ul>
            <li>w₀, w₁ = Probabilities of two classes separated by threshold t</li>
            <li>μ₀, μ₁ = Mean intensities of the two classes</li>
            <li>Optimal threshold = argmax<sub>t</sub> σ²<sub>between</sub>(t)</li>
        </ul>

        <p><strong>Advantages:</strong></p>
        <ul>
            <li>Fully automatic - no manual threshold selection needed</li>
            <li>Statistically optimal for bimodal distributions</li>
            <li>Fast computation - single pass through histogram</li>
            <li>Robust to lighting variations (after normalization)</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    # Parameter guidance
    st.subheader("Binarization Quality Guide")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
            <div class="info-box">
            <h4>Ideal Ridge-Valley Distribution</h4>
            <ul>
                <li><strong>Balanced (40-60% black):</strong><br/>
                Good fingerprint with clear ridges and valleys<br/>
                Quality Score: 90-100<br/>
                Result: Excellent for minutiae extraction</li>
                <br/>
                <li><strong>Ridge-Heavy (60-70% black):</strong><br/>
                Thick ridges or high pressure impression<br/>
                Quality Score: 70-90<br/>
                May need morphological opening</li>
                <br/>
                <li><strong>Ridge-Light (30-40% black):</strong><br/>
                Thin ridges or low pressure impression<br/>
                Quality Score: 70-90<br/>
                May need morphological closing</li>
                <br/>
                <li><strong>Highly Imbalanced (&lt;30% or &gt;70%):</strong><br/>
                Poor quality or incorrect preprocessing<br/>
                Quality Score: &lt;70<br/>
                Review Steps 2-5 quality</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="info-box">
            <h4>Troubleshooting</h4>
            <ul>
                <li><strong>Noisy Binary Image:</strong><br/>
                - Improve Gabor enhancement (Step 5)<br/>
                - Increase Gabor filter sigma values<br/>
                - Apply median filtering before binarization</li>
                <br/>
                <li><strong>Broken Ridges:</strong><br/>
                - Check normalization quality (Step 2)<br/>
                - Improve orientation field smoothing (Step 3)<br/>
                - Verify frequency estimation (Step 4)</li>
                <br/>
                <li><strong>Merged Ridges:</strong><br/>
                - Ridge frequency may be underestimated<br/>
                - Gabor filters too wide<br/>
                - Consider morphological opening post-processing</li>
                <br/>
                <li><strong>Poor Threshold Selection:</strong><br/>
                - Enhancement quality insufficient<br/>
                - Histogram may not be bimodal<br/>
                - Verify enhancement step (Step 5) results</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)

    # Next steps
    st.markdown("---")
    st.subheader("Next Steps")
    st.markdown("""
        <div class="success-box">
        <p><strong>Ready for Ridge Thinning</strong></p>
        <p>Your fingerprint has been successfully converted to binary format using Otsu's adaptive
        thresholding. The clear ridge-valley separation enables accurate ridge thinning and minutiae extraction.</p>

        <p><strong>You can now proceed to:</strong></p>
        <ul>
            <li><strong>Step 7: Ridge Thinning</strong> - Extract one-pixel-wide ridge skeletons</li>
            <li><strong>Step 8: Minutiae Extraction</strong> - Identify ridge endings and bifurcations</li>
            <li><strong>Step 9: Post-Processing</strong> - Clean up false minutiae and validate results</li>
        </ul>

        <p><strong>Why Binarization Matters:</strong></p>
        <ul>
            <li>Simplifies representation: Reduces complexity for subsequent processing</li>
            <li>Enables thinning: Binary images are required for skeletonization algorithms</li>
            <li>Improves accuracy: Clear ridge-valley distinction prevents false minutiae</li>
            <li>Reduces computation: Binary operations are faster than grayscale processing</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    # Additional information
    with st.expander("Understanding Binary Fingerprints"):
        st.markdown("""
        **Why Binary Representation:**

        Binary images simplify fingerprint representation while preserving essential ridge structure:
        1. **Computational Efficiency:** Binary operations are faster than grayscale
        2. **Clear Decision Boundaries:** No ambiguity - each pixel is either ridge or valley
        3. **Thinning Requirement:** Ridge thinning algorithms require binary input
        4. **Minutiae Extraction:** Crossing number method works on binary skeletons

        **Otsu vs Fixed Thresholding:**

        **Otsu's Method (Our Implementation):**
        - Automatically adapts to image characteristics
        - Statistically optimal for bimodal distributions
        - No manual parameter tuning required
        - Works well after proper enhancement

        **Fixed Thresholding:**
        - Uses predetermined threshold (e.g., 128)
        - Fails with varying lighting or contrast
        - Not adaptive to different fingerprints
        - May work on highly controlled images only

        **Alternative Methods:**
        - **Adaptive Thresholding:** Different thresholds for different regions
        - **Local Otsu:** Apply Otsu's method in overlapping blocks
        - **Niblack/Sauvola:** Use local statistics for threshold computation

        **Expected Results:**

        Good binarization should produce:
        - Clear, continuous ridge lines (black)
        - Clean valley regions (white)
        - Minimal noise in background
        - Preserved ridge connectivity
        - Balanced ridge-valley ratio (40-60%)

        **Impact on Minutiae:**

        Binarization quality directly affects:
        - **Ridge endings:** Broken ridges create false endings
        - **Bifurcations:** Merged ridges hide true bifurcations
        - **False minutiae:** Noise creates spurious features
        - **Detection accuracy:** Poor binarization → poor minutiae quality
        """)

if __name__ == "__main__":
    main()
