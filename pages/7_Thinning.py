"""
Page 7: Ridge Thinning (Skeletonization)
Apply morphological thinning to reduce ridges to single-pixel width
"""

import streamlit as st
import sys
import os
import numpy as np

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from image_processing import thin_fingerprint_skeleton, create_skeleton_overlay
from visualization import fig_to_bytes
import matplotlib.pyplot as plt

st.set_page_config(page_title="Ridge Thinning", page_icon="🦴", layout="wide")

# Custom CSS with indigo theme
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
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(99, 102, 241, 0.3);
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
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.25);
        transition: transform 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(99, 102, 241, 0.35);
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
    st.markdown('<div class="step-header">Step 7: Ridge Thinning</div>',
                unsafe_allow_html=True)

    st.markdown("""
        <div class="info-box">
        <h3>Purpose</h3>
        <p>Apply skeletonization to reduce ridge width to single pixels. This step transforms
        thick binary ridges into one-pixel-wide skeletons while preserving ridge connectivity
        and topology, which is essential for accurate minutiae extraction.</p>

        <h4>What This Step Does:</h4>
        <ul>
            <li>Apply morphological thinning (skeletonization) algorithm</li>
            <li>Reduce ridge structures to single-pixel width</li>
            <li>Preserve ridge connectivity and branching points</li>
            <li>Maintain topological properties of ridge patterns</li>
            <li>Remove redundant pixels while keeping skeleton structure</li>
            <li>Prepare skeleton for minutiae detection</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    # Check prerequisites
    if 'binary_image' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>No Binary Image Available</h3>
            <p>Please complete previous steps first:</p>
            <ol>
                <li>Step 1: Upload and Preprocess</li>
                <li>Step 2: Normalization</li>
                <li>Step 3: Orientation Field</li>
                <li>Step 4: Ridge Frequency</li>
                <li>Step 5: Gabor Enhancement</li>
                <li>Step 6: Binarization</li>
            </ol>
            </div>
        """, unsafe_allow_html=True)
        return

    binary_image = st.session_state.binary_image

    # Apply thinning
    with st.spinner("Applying morphological skeletonization..."):
        thinned_image, metrics = thin_fingerprint_skeleton(binary_image)

    # Save to session state
    st.session_state.thinned_image = thinned_image
    st.session_state.thinning_metrics = metrics
    st.session_state.thinning_applied = True

    # Extract metrics
    total_pixels = metrics['total_pixels']
    ridge_pixels = metrics['ridge_pixels']
    ridge_percentage = metrics['ridge_percentage']
    quality_score = metrics['quality_score']

    # Success message
    st.markdown("""
        <div class="success-box">
        <p><strong>Thinning Complete!</strong></p>
        <p>Ridge skeleton ready for minutiae extraction. The skeletonization algorithm has
        successfully reduced ridge structures to one-pixel width while preserving connectivity
        and topology.</p>
        </div>
    """, unsafe_allow_html=True)

    # Display thinning comparison
    st.subheader("Thinning Results")

    # Create overlay if original image is available
    if 'original_image' in st.session_state:
        overlay_image = create_skeleton_overlay(
            st.session_state.original_image,
            thinned_image
        )
    else:
        # Use binary image for overlay
        overlay_image = create_skeleton_overlay(binary_image, thinned_image)

    # Create triple comparison
    fig_comparison, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(binary_image, cmap='gray')
    axes[0].set_title('Binary Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(thinned_image, cmap='gray')
    axes[1].set_title('Thinned Skeleton', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(overlay_image)
    axes[2].set_title('Skeleton Overlay (Red)', fontsize=14, fontweight='bold')
    axes[2].axis('off')

    plt.tight_layout()
    st.pyplot(fig_comparison)

    # Download button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.download_button(
            label="Download Thinning Comparison",
            data=fig_to_bytes(fig_comparison),
            file_name="thinning_result.png",
            mime="image/png",
            use_container_width=True
        )

    # Quality metrics
    st.subheader("Thinning Metrics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Pixels</div>
                <div class="metric-value">{total_pixels:,}</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Ridge Pixels</div>
                <div class="metric-value">{ridge_pixels:,}</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Ridge Percentage</div>
                <div class="metric-value">{ridge_percentage:.2f}%</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Quality Score</div>
                <div class="metric-value">{quality_score:.1f}</div>
            </div>
        """, unsafe_allow_html=True)

    # Zoom comparison
    st.subheader("Detailed Zoom Comparison")

    # Select a region for zooming (center region)
    h, w = binary_image.shape
    center_y, center_x = h // 2, w // 2
    zoom_size = 100  # 100x100 pixel crop

    y_start = max(0, center_y - zoom_size // 2)
    y_end = min(h, center_y + zoom_size // 2)
    x_start = max(0, center_x - zoom_size // 2)
    x_end = min(w, center_x + zoom_size // 2)

    binary_crop = binary_image[y_start:y_end, x_start:x_end]
    thinned_crop = thinned_image[y_start:y_end, x_start:x_end]

    fig_zoom, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(binary_crop, cmap='gray', interpolation='nearest')
    axes[0].set_title('Binary (Zoomed)', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(thinned_crop, cmap='gray', interpolation='nearest')
    axes[1].set_title('Skeleton (Zoomed)', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    plt.tight_layout()
    st.pyplot(fig_zoom)

    # Detailed statistics
    st.subheader("Detailed Statistical Analysis")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Before Thinning (Binary Image):**")
        binary_ridge_pixels = np.sum(binary_image == 0)
        binary_ridge_pct = (binary_ridge_pixels / total_pixels) * 100
        st.write(f"Black Pixels (Ridges): {binary_ridge_pixels:,}")
        st.write(f"Ridge Percentage: {binary_ridge_pct:.2f}%")
        st.write(f"Average Ridge Width: ~{binary_ridge_pct / ridge_percentage:.1f} pixels")
        st.write(f"Image Size: {binary_image.shape[0]} × {binary_image.shape[1]}")

    with col2:
        st.markdown("**After Thinning (Skeleton):**")
        st.write(f"Ridge Pixels (White): {ridge_pixels:,}")
        st.write(f"Ridge Percentage: {ridge_percentage:.2f}%")
        st.write(f"Ridge Width: 1 pixel (skeletonized)")
        st.write(f"Quality Score: {quality_score:.1f}/100")
        st.write(f"Reduction Factor: {binary_ridge_pct / ridge_percentage:.1f}x")

    # Quality interpretation
    st.markdown("---")
    if quality_score >= 100:
        st.success("Excellent skeleton quality - ridge percentage in optimal range (5-15%)")
    elif quality_score > 75:
        st.info("Good skeleton quality - acceptable ridge density")
    elif quality_score > 50:
        st.warning("Fair skeleton quality - ridge density outside ideal range")
    else:
        st.error("Poor skeleton quality - check binarization step or consider preprocessing")

    # Algorithm explanation
    st.subheader("Skeletonization Algorithm")

    st.markdown("""
        <div class="info-box">
        <h4>How Skeletonization Works:</h4>
        <p><strong>Objective:</strong> Reduce ridge width to single pixels while preserving
        connectivity and topology.</p>

        <p><strong>Algorithm (Zhang-Suen Method):</strong></p>
        <ol>
            <li>Iterate over all ridge pixels in the binary image</li>
            <li>For each pixel, check if it can be removed without breaking connectivity</li>
            <li>Apply two sub-iterations to avoid removing both sides simultaneously:
                <ul>
                    <li>Sub-iteration 1: Remove pixels based on specific neighborhood conditions</li>
                    <li>Sub-iteration 2: Remove complementary pixels</li>
                </ul>
            </li>
            <li>Repeat until no more pixels can be removed (convergence)</li>
            <li>Result: One-pixel-wide skeleton preserving ridge structure</li>
        </ol>

        <p><strong>Connectivity Preservation:</strong></p>
        <p>The algorithm checks the 8-neighborhood of each pixel to ensure:</p>
        <ul>
            <li>Ridge connectivity is maintained (no breaks)</li>
            <li>Branching points (bifurcations) are preserved</li>
            <li>Endpoints are retained</li>
            <li>No spurious branches are created</li>
        </ul>

        <p><strong>Key Properties:</strong></p>
        <ul>
            <li><strong>Homotopy:</strong> Preserves topological structure (no holes created/removed)</li>
            <li><strong>Thinness:</strong> Reduces to minimal one-pixel width</li>
            <li><strong>Medial:</strong> Skeleton approximately centered along ridge axis</li>
            <li><strong>Isotropic:</strong> Works uniformly in all directions</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    # Parameter guidance
    st.subheader("Skeleton Quality Guide")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
            <div class="info-box">
            <h4>Ridge Percentage Interpretation</h4>
            <ul>
                <li><strong>Optimal (5-15%):</strong><br/>
                Good quality skeleton with proper ridge density<br/>
                Quality Score: 100<br/>
                Indicates well-defined ridge structure</li>
                <br/>
                <li><strong>Low (&lt;5%):</strong><br/>
                Too few ridge pixels - possible issues:<br/>
                - Poor quality input image<br/>
                - Over-aggressive binarization<br/>
                - Insufficient ridge content</li>
                <br/>
                <li><strong>High (&gt;15%):</strong><br/>
                Too many ridge pixels - possible issues:<br/>
                - Noisy binary image<br/>
                - Under-aggressive binarization<br/>
                - Spurious ridges or artifacts</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="info-box">
            <h4>Troubleshooting</h4>
            <ul>
                <li><strong>Broken Ridges:</strong><br/>
                - Caused by gaps in binary image<br/>
                - Fix: Improve binarization threshold<br/>
                - Consider morphological closing before thinning</li>
                <br/>
                <li><strong>Spurious Branches:</strong><br/>
                - Noise in binary image creates extra branches<br/>
                - Fix: Better enhancement/binarization<br/>
                - Post-processing to remove short spurs</li>
                <br/>
                <li><strong>Disconnected Regions:</strong><br/>
                - Poor quality binary image<br/>
                - Review Steps 5-6 (enhancement & binarization)<br/>
                - May need parameter adjustment</li>
                <br/>
                <li><strong>Low Ridge Density:</strong><br/>
                - Input image may have poor quality<br/>
                - Check original fingerprint quality<br/>
                - Verify all preprocessing steps</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)

    # Next steps
    st.markdown("---")
    st.subheader("Next Steps")
    st.markdown("""
        <div class="success-box">
        <p><strong>Ready for Minutiae Extraction</strong></p>
        <p>Your fingerprint ridges have been successfully thinned to one-pixel width. The skeleton
        preserves all important structural features while simplifying the representation.</p>

        <p><strong>You can now proceed to:</strong></p>
        <ul>
            <li><strong>Step 8: Minutiae Extraction</strong> - Detect ridge endings and bifurcations</li>
            <li><strong>Step 9: Minutiae Post-Processing</strong> - Filter false minutiae</li>
            <li><strong>Step 10: Minutiae Visualization</strong> - Display final feature points</li>
        </ul>

        <p><strong>Why Thinning Matters:</strong></p>
        <ul>
            <li>Simplifies minutiae detection: Ridge endings and bifurcations easier to identify</li>
            <li>Reduces computational cost: Fewer pixels to process</li>
            <li>Standardizes representation: One-pixel width regardless of original ridge thickness</li>
            <li>Enables crossing number: CN method requires one-pixel skeletons</li>
            <li>Preserves topology: All structural relationships maintained</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    # Additional information
    with st.expander("Understanding Ridge Skeletons"):
        st.markdown("""
        **Why Skeletonization is Essential:**

        Thick binary ridges contain redundant information. Skeletonization extracts the
        "essence" of ridge patterns while discarding unnecessary thickness:

        1. **Minutiae Detection:** Algorithms like Crossing Number work on one-pixel skeletons
        2. **Feature Localization:** Exact position of ridge endings/bifurcations
        3. **Consistent Representation:** Independent of finger pressure or image quality
        4. **Computational Efficiency:** Faster processing with fewer pixels

        **Types of Skeletons:**

        **Zhang-Suen (Our Implementation):**
        - Parallel thinning algorithm (processes multiple pixels simultaneously)
        - Fast and efficient
        - Preserves connectivity well
        - Widely used in fingerprint recognition

        **Alternative Methods:**
        - **Medial Axis Transform:** Mathematical skeleton based on distance transform
        - **Hilditch Algorithm:** Sequential thinning
        - **Morphological Thinning:** Iterative erosion with hit-or-miss transform

        **Skeleton Properties for Minutiae:**

        After skeletonization, minutiae can be detected using:
        - **Crossing Number (CN):** Count transitions in 8-neighborhood
          - CN = 1: Ridge ending (termination)
          - CN = 3: Ridge bifurcation (branch point)
          - CN = 2: Regular ridge point
          - CN = 4: Crossing (rare in fingerprints)

        **Quality Indicators:**

        Good skeleton should have:
        - Continuous ridge lines (no breaks)
        - Single-pixel width throughout
        - Clear endpoints and bifurcations
        - Minimal spurious branches
        - Ridge percentage: 5-15% of total pixels

        **Common Issues:**

        - **Broken ridges:** Gaps in binary image → connectivity lost
        - **Spurious spurs:** Noise creates false branches → need pruning
        - **Thick ridges:** Algorithm didn't converge → check input
        - **Disconnected:** Poor binarization → review previous steps
        """)

if __name__ == "__main__":
    main()
