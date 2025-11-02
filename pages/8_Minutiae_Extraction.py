"""
Page 8: Minutiae Extraction
Extract ridge endings and bifurcations using Crossing Number method
"""

import streamlit as st
import sys
import os
import numpy as np

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from image_processing import extract_minutiae, create_minutiae_overlay
from visualization import fig_to_bytes
import matplotlib.pyplot as plt

st.set_page_config(page_title="Minutiae Extraction", page_icon="🔴", layout="wide")

# Custom CSS with red theme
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
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(239, 68, 68, 0.3);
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
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.25);
        transition: transform 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(239, 68, 68, 0.35);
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
    st.markdown('<div class="step-header">Step 8: Minutiae Extraction</div>',
                unsafe_allow_html=True)

    st.markdown("""
        <div class="info-box">
        <h3>Purpose</h3>
        <p>Extract ridge endings and bifurcations using Crossing Number method. This step identifies
        the characteristic features (minutiae) that are used for fingerprint matching and recognition.
        These features are unique to each individual and form the basis of fingerprint identification.</p>

        <h4>What This Step Does:</h4>
        <ul>
            <li>Apply Crossing Number (CN) algorithm to skeleton</li>
            <li>Analyze 8-neighborhood of each ridge pixel</li>
            <li>Classify pixels based on local connectivity:
                <ul>
                    <li>CN = 1: Ridge ending (termination point)</li>
                    <li>CN = 3: Ridge bifurcation (branch point)</li>
                </ul>
            </li>
            <li>Extract (x, y) coordinates of each minutiae</li>
            <li>Store minutiae type and position</li>
            <li>Calculate quality metrics and density</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    # Check prerequisites
    if 'thinned_image' not in st.session_state:
        st.markdown("""
            <div class="warning-box">
            <h3>No Skeleton Image Available</h3>
            <p>Please complete previous steps first:</p>
            <ol>
                <li>Step 1: Upload and Preprocess</li>
                <li>Step 2: Normalization</li>
                <li>Step 3: Orientation Field</li>
                <li>Step 4: Ridge Frequency</li>
                <li>Step 5: Gabor Enhancement</li>
                <li>Step 6: Binarization</li>
                <li>Step 7: Ridge Thinning</li>
            </ol>
            </div>
        """, unsafe_allow_html=True)
        return

    thinned_image = st.session_state.thinned_image

    # Extract minutiae
    with st.spinner("Extracting minutiae using Crossing Number method..."):
        minutiae_list, metrics = extract_minutiae(thinned_image)

    # Save to session state
    st.session_state.minutiae_points = minutiae_list
    st.session_state.minutiae_metrics = metrics
    st.session_state.minutiae_extracted = True

    # Extract metrics
    total_endings = metrics['total_endings']
    total_bifurcations = metrics['total_bifurcations']
    total_minutiae = metrics['total_minutiae']
    quality_score = metrics['quality_score']

    # Success message
    st.markdown(f"""
        <div class="success-box">
        <p><strong>Minutiae Extraction Complete!</strong></p>
        <p>Found <strong>{total_endings} ridge endings</strong> and <strong>{total_bifurcations} bifurcations</strong>.
        Total of {total_minutiae} minutiae points extracted successfully.</p>
        <p>These features are now ready for fingerprint matching and recognition!</p>
        </div>
    """, unsafe_allow_html=True)

    # Display minutiae extraction results
    st.subheader("Minutiae Extraction Results")

    # Create overlays
    if 'original_image' in st.session_state:
        overlay_original = create_minutiae_overlay(
            st.session_state.original_image,
            minutiae_list,
            show_on_skeleton=False
        )
    else:
        overlay_original = create_minutiae_overlay(
            thinned_image,
            minutiae_list,
            show_on_skeleton=True,
            skeleton_img=thinned_image
        )

    overlay_skeleton = create_minutiae_overlay(
        thinned_image,
        minutiae_list,
        show_on_skeleton=True,
        skeleton_img=thinned_image
    )

    # Create triple comparison
    fig_comparison, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(thinned_image, cmap='gray')
    axes[0].set_title('Ridge Skeleton', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(overlay_skeleton)
    axes[1].set_title(f'Minutiae on Skeleton ({total_minutiae} points)',
                     fontsize=14, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(overlay_original)
    axes[2].set_title('Minutiae on Original', fontsize=14, fontweight='bold')
    axes[2].axis('off')

    plt.tight_layout()
    st.pyplot(fig_comparison)

    # Legend
    st.markdown("""
        **Legend:**
        - 🔴 **Red Circles** = Ridge Endings (terminations)
        - 🔵 **Blue Squares** = Ridge Bifurcations (branch points)
    """)

    # Download button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.download_button(
            label="Download Minutiae Visualization",
            data=fig_to_bytes(fig_comparison),
            file_name="minutiae_extraction.png",
            mime="image/png",
            use_container_width=True
        )

    # Quality metrics
    st.subheader("Minutiae Metrics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Ridge Endings</div>
                <div class="metric-value">{total_endings}</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Bifurcations</div>
                <div class="metric-value">{total_bifurcations}</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Minutiae</div>
                <div class="metric-value">{total_minutiae}</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Quality Score</div>
                <div class="metric-value">{quality_score:.1f}</div>
            </div>
        """, unsafe_allow_html=True)

    # Zoomed detail view
    st.subheader("Zoomed Detail View")

    # Select a region with minutiae for zooming
    h, w = thinned_image.shape

    # Find a region with minutiae
    if len(minutiae_list) > 0:
        # Use the first minutia as center
        center_x = minutiae_list[0]['x']
        center_y = minutiae_list[0]['y']
    else:
        # Default to image center
        center_x, center_y = w // 2, h // 2

    zoom_size = 100  # 100x100 pixel crop

    y_start = max(0, center_y - zoom_size // 2)
    y_end = min(h, center_y + zoom_size // 2)
    x_start = max(0, center_x - zoom_size // 2)
    x_end = min(w, center_x + zoom_size // 2)

    skeleton_crop = thinned_image[y_start:y_end, x_start:x_end]
    overlay_crop = overlay_skeleton[y_start:y_end, x_start:x_end]

    fig_zoom, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(skeleton_crop, cmap='gray', interpolation='nearest')
    axes[0].set_title('Skeleton (Zoomed)', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(overlay_crop, interpolation='nearest')
    axes[1].set_title('Minutiae Detail (Zoomed)', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    plt.tight_layout()
    st.pyplot(fig_zoom)

    # Detailed statistics
    st.subheader("Detailed Minutiae Analysis")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Minutiae Distribution:**")
        st.write(f"Ridge Endings: {total_endings} ({(total_endings/total_minutiae*100):.1f}%)")
        st.write(f"Bifurcations: {total_bifurcations} ({(total_bifurcations/total_minutiae*100):.1f}%)")
        st.write(f"Total Minutiae: {total_minutiae}")
        st.write(f"Minutiae Density: {metrics['minutiae_density']:.2f} per 100k pixels")
        st.write(f"Image Size: {thinned_image.shape[0]} × {thinned_image.shape[1]}")

    with col2:
        st.markdown("**Quality Assessment:**")
        st.write(f"Quality Score: {quality_score:.1f}/100")

        if quality_score >= 100:
            quality_level = "Excellent"
            quality_desc = "Optimal minutiae density"
        elif quality_score > 75:
            quality_level = "Good"
            quality_desc = "Acceptable minutiae count"
        elif quality_score > 50:
            quality_level = "Fair"
            quality_desc = "Suboptimal minutiae density"
        else:
            quality_level = "Poor"
            quality_desc = "Insufficient minutiae quality"

        st.write(f"Quality Level: {quality_level}")
        st.write(f"Assessment: {quality_desc}")
        st.write(f"Endings/Bifurcations Ratio: {total_endings/max(1, total_bifurcations):.2f}")

    # Quality interpretation
    st.markdown("---")
    if quality_score >= 100:
        st.success("Excellent minutiae extraction - optimal density and distribution")
    elif quality_score > 75:
        st.info("Good minutiae extraction - acceptable feature count")
    elif quality_score > 50:
        st.warning("Fair minutiae extraction - consider improving preprocessing steps")
    else:
        st.error("Poor minutiae extraction - review all previous processing steps")

    # Algorithm explanation
    st.subheader("Crossing Number Method")

    st.markdown("""
        <div class="info-box">
        <h4>How the Crossing Number (CN) Algorithm Works:</h4>

        <p><strong>Step 1: For each ridge pixel (white) in the skeleton</strong></p>
        <p>Extract the 8-neighborhood in circular order:</p>
        <p>P = [N, NE, E, SE, S, SW, W, NW]</p>
        <pre>
        NW   N   NE
         ↖  ↑  ↗
        W ← • → E
         ↙  ↓  ↘
        SW   S   SE
        </pre>

        <p><strong>Step 2: Calculate Crossing Number</strong></p>
        <p>CN = 0.5 × Σ|P(i+1) - P(i)| for i = 0 to 7</p>
        <p>Count transitions between consecutive neighbors (wrapping around)</p>

        <p><strong>Step 3: Classify based on CN value</strong></p>
        <ul>
            <li><strong>CN = 1:</strong> Ridge ending (termination)
                <pre>
                0  0  0
                0  •  •
                0  0  0
                </pre>
            </li>
            <li><strong>CN = 2:</strong> Regular ridge point (continuation)
                <pre>
                0  •  0
                0  •  0
                0  •  0
                </pre>
            </li>
            <li><strong>CN = 3:</strong> Ridge bifurcation (branch point)
                <pre>
                •  0  •
                0  •  0
                0  •  0
                </pre>
            </li>
            <li><strong>CN = 4:</strong> Crossing (rare in fingerprints)
                <pre>
                0  •  0
                •  •  •
                0  •  0
                </pre>
            </li>
        </ul>

        <p><strong>Why This Works:</strong></p>
        <ul>
            <li>Simple and fast: O(n) where n = number of ridge pixels</li>
            <li>Topology-based: relies on local connectivity patterns</li>
            <li>Robust: works on various skeleton qualities</li>
            <li>Standard: widely used in fingerprint recognition systems</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    # Troubleshooting guide
    st.subheader("Minutiae Quality Guide")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
            <div class="info-box">
            <h4>Expected Minutiae Counts</h4>
            <ul>
                <li><strong>Typical Fingerprint:</strong><br/>
                40-100 total minutiae<br/>
                Depends on image size and quality</li>
                <br/>
                <li><strong>Too Few (&lt;30):</strong><br/>
                Possible causes:<br/>
                - Poor skeleton quality<br/>
                - Over-aggressive thinning<br/>
                - Low image quality<br/>
                - Small fingerprint area</li>
                <br/>
                <li><strong>Too Many (&gt;150):</strong><br/>
                Possible causes:<br/>
                - Noisy skeleton<br/>
                - Spurious branches<br/>
                - Under-aggressive thinning<br/>
                - Need post-processing filtering</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="info-box">
            <h4>Troubleshooting</h4>
            <ul>
                <li><strong>Many False Minutiae:</strong><br/>
                - Apply morphological cleaning (Step 6)<br/>
                - Improve binarization quality<br/>
                - Remove spurious branches<br/>
                - Filter minutiae near borders</li>
                <br/>
                <li><strong>Missing Real Minutiae:</strong><br/>
                - Check skeleton connectivity<br/>
                - Review thinning quality (Step 7)<br/>
                - Verify binarization threshold<br/>
                - Improve enhancement (Step 5)</li>
                <br/>
                <li><strong>Unbalanced Ratio:</strong><br/>
                - Normal: endings ≈ 2× bifurcations<br/>
                - If very different: check skeleton quality<br/>
                - May indicate preprocessing issues</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)

    # Sample minutiae data
    if st.checkbox("Show Minutiae Data Table (first 20)", value=False):
        st.subheader("Minutiae Coordinates")

        import pandas as pd

        # Convert to DataFrame for display
        df_data = []
        for i, m in enumerate(minutiae_list[:20]):
            df_data.append({
                'Index': i + 1,
                'X': m['x'],
                'Y': m['y'],
                'Type': m['type'].capitalize(),
                'CN': m['cn']
            })

        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)

        if len(minutiae_list) > 20:
            st.info(f"Showing first 20 of {len(minutiae_list)} minutiae points")

    # Next steps
    st.markdown("---")
    st.subheader("Project Complete!")
    st.markdown(f"""
        <div class="success-box">
        <p><strong>Fingerprint Processing Pipeline Finished</strong></p>
        <p>You have successfully completed all steps of the fingerprint recognition pipeline:</p>

        <ol>
            <li>✓ Image Upload and Preprocessing</li>
            <li>✓ Normalization (CLAHE)</li>
            <li>✓ Orientation Field Estimation</li>
            <li>✓ Ridge Frequency Estimation</li>
            <li>✓ Gabor Enhancement</li>
            <li>✓ Binarization (Otsu's Method)</li>
            <li>✓ Ridge Thinning (Skeletonization)</li>
            <li>✓ Minutiae Extraction (Crossing Number)</li>
        </ol>

        <p><strong>Your Results:</strong></p>
        <ul>
            <li>{total_minutiae} minutiae points extracted</li>
            <li>{total_endings} ridge endings (terminations)</li>
            <li>{total_bifurcations} ridge bifurcations (branch points)</li>
            <li>Quality Score: {quality_score:.1f}/100</li>
        </ul>

        <p><strong>Next Steps for Fingerprint Recognition:</strong></p>
        <ul>
            <li><strong>Minutiae Post-Processing:</strong> Filter false minutiae, remove border points</li>
            <li><strong>Feature Vector Creation:</strong> Encode minutiae positions and orientations</li>
            <li><strong>Fingerprint Matching:</strong> Compare minutiae sets between fingerprints</li>
            <li><strong>Database Storage:</strong> Store minutiae templates for recognition</li>
            <li><strong>Performance Analysis:</strong> Calculate FAR, FRR, and accuracy metrics</li>
        </ul>

        <p><strong>Applications:</strong></p>
        <ul>
            <li>Biometric authentication systems</li>
            <li>Law enforcement (AFIS - Automated Fingerprint Identification System)</li>
            <li>Border control and immigration</li>
            <li>Mobile device security</li>
            <li>Access control systems</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    # Additional information
    with st.expander("Understanding Minutiae in Fingerprint Recognition"):
        st.markdown("""
        **Why Minutiae are Important:**

        Minutiae are the foundation of fingerprint recognition because:
        1. **Uniqueness:** Each person has a unique minutiae pattern
        2. **Permanence:** Minutiae remain stable throughout life
        3. **Distinctiveness:** 40-80 minutiae provide sufficient discrimination
        4. **Efficiency:** Small template size (few KB) compared to full image

        **Historical Context:**

        The use of minutiae for identification dates back to:
        - **1684:** Nehemiah Grew first described ridge patterns
        - **1823:** Jan Evangelista Purkyně classified fingerprint patterns
        - **1892:** Sir Francis Galton established minutiae-based identification
        - **1899:** Edward Henry developed the Henry Classification System
        - **Modern:** Automated fingerprint recognition (AFIS) since 1960s

        **Types of Minutiae:**

        **Core Minutiae (Most Common):**
        - **Ridge Ending:** Where a ridge terminates abruptly
        - **Ridge Bifurcation:** Where a ridge splits into two branches

        **Derived Minutiae (Combinations of Core Types):**
        - **Ridge Dot:** Very short ridge (isolated point)
        - **Island:** Short ridge with two endings
        - **Spur:** Short ridge branching off from longer ridge
        - **Crossover:** Two ridges crossing (rare in good quality prints)

        **Minutiae Matching:**

        Matching involves:
        1. **Alignment:** Rotate/translate minutiae sets to align
        2. **Pairing:** Find corresponding minutiae between prints
        3. **Scoring:** Calculate similarity score
        4. **Decision:** Accept/reject based on threshold

        **Match Score Factors:**
        - Number of matched minutiae pairs
        - Spatial distribution of matches
        - Consistency of relative positions
        - Orientation differences
        - Ridge count between minutiae

        **Performance Metrics:**

        - **FAR (False Accept Rate):** % of impostor matches accepted
        - **FRR (False Reject Rate):** % of genuine matches rejected
        - **EER (Equal Error Rate):** Point where FAR = FRR
        - **ROC Curve:** Trade-off between FAR and FRR

        **Practical Considerations:**

        - **Minimum Minutiae:** ~12-15 for reliable matching
        - **Template Size:** Typically 500-1000 bytes
        - **Match Time:** <1 second for 1:1 verification
        - **Database:** Millions of prints in law enforcement databases

        **Standards:**

        - **ISO/IEC 19794-2:** Minutiae data format standard
        - **ANSI/NIST-ITL:** Fingerprint data interchange format
        - **FBI CJIS:** Criminal Justice Information Services standards
        """)

if __name__ == "__main__":
    main()
