"""
Fingerprint Enhancement System - Interactive GUI
A professional Streamlit application for fingerprint image processing

Features:
- Image upload and preprocessing
- Adaptive Histogram Equalization (AHE) normalization
- Orientation field estimation with gradient-based methods
- Interactive parameter controls
- Step-by-step visualization
- Download processed results

Author: Fingerprint Enhancement Project
"""

import streamlit as st
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import io
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Fingerprint Enhancement System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 3px solid #1E88E5;
        margin-bottom: 2rem;
    }
    .step-header {
        font-size: 1.8rem;
        color: #43A047;
        padding: 1rem 0;
        border-left: 5px solid #43A047;
        padding-left: 1rem;
        margin: 1.5rem 0;
    }
    .info-box {
        background-color: #E3F2FD;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #E8F5E9;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #4CAF50;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #F5F5F5;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# ==================== CORE FUNCTIONS ====================

def normalize_image(img, target_mean=100, target_variance=100, 
                   clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Adaptive Histogram Equalization (AHE) based normalization for fingerprint images.
    
    Parameters:
    -----------
    img : numpy.ndarray
        Input grayscale image (fingerprint)
    target_mean : float
        Target mean value for normalized image
    target_variance : float
        Target variance for normalized image
    clip_limit : float
        Contrast limiting parameter for CLAHE
    tile_grid_size : tuple
        Size of the neighborhood area for CLAHE
    
    Returns:
    --------
    numpy.ndarray
        Normalized image with improved ridge-valley contrast
    """
    img_float = img.astype(np.float64)
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    img_clahe = clahe.apply(img.astype(np.uint8))
    img_clahe = img_clahe.astype(np.float64)
    
    # Calculate statistics
    current_mean = np.mean(img_clahe)
    current_std = np.std(img_clahe)
    
    # Normalize to target mean and variance
    if current_std > 0:
        normalized = (img_clahe - current_mean) / current_std
        target_std = np.sqrt(target_variance)
        normalized = normalized * target_std + target_mean
    else:
        normalized = np.full_like(img_clahe, target_mean)
    
    # Clip and convert
    normalized = np.clip(normalized, 0, 255)
    return normalized.astype(np.uint8)


def estimate_orientation_field(img, block_size=16):
    """
    Estimate the orientation field of fingerprint ridges using gradient-based methods.
    
    Parameters:
    -----------
    img : numpy.ndarray
        Normalized grayscale fingerprint image
    block_size : int
        Size of each block for orientation estimation
    
    Returns:
    --------
    numpy.ndarray
        2D array containing orientation angles in radians for each block
    """
    img_float = img.astype(np.float64)
    
    # Apply Sobel operators
    Gx = cv2.Sobel(img_float, cv2.CV_64F, 1, 0, ksize=3)
    Gy = cv2.Sobel(img_float, cv2.CV_64F, 0, 1, ksize=3)
    
    # Get dimensions
    height, width = img.shape
    blocks_h = height // block_size
    blocks_w = width // block_size
    
    # Initialize orientation field
    orientation_field = np.zeros((blocks_h, blocks_w), dtype=np.float64)
    
    # Process each block
    for i in range(blocks_h):
        for j in range(blocks_w):
            y_start = i * block_size
            y_end = y_start + block_size
            x_start = j * block_size
            x_end = x_start + block_size
            
            gx_block = Gx[y_start:y_end, x_start:x_end]
            gy_block = Gy[y_start:y_end, x_start:x_end]
            
            # Calculate orientation parameters
            Vx = 2 * np.sum(gx_block * gy_block)
            Vy = np.sum(gx_block**2 - gy_block**2)
            
            if Vx != 0 or Vy != 0:
                orientation_field[i, j] = 0.5 * np.arctan2(Vx, Vy)
            else:
                orientation_field[i, j] = 0.0
    
    # Apply Gaussian smoothing
    orientation_field_smoothed = gaussian_filter(orientation_field, sigma=1.0, mode='constant')
    
    return orientation_field_smoothed


def create_comparison_plot(original, processed, title1="Original", title2="Processed"):
    """Create a side-by-side comparison plot"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original image
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title(title1, fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Add statistics
    mean_val = np.mean(original)
    std_val = np.std(original)
    axes[0].text(0.02, 0.98, f'μ={mean_val:.1f}\nσ={std_val:.1f}', 
                transform=axes[0].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=10)
    
    # Processed image
    axes[1].imshow(processed, cmap='gray')
    axes[1].set_title(title2, fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Add statistics
    mean_val = np.mean(processed)
    std_val = np.std(processed)
    axes[1].text(0.02, 0.98, f'μ={mean_val:.1f}\nσ={std_val:.1f}', 
                transform=axes[1].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=10)
    
    plt.tight_layout()
    return fig


def create_histogram_comparison(original, processed):
    """Create histogram comparison plot"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Original histogram
    axes[0].hist(original.flatten(), bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0].set_title('Original Histogram', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Pixel Intensity')
    axes[0].set_ylabel('Frequency')
    axes[0].grid(True, alpha=0.3)
    
    orig_mean = np.mean(original)
    orig_std = np.std(original)
    axes[0].axvline(orig_mean, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {orig_mean:.1f}')
    axes[0].legend()
    
    # Processed histogram
    axes[1].hist(processed.flatten(), bins=50, alpha=0.7, color='green', edgecolor='black')
    axes[1].set_title('Normalized Histogram', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Pixel Intensity')
    axes[1].set_ylabel('Frequency')
    axes[1].grid(True, alpha=0.3)
    
    proc_mean = np.mean(processed)
    proc_std = np.std(processed)
    axes[1].axvline(proc_mean, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {proc_mean:.1f}')
    axes[1].legend()
    
    plt.tight_layout()
    return fig


def create_orientation_visualization(original_img, orientation_field, block_size):
    """Create orientation field visualization"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original image
    axes[0].imshow(original_img, cmap='gray')
    axes[0].set_title('Normalized Fingerprint', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Orientation field
    im = axes[1].imshow(orientation_field, cmap='hsv', interpolation='bilinear')
    axes[1].set_title(f'Orientation Field\n(Block Size: {block_size}×{block_size})', 
                     fontsize=14, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=axes[1], shrink=0.8)
    cbar.set_label('Orientation Angle (radians)', rotation=270, labelpad=15)
    
    # Add statistics
    min_angle = np.min(orientation_field)
    max_angle = np.max(orientation_field)
    mean_angle = np.mean(orientation_field)
    axes[1].text(0.02, 0.98, 
                f'Range: [{min_angle:.2f}, {max_angle:.2f}]\nMean: {mean_angle:.2f} rad', 
                transform=axes[1].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=9)
    
    plt.tight_layout()
    return fig


def fig_to_bytes(fig):
    """Convert matplotlib figure to bytes for download"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return buf.getvalue()


# ==================== MAIN APPLICATION ====================

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Fingerprint Enhancement System</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
        <b>📋 Project Overview:</b> This system implements advanced fingerprint image enhancement 
        using Adaptive Histogram Equalization (AHE) and gradient-based orientation field estimation. 
        Upload your fingerprint image and see the step-by-step enhancement process.
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for controls
    with st.sidebar:
        st.header("🎛️ Control Panel")
        
        st.subheader("📤 Image Upload")
        uploaded_file = st.file_uploader(
            "Choose a fingerprint image", 
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            help="Upload a grayscale fingerprint image"
        )
        
        st.markdown("---")
        
        st.subheader("⚙️ Step 1: Normalization Parameters")
        target_mean = st.slider("Target Mean", 50, 150, 100, 5, 
                               help="Target mean intensity value")
        target_variance = st.slider("Target Variance", 50, 200, 100, 10,
                                   help="Target variance for contrast")
        clip_limit = st.slider("CLAHE Clip Limit", 1.0, 4.0, 2.0, 0.1,
                              help="Contrast limiting (lower = more aggressive)")
        
        st.markdown("---")
        
        st.subheader("⚙️ Step 2: Orientation Parameters")
        block_size = st.selectbox("Block Size", [8, 12, 16, 20, 24, 32], index=2,
                                 help="Size of blocks for orientation estimation")
        
        st.markdown("---")
        
        st.subheader("📊 Display Options")
        show_histograms = st.checkbox("Show Histograms", value=True)
        show_statistics = st.checkbox("Show Detailed Statistics", value=True)
    
    # Main content
    if uploaded_file is not None:
        # Load image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        original_image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        
        if original_image is None:
            st.error("❌ Error loading image. Please upload a valid image file.")
            return
        
        # Display original image
        st.markdown('<h2 class="step-header">📸 Original Fingerprint Image</h2>', 
                   unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(original_image, caption='Original Fingerprint', 
                    use_container_width=True, clamp=True)
        
        if show_statistics:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Image Size", f"{original_image.shape[1]}×{original_image.shape[0]}")
                st.markdown('</div>', unsafe_allow_html=True)
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Mean Intensity", f"{np.mean(original_image):.1f}")
                st.markdown('</div>', unsafe_allow_html=True)
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Std Deviation", f"{np.std(original_image):.1f}")
                st.markdown('</div>', unsafe_allow_html=True)
            with col4:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Pixel Range", f"[{original_image.min()}-{original_image.max()}]")
                st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Step 1: Normalization
        st.markdown('<h2 class="step-header">🔧 Step 1: Image Normalization (AHE)</h2>', 
                   unsafe_allow_html=True)
        
        with st.spinner("🔄 Applying Adaptive Histogram Equalization..."):
            normalized_image = normalize_image(
                original_image, 
                target_mean=target_mean,
                target_variance=target_variance,
                clip_limit=clip_limit,
                tile_grid_size=(8, 8)
            )
        
        st.markdown("""
            <div class="success-box">
            ✅ <b>Normalization Complete!</b> The image has been enhanced using Adaptive Histogram 
            Equalization (CLAHE) to improve ridge-valley contrast and create a uniform histogram distribution.
            </div>
        """, unsafe_allow_html=True)
        
        # Display comparison
        fig_comparison = create_comparison_plot(
            original_image, normalized_image,
            "Original Image", "Normalized Image"
        )
        st.pyplot(fig_comparison)
        
        # Download button for comparison
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            st.download_button(
                label="📥 Download Comparison",
                data=fig_to_bytes(fig_comparison),
                file_name="normalization_comparison.png",
                mime="image/png"
            )
        
        if show_histograms:
            st.subheader("📊 Histogram Analysis")
            fig_hist = create_histogram_comparison(original_image, normalized_image)
            st.pyplot(fig_hist)
        
        if show_statistics:
            st.subheader("📈 Normalization Statistics")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Original Image:**")
                st.write(f"• Mean: {np.mean(original_image):.2f}")
                st.write(f"• Std Dev: {np.std(original_image):.2f}")
                st.write(f"• Variance: {np.var(original_image):.2f}")
                st.write(f"• Range: [{original_image.min()}, {original_image.max()}]")
            
            with col2:
                st.markdown("**Normalized Image:**")
                st.write(f"• Mean: {np.mean(normalized_image):.2f}")
                st.write(f"• Std Dev: {np.std(normalized_image):.2f}")
                st.write(f"• Variance: {np.var(normalized_image):.2f}")
                st.write(f"• Range: [{normalized_image.min()}, {normalized_image.max()}]")
            
            mean_error = abs(np.mean(normalized_image) - target_mean)
            var_error = abs(np.var(normalized_image) - target_variance)
            
            if mean_error < 5.0 and var_error < 50.0:
                st.success(f"✅ Normalization achieved successfully! (Mean error: {mean_error:.2f}, Variance error: {var_error:.2f})")
            else:
                st.info(f"ℹ️ Normalization completed with minor deviation (Mean error: {mean_error:.2f}, Variance error: {var_error:.2f})")
        
        st.markdown("---")
        
        # Step 2: Orientation Field
        st.markdown('<h2 class="step-header">🧭 Step 2: Orientation Field Estimation</h2>', 
                   unsafe_allow_html=True)
        
        with st.spinner("🔄 Estimating ridge orientation field..."):
            orientation_field = estimate_orientation_field(normalized_image, block_size=block_size)
        
        st.markdown("""
            <div class="success-box">
            ✅ <b>Orientation Field Computed!</b> The ridge orientation has been estimated using 
            gradient-based methods with Sobel operators. Each block shows the local ridge direction.
            </div>
        """, unsafe_allow_html=True)
        
        # Display orientation field
        fig_orientation = create_orientation_visualization(
            normalized_image, orientation_field, block_size
        )
        st.pyplot(fig_orientation)
        
        # Download button for orientation
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            st.download_button(
                label="📥 Download Orientation Field",
                data=fig_to_bytes(fig_orientation),
                file_name="orientation_field.png",
                mime="image/png"
            )
        
        if show_statistics:
            st.subheader("📈 Orientation Field Statistics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Field Size", f"{orientation_field.shape[1]}×{orientation_field.shape[0]}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Total Blocks", f"{orientation_field.shape[0] * orientation_field.shape[1]}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                angle_std = np.std(orientation_field)
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Angular Std", f"{np.degrees(angle_std):.1f}°")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col4:
                angle_range = np.max(orientation_field) - np.min(orientation_field)
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Angular Range", f"{np.degrees(angle_range):.1f}°")
                st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown("**Detailed Analysis:**")
            st.write(f"• Mean Angle: {np.mean(orientation_field):.3f} radians ({np.degrees(np.mean(orientation_field)):.1f}°)")
            st.write(f"• Angle Range: [{np.min(orientation_field):.3f}, {np.max(orientation_field):.3f}] radians")
            
            angle_std = np.std(orientation_field)
            if angle_std < 0.5:
                st.success("✅ Low variation - consistent ridge directions (good quality)")
            elif angle_std < 1.0:
                st.info("👍 Moderate variation - normal ridge pattern")
            else:
                st.warning("⚠️ High variation - complex or noisy ridge pattern")
        
        st.markdown("---")
        
        # Summary Section
        st.markdown('<h2 class="step-header">📋 Enhancement Summary</h2>', 
                   unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### ✅ Processing Complete")
            st.write("**Steps Completed:**")
            st.write("1. ✅ Image upload and preprocessing")
            st.write("2. ✅ Adaptive Histogram Equalization (AHE)")
            st.write("3. ✅ Orientation field estimation")
            
            st.markdown("**Next Steps:**")
            st.write("• Gabor filter bank creation")
            st.write("• Ridge enhancement using filters")
            st.write("• Binarization and thinning")
            st.write("• Minutiae extraction")
        
        with col2:
            st.markdown("### 🎯 Quality Metrics")
            
            # Calculate quality score
            norm_quality = 100 - min(abs(np.mean(normalized_image) - target_mean), 50)
            orientation_consistency = (1.0 - (np.std(orientation_field) / (np.pi/4))) * 100
            overall_quality = (norm_quality + orientation_consistency) / 2
            
            st.write(f"**Normalization Quality:** {norm_quality:.1f}%")
            st.write(f"**Orientation Consistency:** {max(0, orientation_consistency):.1f}%")
            st.write(f"**Overall Quality Score:** {max(0, overall_quality):.1f}%")
            
            if overall_quality > 80:
                st.success("🎉 Excellent enhancement quality!")
            elif overall_quality > 60:
                st.info("👍 Good enhancement quality")
            else:
                st.warning("⚠️ Consider adjusting parameters")
    
    else:
        # Instructions when no image is uploaded
        st.markdown("""
            <div class="info-box">
            <h3>👋 Welcome to the Fingerprint Enhancement System!</h3>
            <p>To get started:</p>
            <ol>
                <li>📤 Upload a fingerprint image using the sidebar</li>
                <li>⚙️ Adjust normalization and orientation parameters</li>
                <li>👁️ View the step-by-step enhancement process</li>
                <li>📥 Download the processed results</li>
            </ol>
            <p><b>Supported formats:</b> PNG, JPG, JPEG, BMP, TIFF</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Demo section
        st.markdown("### 🎓 About This Project")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📚 Techniques Implemented")
            st.markdown("""
            - **Adaptive Histogram Equalization (CLAHE)**
              - Improves ridge-valley contrast
              - Creates uniform histogram distribution
              - Reduces gray value variation
            
            - **Gradient-Based Orientation Estimation**
              - Uses Sobel operators for gradients
              - Block-wise processing
              - Gaussian smoothing for stability
            """)
        
        with col2:
            st.markdown("#### 🔬 Research Background")
            st.markdown("""
            This implementation is based on established fingerprint 
            enhancement methodologies from biometric research:
            
            - **Image Normalization:** Standardizes intensity values
            - **Orientation Field:** Identifies ridge flow direction
            - **Quality Assessment:** Evaluates enhancement effectiveness
            
            Perfect for forensics, biometric authentication, and 
            security applications.
            """)
        
        st.markdown("---")
        st.markdown("""
            <div style="text-align: center; color: #666; padding: 2rem;">
            <p>📖 <b>Upload an image to begin the enhancement process</b></p>
            </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()