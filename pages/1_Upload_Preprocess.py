"""
Page 1: Image Upload and Preprocessing
"""

import streamlit as st
import sys
import os

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from image_processing import load_image_from_upload, calculate_image_statistics
from visualization import create_single_image_display, fig_to_bytes

st.set_page_config(page_title="Upload & Preprocessing", page_icon="", layout="wide")

# Custom CSS with MUCH BETTER CONTRAST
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
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(102, 126, 234, 0.3);
    }
    
    .info-box {
        background: linear-gradient(135deg, #e0e7ff 0%, #cffafe 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 6px solid #3b82f6;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.15);
    }
    
    .info-box h3 {
        color: #1e3a8a;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    
    .info-box h4 {
        color: #1e40af;
        font-weight: 600;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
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
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.25);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.35);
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
    st.markdown('<div class="step-header">📤 Step 1: Image Upload & Preprocessing</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
        <h3>Purpose</h3>
        <p>Upload your fingerprint image and perform initial quality assessment. This step loads 
        the image, converts it to grayscale format, and calculates basic statistical properties 
        needed for subsequent enhancement steps.</p>
        
        <h4>What This Step Does:</h4>
        <ul>
            <li>Load and validate fingerprint image files from your device</li>
            <li>Convert to grayscale format for optimal processing</li>
            <li>Calculate comprehensive image statistics (mean, std, variance, range)</li>
            <li>Display image dimensions and data type information</li>
            <li>Perform initial quality assessment (contrast, dynamic range)</li>
            <li>Prepare data for subsequent enhancement steps</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # File Upload Section
    st.subheader("Upload Fingerprint Image")
    
    uploaded_file = st.file_uploader(
        "Choose a fingerprint image file",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        help="Upload a fingerprint image in supported formats (PNG, JPG, BMP, TIFF)"
    )
    
    if uploaded_file is not None:
        # Load image
        with st.spinner("Loading and processing image..."):
            original_image = load_image_from_upload(uploaded_file)
        
        if original_image is None:
            st.error("Error loading image. Please upload a valid image file.")
            return
        
        # Save to session state
        st.session_state.original_image = original_image
        st.session_state.image_uploaded = True
        
        # Success message
        st.markdown("""
            <div class="success-box">
            <p><strong>Image Loaded Successfully!</strong> Your fingerprint image has been processed and 
            is ready for enhancement. The image has been converted to grayscale format for optimal processing.</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Display image
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(original_image, caption=f'Uploaded: {uploaded_file.name}', 
                    use_container_width=True, clamp=True)
        
        # Calculate and display statistics
        stats = calculate_image_statistics(original_image)
        
        st.subheader("Image Properties")
        
        # Metrics row with better styling
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Dimensions</div>
                    <div class="metric-value">{stats['shape'][1]}×{stats['shape'][0]}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Mean Intensity</div>
                    <div class="metric-value">{stats['mean']:.1f}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Std Deviation</div>
                    <div class="metric-value">{stats['std']:.1f}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Pixel Range</div>
                    <div class="metric-value">[{stats['min']}-{stats['max']}]</div>
                </div>
            """, unsafe_allow_html=True)
        
        # Detailed statistics
        st.subheader("Detailed Statistics")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Basic Properties:**")
            st.write(f"• **File Name:** {uploaded_file.name}")
            st.write(f"• **Image Size:** {stats['shape'][1]} × {stats['shape'][0]} pixels")
            st.write(f"• **Total Pixels:** {stats['shape'][0] * stats['shape'][1]:,}")
            st.write(f"• **Data Type:** {original_image.dtype}")
            st.write(f"• **File Size:** {uploaded_file.size / 1024:.1f} KB")
        
        with col2:
            st.markdown("**Statistical Analysis:**")
            st.write(f"• **Mean Intensity:** {stats['mean']:.2f}")
            st.write(f"• **Standard Deviation:** {stats['std']:.2f}")
            st.write(f"• **Variance:** {stats['variance']:.2f}")
            st.write(f"• **Min Value:** {stats['min']}")
            st.write(f"• **Max Value:** {stats['max']}")
        
        # Quality Assessment
        st.subheader("Initial Quality Assessment")
        
        # Assess image quality
        contrast_ratio = stats['std'] / stats['mean'] if stats['mean'] > 0 else 0
        dynamic_range = stats['max'] - stats['min']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Contrast Ratio", f"{contrast_ratio:.3f}")
            if contrast_ratio > 0.3:
                st.success("Good contrast - suitable for enhancement")
            elif contrast_ratio > 0.2:
                st.info("Moderate contrast - acceptable quality")
            else:
                st.warning("Low contrast - may need aggressive enhancement")
        
        with col2:
            st.metric("Dynamic Range", f"{dynamic_range}")
            if dynamic_range > 200:
                st.success("Full range - excellent intensity distribution")
            elif dynamic_range > 150:
                st.info("Good range - acceptable distribution")
            else:
                st.warning("Limited range - may affect enhancement quality")
        
        with col3:
            st.metric("Resolution Assessment", "Score")
            total_pixels = stats['shape'][0] * stats['shape'][1]
            if total_pixels > 100000:
                st.success("High resolution - optimal for processing")
            elif total_pixels > 50000:
                st.info("Standard resolution - acceptable")
            else:
                st.warning("Low resolution - may limit enhancement quality")
        
        # Download section
        st.subheader("Download Options")
        
        # Create downloadable plot
        fig = create_single_image_display(original_image, f"Original: {uploaded_file.name}")
        
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            st.download_button(
                label="Download Image Analysis",
                data=fig_to_bytes(fig),
                file_name=f"original_analysis_{uploaded_file.name.split('.')[0]}.png",
                mime="image/png",
                use_container_width=True
            )
        
        # Next steps
        st.markdown("---")
        st.subheader("Next Steps")
        st.markdown("""
            <div class="success-box">
            <p><strong>Ready for Enhancement!</strong></p>
            <p>Your image has been successfully loaded and analyzed. You can now proceed to:</p>
            <ul>
                <li><strong>Step 2:</strong> Normalization - Apply Adaptive Histogram Equalization</li>
                <li><strong>Step 3:</strong> Orientation Field - Estimate ridge directions</li>
            </ul>
            <p><strong>Tip:</strong> Your image is automatically saved and will be available 
            in all subsequent processing steps.</p>
            </div>
        """, unsafe_allow_html=True)
    
    else:
        # Instructions when no image is uploaded
        st.markdown("""
            <div class="info-box">
            <h3>Getting Started</h3>
            <p>To begin the fingerprint enhancement process:</p>
            <ol>
                <li><strong>Upload Image:</strong> Use the file uploader above to select your fingerprint image</li>
                <li><strong>Review Statistics:</strong> Examine the image properties and quality metrics</li>
                <li><strong>Proceed:</strong> Move to the next step for normalization</li>
            </ol>
            
            <h4>Supported Formats:</h4>
            <p>PNG, JPG, JPEG, BMP, TIFF</p>
            
            <h4>Tips for Best Results:</h4>
            <ul>
                <li>Use high-resolution images (>200×200 pixels recommended)</li>
                <li>Ensure good contrast between ridges and valleys</li>
                <li>Avoid heavily compressed or noisy images</li>
                <li>Grayscale images work best (color images will be converted)</li>
                <li>Center the fingerprint in the image frame</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()