"""
Fingerprint Enhancement System - Main Application
A professional multi-page Streamlit application for fingerprint image processing

Author: Fingerprint Enhancement Project
"""

import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Fingerprint Enhancement System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling with IMPROVED READABILITY
st.markdown("""
    <style>
    /* Import Google Fonts for better typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main header with gradient background */
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        color: #FFFFFF;
        text-align: center;
        padding: 2.5rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(102, 126, 234, 0.3);
    }
    
    /* Overview box - light background with dark text */
    .overview-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 2rem;
        border-radius: 15px;
        border-left: 6px solid #667eea;
        margin: 2rem 0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        color: #2d3748;
    }
    
    .overview-box h2 {
        color: #2d3748;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    
    .overview-box p {
        color: #4a5568;
        line-height: 1.6;
        font-size: 1.05rem;
    }
    
    /* Step cards with better contrast */
    .step-card {
        background: #ffffff;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        transition: all 0.3s ease;
    }
    
    .step-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.2);
        border-left-color: #764ba2;
    }
    
    .step-card h3 {
        color: #667eea;
        font-weight: 700;
        margin-bottom: 0.75rem;
        font-size: 1.25rem;
    }
    
    .step-card p {
        color: #4a5568;
        line-height: 1.5;
        margin: 0.5rem 0;
    }
    
    .step-card strong {
        color: #2d3748;
        font-weight: 600;
    }
    
    /* Tech highlight box */
    .tech-highlight {
        background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #f97316;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(249, 115, 22, 0.15);
    }
    
    .tech-highlight h4 {
        color: #9a3412;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    
    .tech-highlight ul {
        color: #7c2d12;
    }
    
    .tech-highlight li {
        color: #7c2d12;
        line-height: 1.6;
        margin: 0.5rem 0;
    }
    
    .tech-highlight strong {
        color: #9a3412;
        font-weight: 600;
    }
    
    /* Section headers */
    h2 {
        color: #2d3748;
        font-weight: 700;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #667eea;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.25);
        color: #ffffff;
    }
    
    .metric-card .metric-label {
        color: rgba(255, 255, 255, 0.9);
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .metric-card .metric-value {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin-top: 0.5rem;
    }
    
    /* Streamlit specific overrides */
    .stMarkdown {
        color: #2d3748;
    }
    
    /* Make sure all text is readable */
    p, li, span, div {
        color: #4a5568;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #f7fafc;
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(102, 126, 234, 0.4);
    }
    
    /* Instructions box */
    .instructions-box {
        background: #f0fdf4;
        border-left: 5px solid #22c55e;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(34, 197, 94, 0.1);
    }
    
    .instructions-box h3 {
        color: #166534;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    
    .instructions-box p, .instructions-box li {
        color: #15803d;
        line-height: 1.6;
    }
    
    .instructions-box strong {
        color: #166534;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

def main():
    # Header with improved gradient
    st.markdown('<div class="main-header">Fingerprint Enhancement System</div>', 
                unsafe_allow_html=True)
    
    # Overview section with better readability
    st.markdown("""
        <div class="overview-box">
        <h2>Complete Fingerprint Enhancement Pipeline</h2>
        <p>This system implements a comprehensive fingerprint image enhancement workflow using 
        advanced computer vision and image processing techniques. Each step builds upon the previous 
        one to create a complete biometric processing pipeline suitable for forensic analysis, 
        security systems, and biometric authentication.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Processing Steps Overview with better layout
    st.markdown("## Processing Steps Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="step-card">
            <h3>Step 1: Upload and Preprocessing</h3>
            <p><strong>Purpose:</strong> Image loading and initial quality assessment</p>
            <p><strong>Techniques:</strong> File handling, format conversion, basic statistics</p>
            <p><strong>Output:</strong> Loaded grayscale fingerprint image with quality metrics</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>Step 3: Orientation Field Estimation</h3>
            <p><strong>Purpose:</strong> Estimate ridge direction patterns using gradient analysis</p>
            <p><strong>Techniques:</strong> Sobel gradients, block-wise processing, Gaussian smoothing</p>
            <p><strong>Output:</strong> 2D orientation field array showing ridge flow directions</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>Step 5: Ridge Enhancement</h3>
            <p><strong>Purpose:</strong> Ridge structure improvement using aligned filters</p>
            <p><strong>Techniques:</strong> Gabor filter application, contrast enhancement</p>
            <p><strong>Output:</strong> Enhanced fingerprint with clearer ridge patterns</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>Step 7: Ridge Thinning</h3>
            <p><strong>Purpose:</strong> Ridge skeleton extraction for minutiae detection</p>
            <p><strong>Techniques:</strong> Morphological operations, skeletonization algorithms</p>
            <p><strong>Output:</strong> Thinned ridge structure (1-pixel wide ridges)</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="step-card">
            <h3>Step 2: Image Normalization</h3>
            <p><strong>Purpose:</strong> Standardize image intensity and improve contrast</p>
            <p><strong>Techniques:</strong> Adaptive Histogram Equalization (CLAHE)</p>
            <p><strong>Output:</strong> Normalized image with uniform histogram distribution</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>Step 4: Ridge Frequency Estimation</h3>
            <p><strong>Purpose:</strong> Calculate local ridge spacing patterns</p>
            <p><strong>Techniques:</strong> X-signature method, peak detection, frequency analysis</p>
            <p><strong>Output:</strong> 2D frequency map for adaptive Gabor filtering</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>Step 6: Binarization</h3>
            <p><strong>Purpose:</strong> Convert to binary black-white representation</p>
            <p><strong>Techniques:</strong> Adaptive thresholding, morphological operations</p>
            <p><strong>Output:</strong> Binary ridge pattern (0s and 255s only)</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>Step 8: Minutiae Extraction</h3>
            <p><strong>Purpose:</strong> Extract characteristic points for matching</p>
            <p><strong>Techniques:</strong> Ridge ending/bifurcation detection, CN algorithm</p>
            <p><strong>Output:</strong> Minutiae points with types and coordinates</p>
            </div>
        """, unsafe_allow_html=True)
    
    # Technical Overview with better colors
    st.markdown("## Technical Implementation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="tech-highlight">
            <h4>Implemented Techniques</h4>
            <ul>
                <li><strong>Adaptive Histogram Equalization (CLAHE)</strong><br/>
                    Improves ridge-valley contrast with uniform distribution and prevents over-enhancement</li>
                <li><strong>Gradient-Based Orientation Estimation</strong><br/>
                    Uses Sobel operators for accurate ridge direction mapping</li>
                <li><strong>X-Signature Frequency Analysis</strong><br/>
                    Determines local ridge spacing for adaptive filtering</li>
                <li><strong>Adaptive Gabor Filtering</strong><br/>
                    Orientation and frequency-tuned filters for ridge enhancement</li>
                <li><strong>Block-wise Processing</strong><br/>
                    Local analysis adapts to varying fingerprint regions and patterns</li>
                <li><strong>Gaussian Smoothing</strong><br/>
                    Reduces noise in orientation and frequency fields while preserving ridge structure</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="tech-highlight">
            <h4>Research Applications</h4>
            <ul>
                <li><strong>Biometric Authentication</strong><br/>
                    Identity verification systems for secure access control</li>
                <li><strong>Forensic Analysis</strong><br/>
                    Criminal investigation support and evidence processing</li>
                <li><strong>Security Systems</strong><br/>
                    Access control, surveillance, and border control applications</li>
                <li><strong>Academic Research</strong><br/>
                    Pattern recognition, computer vision, and machine learning studies</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Getting Started with better styling
    st.markdown("## Getting Started")
    
    st.markdown("""
        <div class="instructions-box">
        <h3>How to Use This System</h3>
        <ol>
            <li><strong>Navigate:</strong> Use the sidebar to select different processing steps (1-8)</li>
            <li><strong>Upload:</strong> Start with "Step 1: Upload and Preprocess" to load your fingerprint image</li>
            <li><strong>Process:</strong> Follow the numbered steps in sequence for optimal results</li>
            <li><strong>Experiment:</strong> Adjust parameters using sliders to see their effects in real-time</li>
            <li><strong>Download:</strong> Save results from any step for further analysis or reporting</li>
        </ol>
        
        <p><strong>Important Note:</strong> Each step automatically saves its results to session state, 
        so you can navigate freely between pages without losing your progress. Your data persists 
        until you close the browser or refresh the page.</p>
        
        <p><strong>Recommended Workflow:</strong> Always process steps in order (1 to 2 to 3 to 4 to 5 to 6 to 7 to 8) 
        for best results, as each step depends on the output of previous steps.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Quality Metrics Display (if available)
    if 'normalization_quality' in st.session_state or 'orientation_consistency' in st.session_state:
        st.markdown("## Current Session Quality Metrics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if 'normalization_quality' in st.session_state:
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Normalization Quality</div>
                        <div class="metric-value">{st.session_state.normalization_quality:.1f}%</div>
                    </div>
                """, unsafe_allow_html=True)
        
        with col2:
            if 'orientation_consistency' in st.session_state:
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Orientation Consistency</div>
                        <div class="metric-value">{st.session_state.orientation_consistency:.1f}%</div>
                    </div>
                """, unsafe_allow_html=True)
        
        with col3:
            if 'normalization_quality' in st.session_state and 'orientation_consistency' in st.session_state:
                overall = (st.session_state.normalization_quality + st.session_state.orientation_consistency) / 2
                st.session_state.overall_quality = overall
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Overall Quality Score</div>
                        <div class="metric-value">{overall:.1f}%</div>
                    </div>
                """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #718096; padding: 2rem;">
        <p><strong>Fingerprint Enhancement System</strong> | Developed for Biometric Research and Analysis</p>
        <p>Built with Streamlit, Python, OpenCV, and SciPy</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

    
    # Overview section with better readability
    st.markdown("""
        <div class="overview-box">
        <h2>🎯 Complete Fingerprint Enhancement Pipeline</h2>
        <p>This system implements a comprehensive fingerprint image enhancement workflow using 
        advanced computer vision and image processing techniques. Each step builds upon the previous 
        one to create a complete biometric processing pipeline suitable for forensic analysis, 
        security systems, and biometric authentication.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Processing Steps Overview with better layout
    st.markdown("## 📋 Processing Steps Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="step-card">
            <h3>📤 Step 1: Upload & Preprocessing</h3>
            <p><strong>Purpose:</strong> Image loading and initial quality assessment</p>
            <p><strong>Techniques:</strong> File handling, format conversion, basic statistics</p>
            <p><strong>Output:</strong> Loaded grayscale fingerprint image with quality metrics</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>🧭 Step 3: Orientation Field</h3>
            <p><strong>Purpose:</strong> Estimate ridge direction patterns using gradient analysis</p>
            <p><strong>Techniques:</strong> Sobel gradients, block-wise processing, Gaussian smoothing</p>
            <p><strong>Output:</strong> 2D orientation field array showing ridge flow directions</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>✨ Step 5: Ridge Enhancement</h3>
            <p><strong>Purpose:</strong> Ridge structure improvement using aligned filters</p>
            <p><strong>Techniques:</strong> Gabor filter application, contrast enhancement</p>
            <p><strong>Output:</strong> Enhanced fingerprint with clearer ridge patterns</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>🦴 Step 7: Ridge Thinning</h3>
            <p><strong>Purpose:</strong> Ridge skeleton extraction for minutiae detection</p>
            <p><strong>Techniques:</strong> Morphological operations, skeletonization algorithms</p>
            <p><strong>Output:</strong> Thinned ridge structure (1-pixel wide ridges)</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="step-card">
            <h3>⚙️ Step 2: Normalization</h3>
            <p><strong>Purpose:</strong> Standardize image intensity and improve contrast</p>
            <p><strong>Techniques:</strong> Adaptive Histogram Equalization (CLAHE)</p>
            <p><strong>Output:</strong> Normalized image with uniform histogram distribution</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>🌊 Step 4: Gabor Filter Bank</h3>
            <p><strong>Purpose:</strong> Create orientation-specific filter bank</p>
            <p><strong>Techniques:</strong> Gabor wavelets, frequency domain filtering</p>
            <p><strong>Output:</strong> Filter bank aligned with ridge orientations</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>⚫⚪ Step 6: Binarization</h3>
            <p><strong>Purpose:</strong> Convert to binary black-white representation</p>
            <p><strong>Techniques:</strong> Adaptive thresholding, morphological operations</p>
            <p><strong>Output:</strong> Binary ridge pattern (0s and 255s only)</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="step-card">
            <h3>🎯 Step 8: Minutiae Extraction</h3>
            <p><strong>Purpose:</strong> Extract characteristic points for matching</p>
            <p><strong>Techniques:</strong> Ridge ending/bifurcation detection, CN algorithm</p>
            <p><strong>Output:</strong> Minutiae points with types and coordinates</p>
            </div>
        """, unsafe_allow_html=True)
    
    # Technical Overview with better colors
    st.markdown("## 🔬 Technical Implementation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="tech-highlight">
            <h4>📚 Implemented Techniques</h4>
            <ul>
                <li><strong>Adaptive Histogram Equalization (CLAHE)</strong><br/>
                    Improves ridge-valley contrast with uniform distribution and prevents over-enhancement</li>
                <li><strong>Gradient-Based Orientation Estimation</strong><br/>
                    Uses Sobel operators for accurate ridge direction mapping</li>
                <li><strong>Block-wise Processing</strong><br/>
                    Local analysis adapts to varying fingerprint regions and patterns</li>
                <li><strong>Gaussian Smoothing</strong><br/>
                    Reduces noise in orientation fields while preserving ridge structure</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="tech-highlight">
            <h4>🎓 Research Applications</h4>
            <ul>
                <li><strong>Biometric Authentication</strong><br/>
                    Identity verification systems for secure access control</li>
                <li><strong>Forensic Analysis</strong><br/>
                    Criminal investigation support and evidence processing</li>
                <li><strong>Security Systems</strong><br/>
                    Access control, surveillance, and border control applications</li>
                <li><strong>Academic Research</strong><br/>
                    Pattern recognition, computer vision, and machine learning studies</li>
            </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Getting Started with better styling
    st.markdown("## 🚀 Getting Started")
    
    st.markdown("""
        <div class="instructions-box">
        <h3>📖 How to Use This System</h3>
        <ol>
            <li><strong>Navigate:</strong> Use the sidebar to select different processing steps (1-8)</li>
            <li><strong>Upload:</strong> Start with "1️⃣ Upload & Preprocess" to load your fingerprint image</li>
            <li><strong>Process:</strong> Follow the numbered steps in sequence for optimal results</li>
            <li><strong>Experiment:</strong> Adjust parameters using sliders to see their effects in real-time</li>
            <li><strong>Download:</strong> Save results from any step for further analysis or reporting</li>
        </ol>
        
        <p><strong>💡 Pro Tip:</strong> Each step automatically saves its results to session state, 
        so you can navigate freely between pages without losing your progress. Your data persists 
        until you close the browser or refresh the page!</p>
        
        <p><strong>🎯 Recommended Workflow:</strong> Always process steps in order (1→2→3→4→5→6→7→8) 
        for best results, as each step depends on the output of previous steps.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Quality Metrics Display (if available)
    if 'normalization_quality' in st.session_state or 'orientation_consistency' in st.session_state:
        st.markdown("## 📊 Current Session Quality Metrics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if 'normalization_quality' in st.session_state:
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Normalization Quality</div>
                        <div class="metric-value">{st.session_state.normalization_quality:.1f}%</div>
                    </div>
                """, unsafe_allow_html=True)
        
        with col2:
            if 'orientation_consistency' in st.session_state:
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Orientation Consistency</div>
                        <div class="metric-value">{st.session_state.orientation_consistency:.1f}%</div>
                    </div>
                """, unsafe_allow_html=True)
        
        with col3:
            if 'normalization_quality' in st.session_state and 'orientation_consistency' in st.session_state:
                overall = (st.session_state.normalization_quality + st.session_state.orientation_consistency) / 2
                st.session_state.overall_quality = overall
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Overall Quality Score</div>
                        <div class="metric-value">{overall:.1f}%</div>
                    </div>
                """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #718096; padding: 2rem;">
        <p><strong>Fingerprint Enhancement System</strong> | Developed for Biometric Research & Analysis</p>
        <p>Built with Streamlit • Python • OpenCV • SciPy</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()