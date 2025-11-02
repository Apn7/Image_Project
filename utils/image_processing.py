"""
Core Image Processing Functions
Contains the main fingerprint processing algorithms
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from scipy import signal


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
    
    # Apply proper angular smoothing (handles wraparound at ±π/2)
    # Convert angles to vector components for smooth interpolation
    Ox = np.cos(2 * orientation_field)
    Oy = np.sin(2 * orientation_field)

    # Smooth components independently (increased sigma for better smoothness)
    Ox_smooth = gaussian_filter(Ox, sigma=2.5, mode='constant')
    Oy_smooth = gaussian_filter(Oy, sigma=2.5, mode='constant')

    # Convert back to angles
    orientation_field_smoothed = 0.5 * np.arctan2(Oy_smooth, Ox_smooth)

    return orientation_field_smoothed


def estimate_ridge_frequency(normalized_img, orientation_field, block_size=16, 
                             window_size=5, min_freq=0.05, max_freq=0.25):
    """
    Estimate ridge frequency for each block using x-signature method.
    
    This function calculates the local ridge frequency by analyzing the ridge
    spacing patterns in a window around each block. The frequency information
    is essential for adaptive Gabor filtering.
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized grayscale fingerprint image
    orientation_field : numpy.ndarray
        2D array of ridge orientations in radians
    block_size : int, default=16
        Size of each block (must match orientation field block size)
    window_size : int, default=5
        Size of window (in blocks) for frequency computation
    min_freq : float, default=0.05
        Minimum valid frequency (cycles per pixel)
    max_freq : float, default=0.25
        Maximum valid frequency (cycles per pixel)
    
    Returns:
    --------
    numpy.ndarray
        2D array of ridge frequencies (cycles per pixel) for each block
    """
    img_float = normalized_img.astype(np.float64)
    height, width = img_float.shape
    blocks_h, blocks_w = orientation_field.shape
    
    # Initialize frequency map
    frequency_map = np.zeros((blocks_h, blocks_w), dtype=np.float64)
    
    # Process each block
    for i in range(blocks_h):
        for j in range(blocks_w):
            # Get orientation for current block
            orientation = orientation_field[i, j]
            
            # Define region of interest (window around current block)
            y_start = max(0, i * block_size - window_size * block_size // 2)
            y_end = min(height, (i + 1) * block_size + window_size * block_size // 2)
            x_start = max(0, j * block_size - window_size * block_size // 2)
            x_end = min(width, (j + 1) * block_size + window_size * block_size // 2)
            
            # Extract region
            region = img_float[y_start:y_end, x_start:x_end]
            
            if region.size == 0:
                frequency_map[i, j] = 0.1  # Default frequency
                continue
            
            # Compute x-signature
            x_signature = compute_x_signature(region, orientation)
            
            if x_signature is None or len(x_signature) < 10:
                frequency_map[i, j] = 0.1  # Default frequency
                continue
            
            # Find peaks in x-signature
            peaks = find_ridge_peaks(x_signature)
            
            if len(peaks) < 2:
                frequency_map[i, j] = 0.1  # Default frequency
                continue
            
            # Calculate average distance between peaks
            peak_distances = np.diff(peaks)
            
            if len(peak_distances) == 0:
                frequency_map[i, j] = 0.1
                continue
            
            # Filter outliers using median
            median_distance = np.median(peak_distances)
            valid_distances = peak_distances[
                (peak_distances > median_distance * 0.5) & 
                (peak_distances < median_distance * 2.0)
            ]
            
            if len(valid_distances) == 0:
                avg_distance = median_distance
            else:
                avg_distance = np.mean(valid_distances)
            
            # Calculate frequency (cycles per pixel)
            if avg_distance > 0:
                freq = 1.0 / avg_distance
            else:
                freq = 0.1
            
            # Clip to valid range
            freq = np.clip(freq, min_freq, max_freq)
            frequency_map[i, j] = freq
    
    # Apply median filter to smooth frequency map
    # Median filter preserves edges better than Gaussian for frequency data
    # Removed double-smoothing (median + Gaussian) to preserve frequency details
    frequency_map_smoothed = median_filter_2d(frequency_map, size=3)

    return frequency_map_smoothed


def create_gabor_kernel(wavelength, orientation, sigma_x=None, sigma_y=None,
                       gamma=0.5, psi=0):
    """
    Create a Gabor filter kernel for fingerprint enhancement using OpenCV.

    Uses cv2.getGaborKernel for optimized and well-tested implementation.

    Parameters:
    -----------
    wavelength : float
        Wavelength of the sinusoidal factor (lambda), in pixels
    orientation : float
        Orientation of the filter in radians
    sigma_x : float, optional
        Standard deviation of Gaussian envelope
        Default: 4.0 for fingerprints
    sigma_y : float, optional
        Not used (kept for API compatibility), gamma controls aspect ratio
    gamma : float, default=0.5
        Spatial aspect ratio (sigma_y / sigma_x)
    psi : float, default=0
        Phase offset in radians (0 for symmetric, π/2 for antisymmetric)

    Returns:
    --------
    numpy.ndarray
        2D Gabor kernel array
    """
    # Set sigma if not provided
    if sigma_x is None:
        sigma_x = 4.0

    # Calculate appropriate kernel size based on sigma
    # Use 3 standard deviations to capture most of the Gaussian
    ksize = int(2 * np.ceil(3 * sigma_x) + 1)

    # Ensure minimum size for good frequency representation
    ksize = max(ksize, int(wavelength * 2.5))

    # Ensure odd size
    if ksize % 2 == 0:
        ksize += 1

    # Create Gabor kernel using OpenCV's optimized implementation
    # cv2.getGaborKernel expects (ksize, ksize), sigma, theta, lambda, gamma, psi
    kernel = cv2.getGaborKernel(
        ksize=(ksize, ksize),
        sigma=sigma_x,
        theta=orientation,
        lambd=wavelength,
        gamma=gamma,
        psi=psi,
        ktype=cv2.CV_64F
    )

    return kernel


def enhance_fingerprint_gabor(normalized_img, orientation_field, frequency_map,
                              block_size=16, kx=0.65, ky=0.65):
    """
    Enhance fingerprint using adaptive Gabor filtering (following Hong et al. 1998).

    Applies Gabor filters locally tuned to orientation and frequency using
    overlapping blocks with Gaussian-weighted blending for continuous ridges.

    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized grayscale fingerprint image
    orientation_field : numpy.ndarray
        2D array of ridge orientations in radians
    frequency_map : numpy.ndarray
        2D array of ridge frequencies (cycles per pixel)
    block_size : int, default=16
        Size of processing blocks
    kx : float, default=0.65
        Scale factor for sigma along x-axis (along ridges)
        sigma_x = wavelength * kx
    ky : float, default=0.65
        Scale factor for sigma along y-axis (across ridges)
        sigma_y = wavelength * ky

    Returns:
    --------
    numpy.ndarray
        Enhanced fingerprint image (grayscale, 0-255)

    Reference:
    Hong, L., Wan, Y., and Jain, A. K. (1998).
    "Fingerprint image enhancement: Algorithm and performance evaluation."
    IEEE TPAMI, 20(8), 777-789.
    """
    img_float = normalized_img.astype(np.float64)
    height, width = img_float.shape
    blocks_h, blocks_w = orientation_field.shape

    # Initialize output image
    enhanced = np.zeros_like(img_float)
    weight_accum = np.zeros_like(img_float)

    # Create Gaussian weight for smooth blending
    weight_map = _create_gaussian_weight_map(block_size)

    # Use 50% overlap
    stride = block_size // 2
    overlap_blocks_h = (height - block_size) // stride + 1
    overlap_blocks_w = (width - block_size) // stride + 1

    # Process overlapping blocks
    for i in range(overlap_blocks_h):
        for j in range(overlap_blocks_w):
            y_start = i * stride
            y_end = min(y_start + block_size, height)
            x_start = j * stride
            x_end = min(x_start + block_size, width)

            block_h = y_end - y_start
            block_w = x_end - x_start

            # Get orientation and frequency for this block
            block_i = min(i * stride // block_size, blocks_h - 1)
            block_j = min(j * stride // block_size, blocks_w - 1)

            theta = orientation_field[block_i, block_j]
            freq = frequency_map[block_i, block_j]

            if freq <= 0:
                continue  # Skip invalid regions

            wavelength = 1.0 / freq

            # Calculate sigma based on wavelength (Hong et al. method)
            sigma_x = wavelength * kx
            sigma_y = wavelength * ky

            # Create Gabor kernel
            kernel = create_gabor_kernel(wavelength, theta, sigma_x, gamma=ky/kx)

            # Extract padded region
            padding = kernel.shape[0] // 2
            y_pad_start = max(0, y_start - padding)
            y_pad_end = min(height, y_end + padding)
            x_pad_start = max(0, x_start - padding)
            x_pad_end = min(width, x_end + padding)

            block_padded = img_float[y_pad_start:y_pad_end, x_pad_start:x_pad_end]

            # Apply Gabor filter
            try:
                filtered = cv2.filter2D(block_padded, cv2.CV_64F, kernel)

                # Extract unpadded result
                offset_y = y_start - y_pad_start
                offset_x = x_start - x_pad_start
                filtered_block = filtered[offset_y:offset_y + block_h,
                                        offset_x:offset_x + block_w]

                # Accumulate with Gaussian weights
                block_weight = weight_map[:block_h, :block_w]
                enhanced[y_start:y_end, x_start:x_end] += filtered_block * block_weight
                weight_accum[y_start:y_end, x_start:x_end] += block_weight

            except Exception:
                continue

    # Normalize by weights
    weight_accum[weight_accum == 0] = 1.0
    enhanced = enhanced / weight_accum

    # Normalize to [0, 255] with simple linear scaling
    # This preserves the grayscale nature of the Gabor response
    enhanced_min = np.min(enhanced)
    enhanced_max = np.max(enhanced)

    if enhanced_max > enhanced_min:
        enhanced = (enhanced - enhanced_min) / (enhanced_max - enhanced_min) * 255.0
    else:
        enhanced = np.ones_like(enhanced) * 128.0

    return enhanced.astype(np.uint8)


def _create_gaussian_weight_map(block_size):
    """
    Create a 2D Gaussian weight map for smooth blending of overlapping blocks.

    The weight is highest at the center (1.0) and tapers toward edges using
    a Gaussian function, ensuring smooth transitions between blocks.

    Parameters:
    -----------
    block_size : int
        Size of the block

    Returns:
    --------
    numpy.ndarray
        2D weight map with values from ~0 at edges to 1.0 at center
    """
    # Create 1D Gaussian weight (sigma = block_size/4 for smooth falloff)
    sigma = block_size / 4.0
    center = block_size / 2.0

    # Create coordinate arrays
    x = np.arange(block_size)
    y = np.arange(block_size)

    # Compute 1D Gaussian weights
    wx = np.exp(-((x - center + 0.5) ** 2) / (2 * sigma ** 2))
    wy = np.exp(-((y - center + 0.5) ** 2) / (2 * sigma ** 2))

    # Create 2D weight map as outer product
    weight_map = np.outer(wy, wx)

    # Normalize so center has weight 1.0
    weight_map = weight_map / np.max(weight_map)

    return weight_map


def normalize_enhanced_image(enhanced_img, use_percentile=True):
    """
    Normalize enhanced image to [0, 255] range with better grayscale preservation.

    Parameters:
    -----------
    enhanced_img : numpy.ndarray
        Enhanced image (may have negative values or values > 255)
    use_percentile : bool, default=True
        If True, use percentile-based normalization to avoid outliers
        If False, use simple min-max normalization

    Returns:
    --------
    numpy.ndarray
        Normalized image in [0, 255] range as uint8
    """
    if use_percentile:
        # Use percentile-based normalization to clip extreme outliers
        # This preserves grayscale details much better than min-max
        p_low = np.percentile(enhanced_img, 5)   # 5th percentile
        p_high = np.percentile(enhanced_img, 95)  # 95th percentile

        # Clip values to percentile range
        enhanced_clipped = np.clip(enhanced_img, p_low, p_high)

        # Normalize to [0, 255]
        if p_high > p_low:
            normalized = (enhanced_clipped - p_low) / (p_high - p_low) * 255.0
        else:
            normalized = np.ones_like(enhanced_img) * 128.0
    else:
        # Simple min-max normalization (can lead to over-contrast)
        img_min = np.min(enhanced_img)
        img_max = np.max(enhanced_img)

        if img_max > img_min:
            normalized = (enhanced_img - img_min) / (img_max - img_min) * 255.0
        else:
            normalized = np.ones_like(enhanced_img) * 128.0

    return normalized.astype(np.uint8)


def compute_x_signature(region, orientation):
    """
    Compute x-signature for a region given its orientation.
    
    The x-signature is created by rotating the region to align ridges
    horizontally, then summing pixel values along columns to create
    a 1D signal showing ridge-valley patterns.
    
    Parameters:
    -----------
    region : numpy.ndarray
        Image region for analysis
    orientation : float
        Ridge orientation in radians
    
    Returns:
    --------
    numpy.ndarray or None
        1D x-signature array or None if computation fails
    """
    try:
        # Convert orientation to degrees for OpenCV
        angle_degrees = np.degrees(orientation)
        
        # Get region center
        center_y, center_x = region.shape[0] // 2, region.shape[1] // 2
        
        # Create rotation matrix to align ridges horizontally
        # Rotate by 90 degrees minus orientation to make ridges horizontal
        rotation_angle = 90 - angle_degrees
        rotation_matrix = cv2.getRotationMatrix2D(
            (center_x, center_y), rotation_angle, 1.0
        )
        
        # Apply rotation with high-quality interpolation
        rotated = cv2.warpAffine(
            region, rotation_matrix, 
            (region.shape[1], region.shape[0]),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        # Sum along columns to create x-signature
        x_signature = np.sum(rotated, axis=0)
        
        # Normalize x-signature
        x_signature = x_signature - np.mean(x_signature)
        
        if np.std(x_signature) > 0:
            x_signature = x_signature / np.std(x_signature)
        
        return x_signature
        
    except Exception:
        return None


def find_ridge_peaks(signature):
    """
    Find peaks in x-signature to identify ridge positions.
    
    Parameters:
    -----------
    signature : numpy.ndarray
        1D x-signature array
    
    Returns:
    --------
    numpy.ndarray
        Array of peak indices
    """
    # Smooth signature to reduce noise
    window_length = min(11, len(signature) if len(signature) % 2 == 1 else len(signature) - 1)
    if window_length < 3:
        return np.array([])
    
    try:
        from scipy.signal import savgol_filter
        smoothed = savgol_filter(signature, window_length, 2)
    except:
        # Fallback to simple moving average
        kernel = np.ones(5) / 5
        smoothed = np.convolve(signature, kernel, mode='same')
    
    # Find peaks using scipy
    try:
        from scipy.signal import find_peaks
        # Set minimum distance between peaks (typical ridge spacing is 5-20 pixels)
        min_distance = 5
        peaks, _ = find_peaks(smoothed, distance=min_distance, prominence=0.2)
        return peaks
    except:
        # Fallback: simple peak detection
        peaks = []
        for i in range(1, len(smoothed) - 1):
            if smoothed[i] > smoothed[i-1] and smoothed[i] > smoothed[i+1]:
                if smoothed[i] > 0.2:  # Threshold
                    peaks.append(i)
        return np.array(peaks)


def median_filter_2d(data, size=3):
    """
    Apply median filter to 2D array for noise reduction.
    
    Parameters:
    -----------
    data : numpy.ndarray
        2D array to filter
    size : int, default=3
        Size of median filter kernel
    
    Returns:
    --------
    numpy.ndarray
        Filtered 2D array
    """
    from scipy.ndimage import median_filter
    return median_filter(data, size=size, mode='constant')


def load_image_from_upload(uploaded_file):
    """
    Load image from Streamlit file uploader
    
    Parameters:
    -----------
    uploaded_file : UploadedFile
        Streamlit uploaded file object
    
    Returns:
    --------
    numpy.ndarray or None
        Loaded grayscale image or None if error
    """
    try:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        return image
    except Exception:
        return None


def binarize_fingerprint(enhanced_img):
    """
    Convert enhanced fingerprint to binary using Otsu's adaptive thresholding.

    Otsu's method automatically determines the optimal threshold value that
    maximizes the inter-class variance between ridge and valley pixels,
    effectively separating them into two distinct classes.

    Parameters:
    -----------
    enhanced_img : numpy.ndarray
        Enhanced grayscale fingerprint image (from Gabor filtering)

    Returns:
    --------
    tuple
        (binary_image, threshold_value, metrics)
        - binary_image : numpy.ndarray (uint8)
            Binary image where ridges=0 (black) and valleys=255 (white)
        - threshold_value : float
            Optimal threshold determined by Otsu's method
        - metrics : dict
            Dictionary containing binarization metrics:
            - 'black_pixels': Number of black pixels (ridges)
            - 'white_pixels': Number of white pixels (valleys)
            - 'black_percentage': Percentage of black pixels
            - 'white_percentage': Percentage of white pixels
            - 'quality_score': Quality score (0-100, closer to 50% black is better)

    Reference:
    Otsu, N. (1979). "A threshold selection method from gray-level histograms."
    IEEE Trans. Systems, Man, and Cybernetics, 9(1), 62-66.
    """
    # Convert to uint8 if needed
    if enhanced_img.dtype != np.uint8:
        enhanced_img_uint8 = np.clip(enhanced_img, 0, 255).astype(np.uint8)
    else:
        enhanced_img_uint8 = enhanced_img

    # Apply Otsu's threshold
    # cv2.THRESH_BINARY: pixels <= threshold become 0, pixels > threshold become 255
    # cv2.THRESH_OTSU: automatically calculate optimal threshold
    threshold_value, binary_image = cv2.threshold(
        enhanced_img_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Calculate metrics
    total_pixels = binary_image.size
    black_pixels = np.sum(binary_image == 0)
    white_pixels = np.sum(binary_image == 255)
    black_percentage = (black_pixels / total_pixels) * 100
    white_percentage = (white_pixels / total_pixels) * 100

    # Quality score: ideal is 50% black (balanced ridge-valley distribution)
    # Score decreases as distribution becomes more imbalanced
    quality_score = 100 - abs(50 - black_percentage)

    metrics = {
        'black_pixels': int(black_pixels),
        'white_pixels': int(white_pixels),
        'black_percentage': float(black_percentage),
        'white_percentage': float(white_percentage),
        'quality_score': float(quality_score)
    }

    return binary_image, threshold_value, metrics


def thin_fingerprint_skeleton(binary_img):
    """
    Apply morphological thinning (skeletonization) to reduce ridges to single pixels.

    Skeletonization transforms thick ridge structures into one-pixel-wide skeletons
    while preserving connectivity and topology. This is essential for accurate
    minutiae extraction (ridge endings and bifurcations).

    Parameters:
    -----------
    binary_img : numpy.ndarray
        Binary fingerprint image where ridges=0 (black) and valleys=255 (white)

    Returns:
    --------
    tuple
        (thinned_image, metrics)
        - thinned_image : numpy.ndarray (uint8)
            Skeletonized image with one-pixel-wide ridges (white on black background)
        - metrics : dict
            Dictionary containing thinning metrics:
            - 'total_pixels': Total number of pixels in image
            - 'ridge_pixels': Number of ridge (white) pixels in skeleton
            - 'ridge_percentage': Percentage of ridge pixels
            - 'quality_score': Quality score (0-100, based on ridge percentage)

    Reference:
    Zhang, T. Y., & Suen, C. Y. (1984). "A fast parallel algorithm for thinning
    digital patterns." Communications of the ACM, 27(3), 236-239.
    """
    from skimage.morphology import skeletonize

    # Convert binary image to boolean (ridges should be True/1 for skeletonization)
    # Input: ridges=0 (black), valleys=255 (white)
    # For skeletonize: need ridges=True, valleys=False
    binary_bool = (binary_img == 0)  # Invert: ridges become True

    # Apply skeletonization
    skeleton_bool = skeletonize(binary_bool)

    # Convert back to uint8 image (white ridges on black background)
    # This matches the convention for minutiae extraction
    skeleton_img = skeleton_bool.astype(np.uint8) * 255

    # Calculate metrics
    total_pixels = skeleton_img.size
    ridge_pixels = np.sum(skeleton_img == 255)  # Count white pixels (ridges)
    ridge_percentage = (ridge_pixels / total_pixels) * 100

    # Quality score based on ridge percentage
    # Ideal range: 5-15% (typical for good quality fingerprint skeletons)
    # Too low: over-thinned or poor quality
    # Too high: insufficient thinning or noise
    if 5.0 <= ridge_percentage <= 15.0:
        quality_score = 100.0
    elif ridge_percentage < 5.0:
        # Penalize low ridge percentage
        quality_score = max(0, (ridge_percentage / 5.0) * 100)
    else:
        # Penalize high ridge percentage (>15%)
        excess = ridge_percentage - 15.0
        quality_score = max(0, 100 - (excess * 2))

    metrics = {
        'total_pixels': int(total_pixels),
        'ridge_pixels': int(ridge_pixels),
        'ridge_percentage': float(ridge_percentage),
        'quality_score': float(quality_score)
    }

    return skeleton_img, metrics


def create_skeleton_overlay(original_img, skeleton_img):
    """
    Create an overlay visualization showing skeleton on top of original image.

    Parameters:
    -----------
    original_img : numpy.ndarray
        Original grayscale fingerprint image
    skeleton_img : numpy.ndarray
        Skeletonized binary image (white ridges on black background)

    Returns:
    --------
    numpy.ndarray
        RGB image with red skeleton overlay on grayscale original
    """
    # Convert grayscale to RGB
    if len(original_img.shape) == 2:
        overlay = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
    else:
        overlay = original_img.copy()

    # Create red overlay where skeleton exists
    skeleton_mask = skeleton_img == 255
    overlay[skeleton_mask] = [255, 0, 0]  # Red color for skeleton

    return overlay


def extract_minutiae(skeleton_img):
    """
    Extract minutiae (ridge endings and bifurcations) using Crossing Number method.

    The Crossing Number (CN) method analyzes the 8-neighborhood of each ridge pixel
    to classify it based on local connectivity patterns.

    Parameters:
    -----------
    skeleton_img : numpy.ndarray
        Skeletonized binary image (white ridges on black background)

    Returns:
    --------
    tuple
        (minutiae_list, metrics)
        - minutiae_list : list of dict
            Each minutiae point contains:
            - 'x': x-coordinate
            - 'y': y-coordinate
            - 'type': 'ending' or 'bifurcation'
            - 'cn': crossing number value (1 or 3)
        - metrics : dict
            Dictionary containing extraction metrics:
            - 'total_endings': Number of ridge endings
            - 'total_bifurcations': Number of ridge bifurcations
            - 'total_minutiae': Total minutiae count
            - 'quality_score': Quality score based on minutiae density

    Algorithm:
    ----------
    Crossing Number (CN) = 0.5 × Σ|P(i+1) - P(i)| for i=0 to 7
    where P = [N, NE, E, SE, S, SW, W, NW] (8-neighbors in circular order)

    Classification:
    - CN = 1: Ridge ending (termination)
    - CN = 3: Ridge bifurcation (branch point)
    - CN = 2: Regular ridge point (continuation)
    - CN = 4: Crossing point (rare in fingerprints)

    Reference:
    Rutovitz, D. (1966). "Pattern recognition." Journal of the Royal Statistical
    Society. Series A, 129(4), 504-530.
    """
    height, width = skeleton_img.shape
    minutiae_list = []

    # 8-neighborhood offsets in circular order: N, NE, E, SE, S, SW, W, NW
    neighbors = [
        (-1, 0),   # N (top)
        (-1, 1),   # NE (top-right)
        (0, 1),    # E (right)
        (1, 1),    # SE (bottom-right)
        (1, 0),    # S (bottom)
        (1, -1),   # SW (bottom-left)
        (0, -1),   # W (left)
        (-1, -1)   # NW (top-left)
    ]

    # Process each pixel in the skeleton
    for y in range(1, height - 1):  # Skip border pixels
        for x in range(1, width - 1):
            # Only process ridge pixels (white = 255)
            if skeleton_img[y, x] == 255:
                # Get 8-neighbor values in circular order
                P = []
                for dy, dx in neighbors:
                    neighbor_val = skeleton_img[y + dy, x + dx]
                    # Convert to binary: 1 if ridge (255), 0 if valley (0)
                    P.append(1 if neighbor_val == 255 else 0)

                # Calculate Crossing Number (CN)
                # CN = 0.5 × sum of absolute differences between consecutive neighbors
                cn = 0
                for i in range(8):
                    cn += abs(P[(i + 1) % 8] - P[i])
                cn = cn // 2  # Integer division by 2

                # Classify based on CN value
                if cn == 1:
                    # Ridge ending (termination)
                    minutiae_list.append({
                        'x': int(x),
                        'y': int(y),
                        'type': 'ending',
                        'cn': int(cn)
                    })
                elif cn == 3:
                    # Ridge bifurcation (branch point)
                    minutiae_list.append({
                        'x': int(x),
                        'y': int(y),
                        'type': 'bifurcation',
                        'cn': int(cn)
                    })
                # cn == 2: regular ridge point (ignore)
                # cn == 4: crossing (rare, ignore for now)

    # Calculate metrics
    total_endings = sum(1 for m in minutiae_list if m['type'] == 'ending')
    total_bifurcations = sum(1 for m in minutiae_list if m['type'] == 'bifurcation')
    total_minutiae = len(minutiae_list)

    # Quality score based on minutiae density
    # Typical fingerprint: 40-100 minutiae depending on image size
    # Quality = 100 if in good range, penalize if too few or too many
    image_area = height * width
    minutiae_density = (total_minutiae / image_area) * 100000  # per 100k pixels

    if 30 <= minutiae_density <= 120:
        quality_score = 100.0
    elif minutiae_density < 30:
        # Too few minutiae
        quality_score = max(0, (minutiae_density / 30) * 100)
    else:
        # Too many minutiae (possibly noise)
        excess = minutiae_density - 120
        quality_score = max(0, 100 - (excess * 0.5))

    metrics = {
        'total_endings': int(total_endings),
        'total_bifurcations': int(total_bifurcations),
        'total_minutiae': int(total_minutiae),
        'quality_score': float(quality_score),
        'minutiae_density': float(minutiae_density)
    }

    return minutiae_list, metrics


def create_minutiae_overlay(original_img, minutiae_list, show_on_skeleton=False, skeleton_img=None):
    """
    Create visualization overlay showing minutiae points on image.

    Parameters:
    -----------
    original_img : numpy.ndarray
        Original grayscale fingerprint image (or skeleton if show_on_skeleton=True)
    minutiae_list : list of dict
        List of minutiae points with 'x', 'y', 'type' keys
    show_on_skeleton : bool, default=False
        If True, overlay on skeleton instead of original
    skeleton_img : numpy.ndarray, optional
        Skeleton image to use if show_on_skeleton=True

    Returns:
    --------
    numpy.ndarray
        RGB image with minutiae markers:
        - Red circles for ridge endings
        - Blue squares for bifurcations
    """
    # Choose base image
    if show_on_skeleton and skeleton_img is not None:
        base_img = skeleton_img
    else:
        base_img = original_img

    # Convert to RGB
    if len(base_img.shape) == 2:
        overlay = cv2.cvtColor(base_img, cv2.COLOR_GRAY2RGB)
    else:
        overlay = base_img.copy()

    # Draw minutiae markers
    for minutia in minutiae_list:
        x, y = minutia['x'], minutia['y']
        minutia_type = minutia['type']

        if minutia_type == 'ending':
            # Red circle for ridge endings
            cv2.circle(overlay, (x, y), 5, (255, 0, 0), 2)
        elif minutia_type == 'bifurcation':
            # Blue square for bifurcations
            half_size = 5
            pt1 = (x - half_size, y - half_size)
            pt2 = (x + half_size, y + half_size)
            cv2.rectangle(overlay, pt1, pt2, (0, 0, 255), 2)

    return overlay


def calculate_image_statistics(img):
    """
    Calculate comprehensive image statistics

    Parameters:
    -----------
    img : numpy.ndarray
        Input image

    Returns:
    --------
    dict
        Dictionary containing image statistics
    """
    return {
        'mean': float(np.mean(img)),
        'std': float(np.std(img)),
        'variance': float(np.var(img)),
        'min': int(np.min(img)),
        'max': int(np.max(img)),
        'shape': img.shape
    }
