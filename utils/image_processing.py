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
    
    # Apply Gaussian smoothing
    orientation_field_smoothed = gaussian_filter(orientation_field, sigma=1.0, mode='constant')
    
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
    frequency_map_smoothed = median_filter_2d(frequency_map, size=3)
    
    # Apply Gaussian smoothing for additional noise reduction
    frequency_map_final = gaussian_filter(frequency_map_smoothed, sigma=1.0, mode='constant')
    
    return frequency_map_final


def create_gabor_kernel(wavelength, orientation, sigma_x=None, sigma_y=None,
                       gamma=0.5, psi=0):
    """
    Create a Gabor filter kernel for fingerprint enhancement.
    
    Implements the Gabor filter as per the research paper:
    G(x,y; θ, f) = exp(-1/2 * [x_θ²/σ_x² + y_θ²/σ_y²]) * cos(2πf*x_θ)
    
    where:
    x_θ = x*cos(θ) - y*sin(θ)
    y_θ = x*sin(θ) + y*cos(θ)
    
    Parameters:
    -----------
    wavelength : float
        Wavelength of the sinusoidal factor (lambda = 1/f), in pixels
    orientation : float
        Orientation of the filter in radians (θ in the paper)
    sigma_x : float, optional
        Standard deviation of Gaussian envelope along x-axis
        Default: 4.0 (based on typical fingerprint parameters)
    sigma_y : float, optional
        Standard deviation of Gaussian envelope along y-axis
        Default: 4.0 (based on typical fingerprint parameters)
    gamma : float, default=0.5
        Spatial aspect ratio (only used if sigma_y not provided)
    psi : float, default=0
        Phase offset in radians (typically 0 for fingerprint enhancement)
    
    Returns:
    --------
    numpy.ndarray
        2D Gabor kernel array
    """
    # Frequency f = 1/wavelength
    frequency = 1.0 / wavelength
    
    # Set sigma values if not provided
    # Based on typical fingerprint parameters: sigma around 4.0 pixels
    if sigma_x is None:
        sigma_x = 4.0
    if sigma_y is None:
        sigma_y = 4.0
    
    # Determine kernel size (capture 3 standard deviations)
    nstds = 3
    ksize_x = int(np.ceil(nstds * max(sigma_x, sigma_y)))
    ksize_y = int(np.ceil(nstds * max(sigma_x, sigma_y)))
    ksize = 2 * max(ksize_x, ksize_y) + 1
    
    # Ensure odd kernel size
    if ksize % 2 == 0:
        ksize += 1
    
    # Ensure minimum kernel size
    ksize = max(ksize, 9)
    
    # Create coordinate grids
    half_size = ksize // 2
    y, x = np.mgrid[-half_size:half_size+1, -half_size:half_size+1]
    
    # Rotate coordinates according to orientation (as per paper)
    # x_θ = x*cos(θ) - y*sin(θ)
    # y_θ = x*sin(θ) + y*cos(θ)
    x_theta = x * np.cos(orientation) - y * np.sin(orientation)
    y_theta = x * np.sin(orientation) + y * np.cos(orientation)
    
    # Gabor formula from paper: G(x,y; θ, f) = exp(-1/2 * [x_θ²/σ_x² + y_θ²/σ_y²]) * cos(2πf*x_θ)
    
    # Gaussian envelope
    gaussian = np.exp(-0.5 * ((x_theta**2 / (sigma_x**2)) + (y_theta**2 / (sigma_y**2))))
    
    # Sinusoidal carrier (using frequency f, not wavelength)
    sinusoid = np.cos(2 * np.pi * frequency * x_theta + psi)
    
    # Combine
    gabor = gaussian * sinusoid
    
    # Normalize to zero mean (DC removal)
    gabor = gabor - np.mean(gabor)
    
    # Normalize to unit L1 norm for energy preservation
    gabor_abs_sum = np.sum(np.abs(gabor))
    if gabor_abs_sum > 0:
        gabor = gabor / gabor_abs_sum
    
    return gabor


def enhance_fingerprint_gabor(normalized_img, orientation_field, frequency_map,
                              block_size=16, sigma_x=4.0, sigma_y=4.0,
                              use_fixed_sigma=True, enhancement_strength=1.0):
    """
    Enhance fingerprint using adaptive Gabor filtering.
    
    This function applies Gabor filters that are locally tuned to the orientation
    and frequency of each block, producing enhanced ridge structures.
    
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
    sigma_x : float, default=4.0
        Standard deviation along x-axis (fixed value as per literature)
    sigma_y : float, default=4.0
        Standard deviation along y-axis (fixed value as per literature)
    use_fixed_sigma : bool, default=True
        If True, use fixed sigma values; if False, adapt sigma to wavelength
    enhancement_strength : float, default=1.0
        Amplification factor for enhancement
    
    Returns:
    --------
    numpy.ndarray
        Enhanced fingerprint image
    """
    img_float = normalized_img.astype(np.float64)
    height, width = img_float.shape
    blocks_h, blocks_w = orientation_field.shape
    
    # Initialize output image
    enhanced = np.zeros_like(img_float)
    
    # Process each block
    for i in range(blocks_h):
        for j in range(blocks_w):
            # Get block parameters
            theta = orientation_field[i, j]
            freq = frequency_map[i, j]
            wavelength = 1.0 / freq if freq > 0 else 10.0
            
            # Determine sigma values
            if use_fixed_sigma:
                # Use fixed sigma as per fingerprint research papers
                kernel_sigma_x = sigma_x
                kernel_sigma_y = sigma_y
            else:
                # Adapt sigma to wavelength (alternative approach)
                kernel_sigma_x = 0.5 * wavelength
                kernel_sigma_y = 0.5 * wavelength
            
            # Create Gabor kernel for this block
            kernel = create_gabor_kernel(wavelength, theta, kernel_sigma_x, kernel_sigma_y)
            
            # Define block region with padding
            padding = kernel.shape[0] // 2
            y_start = max(0, i * block_size - padding)
            y_end = min(height, (i + 1) * block_size + padding)
            x_start = max(0, j * block_size - padding)
            x_end = min(width, (j + 1) * block_size + padding)
            
            # Extract padded block
            block_padded = img_float[y_start:y_end, x_start:x_end]
            
            # Apply Gabor filter
            try:
                filtered = cv2.filter2D(block_padded, cv2.CV_64F, kernel)
                
                # Calculate actual block region within filtered result
                pad_top = i * block_size - y_start
                pad_bottom = y_end - (i + 1) * block_size
                pad_left = j * block_size - x_start
                pad_right = x_end - (j + 1) * block_size
                
                # Extract center (remove padding)
                actual_block_start_y = pad_top
                actual_block_end_y = filtered.shape[0] - pad_bottom if pad_bottom > 0 else filtered.shape[0]
                actual_block_start_x = pad_left
                actual_block_end_x = filtered.shape[1] - pad_right if pad_right > 0 else filtered.shape[1]
                
                filtered_block = filtered[actual_block_start_y:actual_block_end_y,
                                        actual_block_start_x:actual_block_end_x]
                
                # Store in output
                out_y_start = i * block_size
                out_y_end = min((i + 1) * block_size, height)
                out_x_start = j * block_size
                out_x_end = min((j + 1) * block_size, width)
                
                # Ensure dimensions match
                out_h = out_y_end - out_y_start
                out_w = out_x_end - out_x_start
                filtered_block = filtered_block[:out_h, :out_w]
                
                enhanced[out_y_start:out_y_end, out_x_start:out_x_end] = filtered_block
                
            except Exception:
                # If filtering fails, use original block
                out_y_start = i * block_size
                out_y_end = min((i + 1) * block_size, height)
                out_x_start = j * block_size
                out_x_end = min((j + 1) * block_size, width)
                enhanced[out_y_start:out_y_end, out_x_start:out_x_end] = \
                    img_float[out_y_start:out_y_end, out_x_start:out_x_end]
    
    # Apply enhancement strength
    enhanced = enhanced * enhancement_strength
    
    # Normalize enhanced image
    enhanced_normalized = normalize_enhanced_image(enhanced)
    
    return enhanced_normalized


def normalize_enhanced_image(enhanced_img):
    """
    Normalize enhanced image to [0, 255] range.
    
    Parameters:
    -----------
    enhanced_img : numpy.ndarray
        Enhanced image (may have negative values or values > 255)
    
    Returns:
    --------
    numpy.ndarray
        Normalized image in [0, 255] range as uint8
    """
    # Normalize to [0, 255]
    img_min = np.min(enhanced_img)
    img_max = np.max(enhanced_img)
    
    if img_max > img_min:
        normalized = (enhanced_img - img_min) / (img_max - img_min) * 255.0
    else:
        normalized = np.zeros_like(enhanced_img)
    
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
    frequency_map_smoothed = median_filter_2d(frequency_map, size=3)
    
    # Apply Gaussian smoothing for additional noise reduction
    frequency_map_final = gaussian_filter(frequency_map_smoothed, sigma=1.0, mode='constant')
    
    return frequency_map_final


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