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