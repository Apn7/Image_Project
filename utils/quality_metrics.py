"""
Quality Metrics and Assessment Functions
Contains functions for evaluating fingerprint enhancement quality
"""

import numpy as np


def calculate_normalization_quality(normalized_img, target_mean, target_variance):
    """
    Calculate normalization quality score
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized image
    target_mean : float
        Target mean value
    target_variance : float
        Target variance value
    
    Returns:
    --------
    dict
        Quality metrics
    """
    actual_mean = np.mean(normalized_img)
    actual_variance = np.var(normalized_img)
    
    mean_error = abs(actual_mean - target_mean)
    var_error = abs(actual_variance - target_variance)
    
    # Quality score (0-100)
    quality_score = 100 - min(mean_error, 50)
    
    return {
        'quality_score': quality_score,
        'mean_error': mean_error,
        'variance_error': var_error,
        'actual_mean': actual_mean,
        'actual_variance': actual_variance
    }


def calculate_orientation_consistency(orientation_field):
    """
    Calculate orientation field consistency
    
    Parameters:
    -----------
    orientation_field : numpy.ndarray
        2D orientation field
    
    Returns:
    --------
    dict
        Consistency metrics
    """
    angle_std = np.std(orientation_field)
    angle_range = np.max(orientation_field) - np.min(orientation_field)
    
    # Consistency score (0-100)
    consistency = (1.0 - (angle_std / (np.pi/4))) * 100
    consistency = max(0, consistency)
    
    quality_level = "Excellent" if angle_std < 0.5 else \
                   "Good" if angle_std < 1.0 else "Fair"
    
    return {
        'consistency_score': consistency,
        'angular_std': angle_std,
        'angular_range': angle_range,
        'quality_level': quality_level,
        'angular_std_degrees': np.degrees(angle_std),
        'angular_range_degrees': np.degrees(angle_range)
    }


def calculate_frequency_quality(frequency_map, min_freq=0.05, max_freq=0.25):
    """
    Calculate ridge frequency quality metrics
    
    Parameters:
    -----------
    frequency_map : numpy.ndarray
        2D array of ridge frequencies
    min_freq : float
        Minimum valid frequency
    max_freq : float
        Maximum valid frequency
    
    Returns:
    --------
    dict
        Frequency quality metrics
    """
    # Calculate statistics
    mean_freq = np.mean(frequency_map)
    std_freq = np.std(frequency_map)
    min_freq_val = np.min(frequency_map)
    max_freq_val = np.max(frequency_map)
    
    # Calculate percentage of blocks within valid range
    valid_mask = (frequency_map >= min_freq) & (frequency_map <= max_freq)
    valid_percentage = np.sum(valid_mask) / frequency_map.size * 100
    
    # Consistency score based on standard deviation
    # Lower std = more consistent = higher score
    consistency_score = max(0, 100 - (std_freq / mean_freq * 100))
    
    # Overall quality score
    quality_score = (valid_percentage + consistency_score) / 2
    
    # Determine quality level
    if quality_score > 80:
        quality_level = "Excellent"
    elif quality_score > 60:
        quality_level = "Good"
    else:
        quality_level = "Fair"
    
    return {
        'mean_frequency': mean_freq,
        'std_frequency': std_freq,
        'min_frequency': min_freq_val,
        'max_frequency': max_freq_val,
        'valid_percentage': valid_percentage,
        'consistency_score': consistency_score,
        'quality_score': quality_score,
        'quality_level': quality_level
    }


def calculate_enhancement_quality(normalized_img, enhanced_img):
    """
    Calculate Gabor enhancement quality metrics.
    
    Assesses the improvement in ridge clarity, contrast, and overall quality
    after Gabor filtering.
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized image before enhancement
    enhanced_img : numpy.ndarray
        Enhanced image after Gabor filtering
    
    Returns:
    --------
    dict
        Enhancement quality metrics
    """
    # Convert to float for calculations
    norm_float = normalized_img.astype(np.float64)
    enh_float = enhanced_img.astype(np.float64)
    
    # Calculate contrast before and after
    contrast_before = np.std(norm_float) / (np.mean(norm_float) + 1e-10)
    contrast_after = np.std(enh_float) / (np.mean(enh_float) + 1e-10)
    contrast_improvement = ((contrast_after - contrast_before) / (contrast_before + 1e-10)) * 100
    
    # Calculate gradient magnitude (ridge clarity)
    import cv2
    grad_x_before = cv2.Sobel(norm_float, cv2.CV_64F, 1, 0, ksize=3)
    grad_y_before = cv2.Sobel(norm_float, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag_before = np.sqrt(grad_x_before**2 + grad_y_before**2)
    clarity_before = np.mean(grad_mag_before)
    
    grad_x_after = cv2.Sobel(enh_float, cv2.CV_64F, 1, 0, ksize=3)
    grad_y_after = cv2.Sobel(enh_float, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag_after = np.sqrt(grad_x_after**2 + grad_y_after**2)
    clarity_after = np.mean(grad_mag_after)
    clarity_improvement = ((clarity_after - clarity_before) / (clarity_before + 1e-10)) * 100
    
    # Calculate overall enhancement score
    # Weighted combination of improvements
    enhancement_score = min(100, max(0, (contrast_improvement + clarity_improvement) / 2))
    
    # Determine quality level
    if enhancement_score > 40:
        quality_level = "Excellent"
    elif enhancement_score > 20:
        quality_level = "Good"
    elif enhancement_score > 0:
        quality_level = "Fair"
    else:
        quality_level = "Poor"
    
    return {
        'contrast_before': contrast_before,
        'contrast_after': contrast_after,
        'contrast_improvement': contrast_improvement,
        'clarity_before': clarity_before,
        'clarity_after': clarity_after,
        'clarity_improvement': clarity_improvement,
        'enhancement_score': enhancement_score,
        'quality_level': quality_level
    }


def calculate_overall_quality(normalization_quality, orientation_consistency, 
                             frequency_quality=None, enhancement_quality=None):
    """
    Calculate overall enhancement quality
    
    Parameters:
    -----------
    normalization_quality : float
        Normalization quality score (0-100)
    orientation_consistency : float
        Orientation consistency score (0-100)
    frequency_quality : float, optional
        Frequency quality score (0-100)
    enhancement_quality : float, optional
        Enhancement quality score (0-100)
    
    Returns:
    --------
    dict
        Overall quality assessment
    """
    scores = [normalization_quality, orientation_consistency]
    
    if frequency_quality is not None:
        scores.append(frequency_quality)
    if enhancement_quality is not None:
        scores.append(enhancement_quality)
    
    overall_score = np.mean(scores)
    
    if overall_score > 80:
        assessment = "Excellent"
        color = "success"
    elif overall_score > 60:
        assessment = "Good"
        color = "info"
    else:
        assessment = "Fair"
        color = "warning"
    
    return {
        'overall_score': overall_score,
        'assessment': assessment,
        'color': color
    }


def generate_quality_report(original_img, normalized_img, orientation_field, 
                          target_mean, target_variance, frequency_map=None, 
                          enhanced_img=None):
    """
    Generate comprehensive quality report
    
    Parameters:
    -----------
    original_img : numpy.ndarray
        Original image
    normalized_img : numpy.ndarray
        Normalized image
    orientation_field : numpy.ndarray
        Orientation field
    target_mean : float
        Target mean value
    target_variance : float
        Target variance value
    frequency_map : numpy.ndarray, optional
        Ridge frequency map
    enhanced_img : numpy.ndarray, optional
        Gabor enhanced image
    
    Returns:
    --------
    dict
        Complete quality report
    """
    # Calculate individual metrics
    norm_quality = calculate_normalization_quality(normalized_img, target_mean, target_variance)
    orient_consistency = calculate_orientation_consistency(orientation_field)
    
    # Optional metrics
    freq_quality = None
    enh_quality = None
    
    if frequency_map is not None:
        freq_quality = calculate_frequency_quality(frequency_map)
    
    if enhanced_img is not None and normalized_img is not None:
        enh_quality = calculate_enhancement_quality(normalized_img, enhanced_img)
    
    # Calculate overall quality
    overall_quality = calculate_overall_quality(
        norm_quality['quality_score'], 
        orient_consistency['consistency_score'],
        freq_quality['quality_score'] if freq_quality else None,
        enh_quality['enhancement_score'] if enh_quality else None
    )
    
    # Original image statistics
    original_stats = {
        'mean': float(np.mean(original_img)),
        'std': float(np.std(original_img)),
        'variance': float(np.var(original_img)),
        'min': int(np.min(original_img)),
        'max': int(np.max(original_img))
    }
    
    report = {
        'original_stats': original_stats,
        'normalization': norm_quality,
        'orientation': orient_consistency,
        'overall': overall_quality
    }
    
    if freq_quality is not None:
        report['frequency'] = freq_quality
    
    if enh_quality is not None:
        report['enhancement'] = enh_quality
    
    return report
"""
Quality Metrics and Assessment Functions
Contains functions for evaluating fingerprint enhancement quality
"""

import numpy as np


def calculate_normalization_quality(normalized_img, target_mean, target_variance):
    """
    Calculate normalization quality score
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized image
    target_mean : float
        Target mean value
    target_variance : float
        Target variance value
    
    Returns:
    --------
    dict
        Quality metrics
    """
    actual_mean = np.mean(normalized_img)
    actual_variance = np.var(normalized_img)
    
    mean_error = abs(actual_mean - target_mean)
    var_error = abs(actual_variance - target_variance)
    
    # Quality score (0-100)
    quality_score = 100 - min(mean_error, 50)
    
    return {
        'quality_score': quality_score,
        'mean_error': mean_error,
        'variance_error': var_error,
        'actual_mean': actual_mean,
        'actual_variance': actual_variance
    }


def calculate_orientation_consistency(orientation_field):
    """
    Calculate orientation field consistency
    
    Parameters:
    -----------
    orientation_field : numpy.ndarray
        2D orientation field
    
    Returns:
    --------
    dict
        Consistency metrics
    """
    angle_std = np.std(orientation_field)
    angle_range = np.max(orientation_field) - np.min(orientation_field)
    
    # Consistency score (0-100)
    consistency = (1.0 - (angle_std / (np.pi/4))) * 100
    consistency = max(0, consistency)
    
    quality_level = "Excellent" if angle_std < 0.5 else \
                   "Good" if angle_std < 1.0 else "Fair"
    
    return {
        'consistency_score': consistency,
        'angular_std': angle_std,
        'angular_range': angle_range,
        'quality_level': quality_level,
        'angular_std_degrees': np.degrees(angle_std),
        'angular_range_degrees': np.degrees(angle_range)
    }


def calculate_frequency_quality(frequency_map, min_freq=0.05, max_freq=0.25):
    """
    Calculate ridge frequency quality metrics
    
    Parameters:
    -----------
    frequency_map : numpy.ndarray
        2D array of ridge frequencies
    min_freq : float
        Minimum valid frequency
    max_freq : float
        Maximum valid frequency
    
    Returns:
    --------
    dict
        Frequency quality metrics
    """
    # Calculate statistics
    mean_freq = np.mean(frequency_map)
    std_freq = np.std(frequency_map)
    min_freq_val = np.min(frequency_map)
    max_freq_val = np.max(frequency_map)
    
    # Calculate percentage of blocks within valid range
    valid_mask = (frequency_map >= min_freq) & (frequency_map <= max_freq)
    valid_percentage = np.sum(valid_mask) / frequency_map.size * 100
    
    # Consistency score based on standard deviation
    # Lower std = more consistent = higher score
    consistency_score = max(0, 100 - (std_freq / mean_freq * 100))
    
    # Overall quality score
    quality_score = (valid_percentage + consistency_score) / 2
    
    # Determine quality level
    if quality_score > 80:
        quality_level = "Excellent"
    elif quality_score > 60:
        quality_level = "Good"
    else:
        quality_level = "Fair"
    
    return {
        'mean_frequency': mean_freq,
        'std_frequency': std_freq,
        'min_frequency': min_freq_val,
        'max_frequency': max_freq_val,
        'valid_percentage': valid_percentage,
        'consistency_score': consistency_score,
        'quality_score': quality_score,
        'quality_level': quality_level
    }


def calculate_overall_quality(normalization_quality, orientation_consistency, frequency_quality=None):
    """
    Calculate overall enhancement quality
    
    Parameters:
    -----------
    normalization_quality : float
        Normalization quality score (0-100)
    orientation_consistency : float
        Orientation consistency score (0-100)
    frequency_quality : float, optional
        Frequency quality score (0-100)
    
    Returns:
    --------
    dict
        Overall quality assessment
    """
    if frequency_quality is not None:
        overall_score = (normalization_quality + orientation_consistency + frequency_quality) / 3
    else:
        overall_score = (normalization_quality + orientation_consistency) / 2
    
    if overall_score > 80:
        assessment = "Excellent"
        color = "success"
    elif overall_score > 60:
        assessment = "Good"
        color = "info"
    else:
        assessment = "Fair"
        color = "warning"
    
    return {
        'overall_score': overall_score,
        'assessment': assessment,
        'color': color
    }


def generate_quality_report(original_img, normalized_img, orientation_field, 
                          target_mean, target_variance, frequency_map=None):
    """
    Generate comprehensive quality report
    
    Parameters:
    -----------
    original_img : numpy.ndarray
        Original image
    normalized_img : numpy.ndarray
        Normalized image
    orientation_field : numpy.ndarray
        Orientation field
    target_mean : float
        Target mean value
    target_variance : float
        Target variance value
    frequency_map : numpy.ndarray, optional
        Ridge frequency map
    
    Returns:
    --------
    dict
        Complete quality report
    """
    # Calculate individual metrics
    norm_quality = calculate_normalization_quality(normalized_img, target_mean, target_variance)
    orient_consistency = calculate_orientation_consistency(orientation_field)
    
    if frequency_map is not None:
        freq_quality = calculate_frequency_quality(frequency_map)
        overall_quality = calculate_overall_quality(
            norm_quality['quality_score'], 
            orient_consistency['consistency_score'],
            freq_quality['quality_score']
        )
    else:
        freq_quality = None
        overall_quality = calculate_overall_quality(
            norm_quality['quality_score'], 
            orient_consistency['consistency_score']
        )
    
    # Original image statistics
    original_stats = {
        'mean': float(np.mean(original_img)),
        'std': float(np.std(original_img)),
        'variance': float(np.var(original_img)),
        'min': int(np.min(original_img)),
        'max': int(np.max(original_img))
    }
    
    report = {
        'original_stats': original_stats,
        'normalization': norm_quality,
        'orientation': orient_consistency,
        'overall': overall_quality
    }
    
    if freq_quality is not None:
        report['frequency'] = freq_quality
    
    return report