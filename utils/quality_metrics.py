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