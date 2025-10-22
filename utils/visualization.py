"""
Visualization and Plotting Functions
Contains functions for creating plots and visualizations
"""

import matplotlib.pyplot as plt
import numpy as np
import io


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


def create_triple_comparison(original, normalized, enhanced):
    """
    Create three-panel comparison: original, normalized, enhanced
    
    Parameters:
    -----------
    original : numpy.ndarray
        Original image
    normalized : numpy.ndarray
        Normalized image
    enhanced : numpy.ndarray
        Enhanced image
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with three-panel comparison
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Original
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    mean_val = np.mean(original)
    std_val = np.std(original)
    axes[0].text(0.02, 0.98, f'μ={mean_val:.1f}\nσ={std_val:.1f}', 
                transform=axes[0].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=10)
    
    # Normalized
    axes[1].imshow(normalized, cmap='gray')
    axes[1].set_title('Normalized Image', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    mean_val = np.mean(normalized)
    std_val = np.std(normalized)
    axes[1].text(0.02, 0.98, f'μ={mean_val:.1f}\nσ={std_val:.1f}', 
                transform=axes[1].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=10)
    
    # Enhanced
    axes[2].imshow(enhanced, cmap='gray')
    axes[2].set_title('Gabor Enhanced', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    mean_val = np.mean(enhanced)
    std_val = np.std(enhanced)
    axes[2].text(0.02, 0.98, f'μ={mean_val:.1f}\nσ={std_val:.1f}', 
                transform=axes[2].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=10)
    
    plt.tight_layout()
    return fig


def visualize_gabor_kernels(orientation_field, frequency_map, num_samples=6,
                            sigma_multiplier=0.5, gamma=0.5, psi=0):
    """
    Visualize sample Gabor kernels from different regions
    
    Parameters:
    -----------
    orientation_field : numpy.ndarray
        2D orientation field
    frequency_map : numpy.ndarray
        2D frequency map
    num_samples : int
        Number of sample kernels to show
    sigma_multiplier : float
        Sigma multiplier for Gabor kernels
    gamma : float
        Spatial aspect ratio
    psi : float
        Phase offset
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with Gabor kernel gallery
    """
    from image_processing import create_gabor_kernel
    
    blocks_h, blocks_w = orientation_field.shape
    
    # Select sample positions (evenly distributed)
    positions = []
    rows = int(np.sqrt(num_samples))
    cols = int(np.ceil(num_samples / rows))
    
    for i in range(rows):
        for j in range(cols):
            if len(positions) >= num_samples:
                break
            pos_i = int((i + 0.5) * blocks_h / rows)
            pos_j = int((j + 0.5) * blocks_w / cols)
            positions.append((pos_i, pos_j))
    
    fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    if num_samples == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, (i, j) in enumerate(positions):
        theta = orientation_field[i, j]
        freq = frequency_map[i, j]
        wavelength = 1.0 / freq if freq > 0 else 10.0
        
        # Create kernel
        sigma_x = sigma_multiplier * wavelength
        sigma_y = gamma * sigma_x
        kernel = create_gabor_kernel(wavelength, theta, sigma_x, sigma_y, gamma, psi)
        
        # Display kernel
        im = axes[idx].imshow(kernel, cmap='RdBu_r', interpolation='bilinear')
        axes[idx].set_title(f'Block ({i},{j})\nθ={np.degrees(theta):.1f}° λ={wavelength:.1f}px',
                           fontsize=9)
        axes[idx].axis('off')
        plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
    
    # Hide extra subplots
    for idx in range(len(positions), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    return fig


def create_enhancement_metrics_plot(normalized_img, enhanced_img):
    """
    Create metrics comparison plot showing histograms and statistics
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized image
    enhanced_img : numpy.ndarray
        Enhanced image
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with metrics comparison
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Histogram before
    axes[0, 0].hist(normalized_img.flatten(), bins=50, alpha=0.7, 
                    color='blue', edgecolor='black')
    axes[0, 0].set_title('Normalized Image Histogram', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Pixel Intensity')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(True, alpha=0.3)
    norm_mean = np.mean(normalized_img)
    axes[0, 0].axvline(norm_mean, color='red', linestyle='--', linewidth=2,
                      label=f'Mean: {norm_mean:.1f}')
    axes[0, 0].legend()
    
    # Histogram after
    axes[0, 1].hist(enhanced_img.flatten(), bins=50, alpha=0.7,
                    color='green', edgecolor='black')
    axes[0, 1].set_title('Enhanced Image Histogram', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Pixel Intensity')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].grid(True, alpha=0.3)
    enh_mean = np.mean(enhanced_img)
    axes[0, 1].axvline(enh_mean, color='red', linestyle='--', linewidth=2,
                      label=f'Mean: {enh_mean:.1f}')
    axes[0, 1].legend()
    
    # Gradient magnitude before
    import cv2
    grad_x = cv2.Sobel(normalized_img.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(normalized_img.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3)
    grad_mag_before = np.sqrt(grad_x**2 + grad_y**2)
    
    axes[1, 0].imshow(grad_mag_before, cmap='hot')
    axes[1, 0].set_title('Gradient Magnitude (Before)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Gradient magnitude after
    grad_x = cv2.Sobel(enhanced_img.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(enhanced_img.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3)
    grad_mag_after = np.sqrt(grad_x**2 + grad_y**2)
    
    axes[1, 1].imshow(grad_mag_after, cmap='hot')
    axes[1, 1].set_title('Gradient Magnitude (After)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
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


def create_frequency_visualization(normalized_img, frequency_map, block_size):
    """
    Create ridge frequency visualization with heatmap
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized fingerprint image
    frequency_map : numpy.ndarray
        2D frequency map
    block_size : int
        Block size used for frequency estimation
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with frequency visualization
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Normalized image
    axes[0].imshow(normalized_img, cmap='gray')
    axes[0].set_title('Normalized Fingerprint', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Frequency map
    im = axes[1].imshow(frequency_map, cmap='jet', interpolation='bilinear')
    axes[1].set_title(f'Ridge Frequency Map\n(Block Size: {block_size}×{block_size})', 
                     fontsize=14, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=axes[1], shrink=0.8)
    cbar.set_label('Frequency (cycles/pixel)', rotation=270, labelpad=15)
    
    # Add statistics
    min_freq = np.min(frequency_map)
    max_freq = np.max(frequency_map)
    mean_freq = np.mean(frequency_map)
    axes[1].text(0.02, 0.98, 
                f'Range: [{min_freq:.3f}, {max_freq:.3f}]\nMean: {mean_freq:.3f}', 
                transform=axes[1].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=9)
    
    plt.tight_layout()
    return fig


def create_frequency_histogram(frequency_map):
    """
    Create histogram of frequency distribution
    
    Parameters:
    -----------
    frequency_map : numpy.ndarray
        2D frequency map
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with frequency histogram
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    
    # Flatten frequency map
    frequencies = frequency_map.flatten()
    
    # Create histogram
    n, bins, patches = ax.hist(frequencies, bins=30, alpha=0.7, color='purple', edgecolor='black')
    
    # Add mean line
    mean_freq = np.mean(frequencies)
    ax.axvline(mean_freq, color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {mean_freq:.3f}')
    
    # Add median line
    median_freq = np.median(frequencies)
    ax.axvline(median_freq, color='orange', linestyle='--', linewidth=2, 
               label=f'Median: {median_freq:.3f}')
    
    ax.set_title('Ridge Frequency Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Frequency (cycles/pixel)')
    ax.set_ylabel('Count')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def create_3d_frequency_surface(frequency_map):
    """
    Create 3D surface plot of frequency map
    
    Parameters:
    -----------
    frequency_map : numpy.ndarray
        2D frequency map
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with 3D surface plot
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Create coordinate grids
    x = np.arange(frequency_map.shape[1])
    y = np.arange(frequency_map.shape[0])
    X, Y = np.meshgrid(x, y)
    
    # Create surface plot
    surf = ax.plot_surface(X, Y, frequency_map, cmap='viridis', 
                          edgecolor='none', alpha=0.9)
    
    # Add colorbar
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, 
                label='Frequency (cycles/pixel)')
    
    # Labels
    ax.set_xlabel('Block X')
    ax.set_ylabel('Block Y')
    ax.set_zlabel('Frequency')
    ax.set_title('3D Ridge Frequency Surface', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def create_combined_orientation_frequency(normalized_img, orientation_field, 
                                         frequency_map, block_size):
    """
    Create combined visualization of orientation and frequency
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized fingerprint image
    orientation_field : numpy.ndarray
        2D orientation field
    frequency_map : numpy.ndarray
        2D frequency map
    block_size : int
        Block size used
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with combined visualization
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Original image
    axes[0].imshow(normalized_img, cmap='gray')
    axes[0].set_title('Normalized Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Orientation field
    im1 = axes[1].imshow(orientation_field, cmap='hsv', interpolation='bilinear')
    axes[1].set_title(f'Orientation Field', fontsize=12, fontweight='bold')
    cbar1 = plt.colorbar(im1, ax=axes[1], shrink=0.8)
    cbar1.set_label('Angle (rad)', rotation=270, labelpad=15)
    
    # Frequency map
    im2 = axes[2].imshow(frequency_map, cmap='jet', interpolation='bilinear')
    axes[2].set_title(f'Frequency Map', fontsize=12, fontweight='bold')
    cbar2 = plt.colorbar(im2, ax=axes[2], shrink=0.8)
    cbar2.set_label('Freq (cycles/px)', rotation=270, labelpad=15)
    
    plt.tight_layout()
    return fig


def visualize_sample_xsignatures(normalized_img, orientation_field, frequency_map, 
                                 block_size, num_samples=4):
    """
    Visualize x-signatures for sample blocks
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized fingerprint image
    orientation_field : numpy.ndarray
        2D orientation field
    frequency_map : numpy.ndarray
        2D frequency map
    block_size : int
        Block size
    num_samples : int
        Number of sample blocks to show
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with x-signature examples
    """
    from image_processing import compute_x_signature
    
    blocks_h, blocks_w = orientation_field.shape
    
    # Select sample blocks (evenly distributed)
    sample_positions = [
        (blocks_h // 3, blocks_w // 3),
        (blocks_h // 3, 2 * blocks_w // 3),
        (2 * blocks_h // 3, blocks_w // 3),
        (2 * blocks_h // 3, 2 * blocks_w // 3)
    ][:num_samples]
    
    fig, axes = plt.subplots(2, num_samples, figsize=(4*num_samples, 8))
    if num_samples == 1:
        axes = axes.reshape(2, 1)
    
    for idx, (i, j) in enumerate(sample_positions):
        # Extract block region
        y_start = i * block_size
        y_end = (i + 1) * block_size
        x_start = j * block_size
        x_end = (j + 1) * block_size
        
        # Get block
        block = normalized_img[y_start:y_end, x_start:x_end]
        orientation = orientation_field[i, j]
        frequency = frequency_map[i, j]
        
        # Show block
        axes[0, idx].imshow(block, cmap='gray')
        axes[0, idx].set_title(f'Block ({i},{j})\nFreq: {frequency:.3f}', 
                              fontsize=10)
        axes[0, idx].axis('off')
        
        # Compute and show x-signature
        x_sig = compute_x_signature(block, orientation)
        if x_sig is not None:
            axes[1, idx].plot(x_sig, 'b-', linewidth=1.5)
            axes[1, idx].set_title(f'X-Signature\nOrientation: {np.degrees(orientation):.1f}°', 
                                  fontsize=10)
            axes[1, idx].set_xlabel('Position')
            axes[1, idx].set_ylabel('Amplitude')
            axes[1, idx].grid(True, alpha=0.3)
        else:
            axes[1, idx].text(0.5, 0.5, 'No signature', 
                            ha='center', va='center', transform=axes[1, idx].transAxes)
            axes[1, idx].set_xlabel('Position')
            axes[1, idx].set_ylabel('Amplitude')
    
    plt.tight_layout()
    return fig


def fig_to_bytes(fig):
    """Convert matplotlib figure to bytes for download"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return buf.getvalue()


def create_single_image_display(img, title="Image", show_stats=True):
    """Create a single image display with optional statistics"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    ax.imshow(img, cmap='gray')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')
    
    if show_stats:
        mean_val = np.mean(img)
        std_val = np.std(img)
        ax.text(0.02, 0.98, f'μ={mean_val:.1f}\nσ={std_val:.1f}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=10)
    
    plt.tight_layout()
    return fig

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


def create_frequency_visualization(normalized_img, frequency_map, block_size):
    """
    Create ridge frequency visualization with heatmap
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized fingerprint image
    frequency_map : numpy.ndarray
        2D frequency map
    block_size : int
        Block size used for frequency estimation
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with frequency visualization
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Normalized image
    axes[0].imshow(normalized_img, cmap='gray')
    axes[0].set_title('Normalized Fingerprint', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Frequency map
    im = axes[1].imshow(frequency_map, cmap='jet', interpolation='bilinear')
    axes[1].set_title(f'Ridge Frequency Map\n(Block Size: {block_size}×{block_size})', 
                     fontsize=14, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=axes[1], shrink=0.8)
    cbar.set_label('Frequency (cycles/pixel)', rotation=270, labelpad=15)
    
    # Add statistics
    min_freq = np.min(frequency_map)
    max_freq = np.max(frequency_map)
    mean_freq = np.mean(frequency_map)
    axes[1].text(0.02, 0.98, 
                f'Range: [{min_freq:.3f}, {max_freq:.3f}]\nMean: {mean_freq:.3f}', 
                transform=axes[1].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=9)
    
    plt.tight_layout()
    return fig


def create_frequency_histogram(frequency_map):
    """
    Create histogram of frequency distribution
    
    Parameters:
    -----------
    frequency_map : numpy.ndarray
        2D frequency map
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with frequency histogram
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    
    # Flatten frequency map
    frequencies = frequency_map.flatten()
    
    # Create histogram
    n, bins, patches = ax.hist(frequencies, bins=30, alpha=0.7, color='purple', edgecolor='black')
    
    # Add mean line
    mean_freq = np.mean(frequencies)
    ax.axvline(mean_freq, color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {mean_freq:.3f}')
    
    # Add median line
    median_freq = np.median(frequencies)
    ax.axvline(median_freq, color='orange', linestyle='--', linewidth=2, 
               label=f'Median: {median_freq:.3f}')
    
    ax.set_title('Ridge Frequency Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Frequency (cycles/pixel)')
    ax.set_ylabel('Count')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def create_3d_frequency_surface(frequency_map):
    """
    Create 3D surface plot of frequency map
    
    Parameters:
    -----------
    frequency_map : numpy.ndarray
        2D frequency map
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with 3D surface plot
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Create coordinate grids
    x = np.arange(frequency_map.shape[1])
    y = np.arange(frequency_map.shape[0])
    X, Y = np.meshgrid(x, y)
    
    # Create surface plot
    surf = ax.plot_surface(X, Y, frequency_map, cmap='viridis', 
                          edgecolor='none', alpha=0.9)
    
    # Add colorbar
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, 
                label='Frequency (cycles/pixel)')
    
    # Labels
    ax.set_xlabel('Block X')
    ax.set_ylabel('Block Y')
    ax.set_zlabel('Frequency')
    ax.set_title('3D Ridge Frequency Surface', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def create_combined_orientation_frequency(normalized_img, orientation_field, 
                                         frequency_map, block_size):
    """
    Create combined visualization of orientation and frequency
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized fingerprint image
    orientation_field : numpy.ndarray
        2D orientation field
    frequency_map : numpy.ndarray
        2D frequency map
    block_size : int
        Block size used
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with combined visualization
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Original image
    axes[0].imshow(normalized_img, cmap='gray')
    axes[0].set_title('Normalized Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Orientation field
    im1 = axes[1].imshow(orientation_field, cmap='hsv', interpolation='bilinear')
    axes[1].set_title(f'Orientation Field', fontsize=12, fontweight='bold')
    cbar1 = plt.colorbar(im1, ax=axes[1], shrink=0.8)
    cbar1.set_label('Angle (rad)', rotation=270, labelpad=15)
    
    # Frequency map
    im2 = axes[2].imshow(frequency_map, cmap='jet', interpolation='bilinear')
    axes[2].set_title(f'Frequency Map', fontsize=12, fontweight='bold')
    cbar2 = plt.colorbar(im2, ax=axes[2], shrink=0.8)
    cbar2.set_label('Freq (cycles/px)', rotation=270, labelpad=15)
    
    plt.tight_layout()
    return fig


def visualize_sample_xsignatures(normalized_img, orientation_field, frequency_map, 
                                 block_size, num_samples=4):
    """
    Visualize x-signatures for sample blocks
    
    Parameters:
    -----------
    normalized_img : numpy.ndarray
        Normalized fingerprint image
    orientation_field : numpy.ndarray
        2D orientation field
    frequency_map : numpy.ndarray
        2D frequency map
    block_size : int
        Block size
    num_samples : int
        Number of sample blocks to show
    
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with x-signature examples
    """
    from image_processing import compute_x_signature
    
    blocks_h, blocks_w = orientation_field.shape
    
    # Select sample blocks (evenly distributed)
    sample_positions = [
        (blocks_h // 3, blocks_w // 3),
        (blocks_h // 3, 2 * blocks_w // 3),
        (2 * blocks_h // 3, blocks_w // 3),
        (2 * blocks_h // 3, 2 * blocks_w // 3)
    ][:num_samples]
    
    fig, axes = plt.subplots(2, num_samples, figsize=(4*num_samples, 8))
    if num_samples == 1:
        axes = axes.reshape(2, 1)
    
    for idx, (i, j) in enumerate(sample_positions):
        # Extract block region
        y_start = i * block_size
        y_end = (i + 1) * block_size
        x_start = j * block_size
        x_end = (j + 1) * block_size
        
        # Get block
        block = normalized_img[y_start:y_end, x_start:x_end]
        orientation = orientation_field[i, j]
        frequency = frequency_map[i, j]
        
        # Show block
        axes[0, idx].imshow(block, cmap='gray')
        axes[0, idx].set_title(f'Block ({i},{j})\nFreq: {frequency:.3f}', 
                              fontsize=10)
        axes[0, idx].axis('off')
        
        # Compute and show x-signature
        x_sig = compute_x_signature(block, orientation)
        if x_sig is not None:
            axes[1, idx].plot(x_sig, 'b-', linewidth=1.5)
            axes[1, idx].set_title(f'X-Signature\nOrientation: {np.degrees(orientation):.1f}°', 
                                  fontsize=10)
            axes[1, idx].set_xlabel('Position')
            axes[1, idx].set_ylabel('Amplitude')
            axes[1, idx].grid(True, alpha=0.3)
        else:
            axes[1, idx].text(0.5, 0.5, 'No signature', 
                            ha='center', va='center', transform=axes[1, idx].transAxes)
            axes[1, idx].set_xlabel('Position')
            axes[1, idx].set_ylabel('Amplitude')
    
    plt.tight_layout()
    return fig


def fig_to_bytes(fig):
    """Convert matplotlib figure to bytes for download"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return buf.getvalue()


def create_single_image_display(img, title="Image", show_stats=True):
    """Create a single image display with optional statistics"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    ax.imshow(img, cmap='gray')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')
    
    if show_stats:
        mean_val = np.mean(img)
        std_val = np.std(img)
        ax.text(0.02, 0.98, f'μ={mean_val:.1f}\nσ={std_val:.1f}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                fontsize=10)
    
    plt.tight_layout()
    return fig