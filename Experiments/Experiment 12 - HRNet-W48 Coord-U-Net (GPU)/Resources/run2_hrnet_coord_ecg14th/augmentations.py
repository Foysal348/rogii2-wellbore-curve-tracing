"""
Training Augmentations for ECG Image Digitization
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Union, List
import random
import threading
import os


# =============================================================================
# Perlin Noise Cache (for faster augmentation)
# =============================================================================

# Global cache storage (shared across instances in same process)
_PERLIN_CACHE_STORAGE = {}
_PERLIN_CACHE_INITIALIZED = set()
_PERLIN_MMAP_PATH = None  # Path to memory-mapped cache file


def _get_perlin_mmap_path(shape: tuple, cache_size: int) -> str:
    """Get path to the memory-mapped Perlin cache file."""
    import tempfile
    import hashlib
    # Create a deterministic filename based on shape and cache_size
    key = f"perlin_{shape[0]}_{shape[1]}_{cache_size}"
    hash_str = hashlib.md5(key.encode()).hexdigest()[:8]
    return f"/tmp/perlin_cache_{hash_str}.npy"


class PerlinNoiseCache:
    """
    Pre-computed cache of Perlin noise maps for faster augmentation.
    
    Instead of generating expensive fractal noise on-the-fly, this class
    pre-computes a pool of noise maps that can be randomly transformed
    (flipped, rotated) to provide variety while being much faster.
    
    IMPORTANT: Call prewarm_perlin_cache() in the main process BEFORE
    creating DataLoader to avoid each worker computing the cache.
    
    Uses memory-mapped files for sharing across DataLoader workers.
    """
    
    def __init__(
        self,
        shape: Tuple[int, int],
        cache_size: int = 32,
        octaves: int = 4,
    ):
        """
        Args:
            shape: (H, W) shape of noise maps to generate
            cache_size: number of noise maps to pre-compute
            octaves: number of octaves for fractal noise
        """
        self.shape = shape
        self.cache_size = cache_size
        self.octaves = octaves
        self._key = (shape, cache_size, octaves)
        self._mmap_path = _get_perlin_mmap_path(shape, cache_size)
        self._mmap_cache = None  # Loaded memory-mapped array
    
    def _ensure_initialized(self):
        """Initialize cache if not already done."""
        global _PERLIN_CACHE_STORAGE, _PERLIN_CACHE_INITIALIZED
        
        # First check if we can load from memory-mapped file (fastest for workers)
        if self._mmap_cache is None and os.path.exists(self._mmap_path):
            try:
                self._mmap_cache = np.load(self._mmap_path, mmap_mode='r')
                if self._mmap_cache.shape[0] >= self.cache_size:
                    _PERLIN_CACHE_INITIALIZED.add(self._key)
                    return
            except Exception as e:
                import warnings
                warnings.warn(f"Failed to load Perlin mmap cache: {e}")
                self._mmap_cache = None
        
        if self._key in _PERLIN_CACHE_INITIALIZED:
            return
        
        # Only print once per process for this shape
        pid = os.getpid()
        print(f"[PerlinNoiseCache pid={pid}] Computing {self.cache_size} noise maps of shape {self.shape}...")
        
        cache = []
        for i in range(self.cache_size):
            noise = generate_fractal_noise_2d(
                self.shape,
                octaves=self.octaves,
                seed=i * 12345,  # Deterministic for reproducibility
            )
            cache.append(noise.astype(np.float32))
        
        cache_array = np.stack(cache, axis=0)
        _PERLIN_CACHE_STORAGE[self._key] = cache_array
        _PERLIN_CACHE_INITIALIZED.add(self._key)
        
        # Save to memory-mapped file for workers to use
        try:
            np.save(self._mmap_path, cache_array)
            print(f"[PerlinNoiseCache pid={pid}] Cache saved to {self._mmap_path} for worker sharing")
        except Exception as e:
            import warnings
            warnings.warn(f"Failed to save Perlin mmap cache: {e}")
        
        print(f"[PerlinNoiseCache pid={pid}] Cache ready with {len(cache)} maps.")
    
    def get_noise(self, intensity: float = 0.1) -> np.ndarray:
        """
        Get a noise map from the cache with random transformations.
        
        Applies random flips and 90-degree rotations for variety.
        
        Args:
            intensity: scaling factor for the noise
            
        Returns:
            noise: (H, W) array scaled by intensity
        """
        self._ensure_initialized()
        
        # Use memory-mapped cache if available (for workers), else in-memory
        if self._mmap_cache is not None:
            cache = self._mmap_cache
        else:
            cache = _PERLIN_CACHE_STORAGE.get(self._key)
            if cache is None:
                raise RuntimeError("Perlin cache not initialized")
        
        # Select random cached noise
        idx = random.randint(0, len(cache) - 1)
        noise = cache[idx].copy()
        
        # Random transformations for variety
        # Horizontal flip
        if random.random() > 0.5:
            noise = np.fliplr(noise)
        
        # Vertical flip
        if random.random() > 0.5:
            noise = np.flipud(noise)
        
        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            noise = np.rot90(noise, k)
            # Resize back to original shape if needed (after rotation)
            if noise.shape != self.shape:
                noise = cv2.resize(noise, (self.shape[1], self.shape[0]), 
                                   interpolation=cv2.INTER_LINEAR)
        
        return noise * intensity
    
    @classmethod
    def get_instance(
        cls,
        shape: Tuple[int, int],
        cache_size: int = 32,
        octaves: int = 4,
    ) -> 'PerlinNoiseCache':
        """
        Get a cache instance for the given shape.
        """
        return cls(shape, cache_size, octaves)


def prewarm_perlin_cache(
    shape: Tuple[int, int],
    cache_size: int = 32,
    octaves: int = 4,
) -> None:
    """
    Pre-warm the Perlin noise cache in the main process.
    
    Call this BEFORE creating DataLoader to ensure workers can load
    the already-computed cache from a memory-mapped file.
    
    Safe for concurrent calls from multiple DDP ranks - uses file locking.
    
    Args:
        shape: (H, W) shape of noise maps (should match model_input_size)
        cache_size: number of noise maps to pre-compute
        octaves: number of octaves for fractal noise
    """
    import fcntl
    
    mmap_path = _get_perlin_mmap_path(shape, cache_size)
    lock_path = mmap_path + ".lock"
    pid = os.getpid()
    
    # Use file locking to coordinate between DDP ranks
    try:
        # Create lock file
        lock_fd = open(lock_path, 'w')
        
        # Try to acquire exclusive lock (non-blocking)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            got_lock = True
        except BlockingIOError:
            # Another process has the lock, wait for it
            print(f"[prewarm_perlin_cache pid={pid}] Waiting for another process to finish...")
            fcntl.flock(lock_fd, fcntl.LOCK_EX)  # Blocking wait
            got_lock = True
        
        # Check if cache already exists and is valid
        if os.path.exists(mmap_path):
            try:
                existing = np.load(mmap_path, mmap_mode='r')
                if existing.shape[0] >= cache_size:
                    print(f"[prewarm_perlin_cache pid={pid}] Cache already exists, loading from mmap")
                    # Just ensure it's in our local cache
                    cache = PerlinNoiseCache(shape, cache_size, octaves)
                    cache._ensure_initialized()
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    lock_fd.close()
                    return
            except Exception:
                pass  # Cache file is invalid, recompute
            
            # Remove stale/invalid cache
            try:
                os.remove(mmap_path)
                print(f"[prewarm_perlin_cache pid={pid}] Removed stale cache: {mmap_path}")
            except Exception:
                pass
        
        # Compute cache
        cache = PerlinNoiseCache(shape, cache_size, octaves)
        cache._ensure_initialized()
        print(f"[prewarm_perlin_cache pid={pid}] Cache pre-warmed for shape {shape}")
        
        # Release lock
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()
        
    except Exception as e:
        print(f"[prewarm_perlin_cache pid={pid}] Warning: lock handling failed: {e}")
        # Fallback: just compute without locking
        cache = PerlinNoiseCache(shape, cache_size, octaves)
        cache._ensure_initialized()
        print(f"[prewarm_perlin_cache pid={pid}] Cache pre-warmed for shape {shape} (no lock)")






# =============================================================================
# Perlin Noise Implementation
# =============================================================================

def _fade(t: np.ndarray) -> np.ndarray:
    """Perlin fade function: 6t^5 - 15t^4 + 10t^3"""
    return t * t * t * (t * (t * 6 - 15) + 10)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear interpolation"""
    return a + t * (b - a)


def generate_perlin_noise_2d(
    shape: Tuple[int, int],
    res: Tuple[int, int] = (4, 4),
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate 2D Perlin noise using a simpler, more robust approach.
    
    This implementation generates noise at a lower resolution that's 
    guaranteed to tile properly, then upscales to the target shape.
    
    Args:
        shape: (H, W) output shape
        res: (res_y, res_x) resolution of the noise grid
        seed: optional random seed for reproducibility
    
    Returns:
        noise: (H, W) array with values in [-1, 1]
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Ensure res divides evenly for the internal computation
    # We'll work at a resolution that's a multiple of res, then resize
    internal_h = res[0] * (shape[0] // res[0] + 1)
    internal_w = res[1] * (shape[1] // res[1] + 1)
    
    d = (internal_h // res[0], internal_w // res[1])
    
    # Random gradients at grid points
    angles = 2 * np.pi * np.random.rand(res[0] + 1, res[1] + 1)
    gradients = np.stack([np.cos(angles), np.sin(angles)], axis=-1)  # (res+1, res+1, 2)
    
    # Create coordinate grid
    y = np.linspace(0, res[0], internal_h, endpoint=False)
    x = np.linspace(0, res[1], internal_w, endpoint=False)
    
    # Integer and fractional parts
    yi = y.astype(int)
    xi = x.astype(int)
    yf = y - yi
    xf = x - xi
    
    # Create meshgrid
    yi_grid, xi_grid = np.meshgrid(yi, xi, indexing='ij')
    yf_grid, xf_grid = np.meshgrid(yf, xf, indexing='ij')
    
    # Get gradients at 4 corners for each point
    g00 = gradients[yi_grid, xi_grid]
    g10 = gradients[yi_grid + 1, xi_grid]
    g01 = gradients[yi_grid, xi_grid + 1]
    g11 = gradients[yi_grid + 1, xi_grid + 1]
    
    # Compute dot products
    n00 = g00[:, :, 0] * xf_grid + g00[:, :, 1] * yf_grid
    n10 = g10[:, :, 0] * xf_grid + g10[:, :, 1] * (yf_grid - 1)
    n01 = g01[:, :, 0] * (xf_grid - 1) + g01[:, :, 1] * yf_grid
    n11 = g11[:, :, 0] * (xf_grid - 1) + g11[:, :, 1] * (yf_grid - 1)
    
    # Fade curves
    u = _fade(xf_grid)
    v = _fade(yf_grid)
    
    # Bilinear interpolation
    nx0 = _lerp(n00, n01, u)
    nx1 = _lerp(n10, n11, u)
    noise = _lerp(nx0, nx1, v)
    
    # Resize to target shape
    if noise.shape != shape:
        noise = cv2.resize(noise.astype(np.float32), (shape[1], shape[0]), 
                          interpolation=cv2.INTER_LINEAR)
    
    return noise


def generate_fractal_noise_2d(
    shape: Tuple[int, int],
    octaves: int = 4,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    base_res: Tuple[int, int] = (4, 4),
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate fractal (multi-octave) Perlin noise.
    
    This creates more natural-looking noise by combining multiple
    Perlin noise layers at different frequencies.
    
    Args:
        shape: (H, W) output shape
        octaves: number of noise layers to combine
        persistence: amplitude decay per octave (0.5 = halve each octave)
        lacunarity: frequency multiplier per octave (2.0 = double each octave)
        base_res: base resolution for first octave
        seed: optional random seed
    
    Returns:
        noise: (H, W) array with values in [-1, 1]
    """
    if seed is not None:
        np.random.seed(seed)
    
    noise = np.zeros(shape)
    amplitude = 1.0
    frequency = 1.0
    max_amplitude = 0.0
    
    for i in range(octaves):
        res = (int(base_res[0] * frequency), int(base_res[1] * frequency))
        # Ensure res is at least (2, 2) and doesn't exceed shape
        res = (max(2, min(res[0], shape[0] // 2)), max(2, min(res[1], shape[1] // 2)))
        
        octave_noise = generate_perlin_noise_2d(shape, res)
        noise += amplitude * octave_noise
        
        max_amplitude += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    # Normalize to [-1, 1]
    noise = noise / max_amplitude
    return noise


def apply_perlin_noise(
    image: np.ndarray,
    intensity: float = 0.1,
    octaves: int = 4,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply Perlin noise to an image.
    
    Args:
        image: (H, W, C) RGB image, uint8 [0, 255] or float [0, 1]
        intensity: noise intensity (0.0 = no noise, 0.2 = moderate)
        octaves: number of noise octaves for fractal noise
        seed: optional random seed
    
    Returns:
        noised_image: same shape and dtype as input
    """
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img_float = image.astype(np.float32) / 255.0
    else:
        img_float = image.astype(np.float32)
    
    # Generate Perlin noise
    noise = generate_fractal_noise_2d((H, W), octaves=octaves, seed=seed)
    
    # Expand to 3 channels if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        noise = np.stack([noise, noise, noise], axis=-1)
    
    # Apply noise
    noised = img_float + intensity * noise.astype(np.float32)
    noised = np.clip(noised, 0, 1)
    
    if is_uint8:
        return (noised * 255).astype(np.uint8)
    return noised


# =============================================================================
# Texture Noise
# =============================================================================

def generate_texture_noise(
    shape: Tuple[int, int],
    pattern_type: str = 'grid',
    intensity: float = 0.1,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate structured texture noise (grid patterns, lines, etc.)
    
    This is designed to make the model robust to grid-like artifacts
    that might appear in ECG images.
    
    Args:
        shape: (H, W) output shape
        pattern_type: 'grid', 'horizontal', 'vertical', 'random'
        intensity: noise intensity
        seed: optional random seed
    
    Returns:
        noise: (H, W) array
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    H, W = shape
    noise = np.zeros((H, W), dtype=np.float32)
    
    if pattern_type == 'grid':
        # Random grid pattern
        spacing_h = random.randint(20, 60)
        spacing_w = random.randint(20, 60)
        thickness = random.randint(1, 3)
        
        for i in range(0, H, spacing_h):
            noise[max(0, i-thickness):min(H, i+thickness), :] = intensity
        for j in range(0, W, spacing_w):
            noise[:, max(0, j-thickness):min(W, j+thickness)] = intensity
    
    elif pattern_type == 'horizontal':
        spacing = random.randint(30, 80)
        thickness = random.randint(1, 3)
        for i in range(random.randint(0, spacing), H, spacing):
            noise[max(0, i-thickness):min(H, i+thickness), :] = intensity
    
    elif pattern_type == 'vertical':
        spacing = random.randint(30, 80)
        thickness = random.randint(1, 3)
        for j in range(random.randint(0, spacing), W, spacing):
            noise[:, max(0, j-thickness):min(W, j+thickness)] = intensity
    
    elif pattern_type == 'random':
        # Random sparse noise
        mask = np.random.random((H, W)) < 0.01
        noise[mask] = intensity * (np.random.random(mask.sum()) * 2 - 1)
    
    # Add slight blur to make it more natural
    noise = cv2.GaussianBlur(noise, (3, 3), 0)
    
    return noise


def apply_texture_noise(
    image: np.ndarray,
    intensity: float = 0.05,
    pattern_type: str = 'random',
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply texture noise to an image.
    
    Args:
        image: (H, W, C) RGB image
        intensity: noise intensity
        pattern_type: 'grid', 'horizontal', 'vertical', 'random'
        seed: optional random seed
    
    Returns:
        noised_image: same shape and dtype as input
    """
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img_float = image.astype(np.float32) / 255.0
    else:
        img_float = image.astype(np.float32)
    
    noise = generate_texture_noise((H, W), pattern_type, intensity, seed)
    
    if len(image.shape) == 3:
        noise = np.stack([noise, noise, noise], axis=-1)
    
    noised = img_float + noise
    noised = np.clip(noised, 0, 1)
    
    if is_uint8:
        return (noised * 255).astype(np.uint8)
    return noised


# =============================================================================
# Perspective Warp
# =============================================================================

def apply_perspective_warp(
    image: np.ndarray,
    max_warp: float = 0.05,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply random perspective transformation.
    
    Args:
        image: (H, W, C) RGB image
        max_warp: maximum perspective distortion (0.05 = 5% of image size)
        seed: optional random seed
    
    Returns:
        warped_image: same shape as input
    """
    if seed is not None:
        np.random.seed(seed)
    
    H, W = image.shape[:2]
    
    # Source points (corners)
    src_pts = np.float32([
        [0, 0],
        [W, 0],
        [W, H],
        [0, H]
    ])
    
    # Randomly perturb destination points
    max_shift = max_warp * min(H, W)
    dst_pts = src_pts.copy()
    for i in range(4):
        dst_pts[i, 0] += np.random.uniform(-max_shift, max_shift)
        dst_pts[i, 1] += np.random.uniform(-max_shift, max_shift)
    
    # Compute perspective transform
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    
    return warped


# =============================================================================
# Color Jittering
# =============================================================================

def apply_color_jitter(
    image: np.ndarray,
    brightness: float = 0.1,
    contrast: float = 0.1,
    saturation: float = 0.1,
    hue: float = 0.05,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply color jittering (brightness, contrast, saturation, hue).
    
    Args:
        image: (H, W, C) RGB image, uint8 [0, 255]
        brightness: max brightness adjustment
        contrast: max contrast adjustment
        saturation: max saturation adjustment
        hue: max hue adjustment (in 0-1 scale, 0.05 = 18 degrees)
        seed: optional random seed
    
    Returns:
        jittered_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    is_uint8 = image.dtype == np.uint8
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    # Brightness
    if brightness > 0:
        delta = random.uniform(-brightness, brightness)
        img = img + delta
    
    # Contrast
    if contrast > 0:
        factor = random.uniform(1 - contrast, 1 + contrast)
        mean = img.mean()
        img = (img - mean) * factor + mean
    
    # Saturation and Hue (convert to HSV)
    if saturation > 0 or hue > 0:
        img_clipped = np.clip(img, 0, 1)
        hsv = cv2.cvtColor((img_clipped * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        
        # Saturation
        if saturation > 0:
            factor = random.uniform(1 - saturation, 1 + saturation)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
        
        # Hue
        if hue > 0:
            delta = random.uniform(-hue, hue) * 180  # HSV hue is 0-180 in OpenCV
            hsv[:, :, 0] = (hsv[:, :, 0] + delta) % 180
        
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    
    img = np.clip(img, 0, 1)
    
    if is_uint8:
        return (img * 255).astype(np.uint8)
    return img


# =============================================================================
# Random Rotation
# =============================================================================

def apply_random_rotation(
    image: np.ndarray,
    max_angle: float = 5.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply random rotation around image center.
    
    Args:
        image: (H, W, C) image
        max_angle: maximum rotation in degrees
        seed: optional random seed
    
    Returns:
        rotated_image: same shape as input
    """
    if seed is not None:
        np.random.seed(seed)
    
    H, W = image.shape[:2]
    angle = np.random.uniform(-max_angle, max_angle)
    
    center = (W / 2, H / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    
    return rotated


# =============================================================================
# Additional Augmentations (Phase 2 - Non-geometric)
# =============================================================================

def apply_gaussian_blur(
    image: np.ndarray,
    sigma: float = 1.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply Gaussian blur to simulate low-quality scans.
    
    Args:
        image: (H, W, C) RGB image
        sigma: Gaussian kernel standard deviation
        seed: optional random seed
    
    Returns:
        blurred_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Kernel size should be odd and cover ~3 sigma
    ksize = int(np.ceil(sigma * 3) * 2 + 1)
    if ksize % 2 == 0:
        ksize += 1
    ksize = max(3, ksize)
    
    blurred = cv2.GaussianBlur(image, (ksize, ksize), sigma)
    return blurred


def apply_jpeg_artifacts(
    image: np.ndarray,
    quality: int = 50,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply JPEG compression artifacts to simulate lossy compression.
    
    Args:
        image: (H, W, C) RGB image, uint8
        quality: JPEG quality (1-100, lower = more artifacts)
        seed: optional random seed
    
    Returns:
        compressed_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Encode to JPEG bytes and decode back
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    
    # OpenCV expects BGR, but we have RGB
    if len(image.shape) == 3 and image.shape[2] == 3:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        _, encoded = cv2.imencode('.jpg', bgr, encode_param)
        decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        result = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    else:
        _, encoded = cv2.imencode('.jpg', image, encode_param)
        result = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    
    return result


def apply_shadow_overlay(
    image: np.ndarray,
    intensity: float = 0.3,
    direction: Optional[str] = None,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply shadow gradient overlay to simulate uneven lighting.
    
    Args:
        image: (H, W, C) RGB image
        intensity: shadow darkness (0-1)
        direction: 'left', 'right', 'top', 'bottom', or None for random
        seed: optional random seed
    
    Returns:
        shadowed_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    # Choose direction
    if direction is None:
        direction = random.choice(['left', 'right', 'top', 'bottom', 
                                   'top_left', 'top_right', 'bottom_left', 'bottom_right'])
    
    # Create gradient mask
    if direction == 'left':
        gradient = np.linspace(1 - intensity, 1, W).reshape(1, W)
    elif direction == 'right':
        gradient = np.linspace(1, 1 - intensity, W).reshape(1, W)
    elif direction == 'top':
        gradient = np.linspace(1 - intensity, 1, H).reshape(H, 1)
    elif direction == 'bottom':
        gradient = np.linspace(1, 1 - intensity, H).reshape(H, 1)
    elif direction == 'top_left':
        gx = np.linspace(1 - intensity * 0.7, 1, W)
        gy = np.linspace(1 - intensity * 0.7, 1, H)
        gradient = np.outer(gy, gx)
    elif direction == 'top_right':
        gx = np.linspace(1, 1 - intensity * 0.7, W)
        gy = np.linspace(1 - intensity * 0.7, 1, H)
        gradient = np.outer(gy, gx)
    elif direction == 'bottom_left':
        gx = np.linspace(1 - intensity * 0.7, 1, W)
        gy = np.linspace(1, 1 - intensity * 0.7, H)
        gradient = np.outer(gy, gx)
    else:  # bottom_right
        gx = np.linspace(1, 1 - intensity * 0.7, W)
        gy = np.linspace(1, 1 - intensity * 0.7, H)
        gradient = np.outer(gy, gx)
    
    # Broadcast to full image size
    if gradient.ndim == 1:
        gradient = gradient.reshape(-1, 1) if len(gradient) == H else gradient.reshape(1, -1)
    
    if len(image.shape) == 3:
        gradient = np.expand_dims(gradient, axis=-1)
    
    result = img * gradient
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


def apply_gaussian_noise(
    image: np.ndarray,
    std: float = 0.05,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Add Gaussian noise to simulate scanner noise.
    
    Args:
        image: (H, W, C) RGB image
        std: standard deviation of noise (relative to [0,1] scale)
        seed: optional random seed
    
    Returns:
        noisy_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
    
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    noise = np.random.randn(*img.shape).astype(np.float32) * std
    result = np.clip(img + noise, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


def apply_paper_texture(
    image: np.ndarray,
    intensity: float = 0.1,
    scale: int = 4,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Add paper-like texture overlay.
    
    Args:
        image: (H, W, C) RGB image
        intensity: texture visibility (0-1)
        scale: scale factor for texture generation (larger = coarser)
        seed: optional random seed
    
    Returns:
        textured_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
    
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    # Generate coarse noise and upscale for paper-like texture
    small_h, small_w = H // scale, W // scale
    if small_h < 2:
        small_h = 2
    if small_w < 2:
        small_w = 2
    
    noise_small = np.random.randn(small_h, small_w).astype(np.float32)
    noise_small = cv2.GaussianBlur(noise_small, (3, 3), 1.0)
    
    # Upscale to full resolution
    paper = cv2.resize(noise_small, (W, H), interpolation=cv2.INTER_LINEAR)
    
    # Normalize to [-1, 1] and scale by intensity
    paper = (paper - paper.mean()) / (paper.std() + 1e-6)
    paper = np.clip(paper, -3, 3) / 3  # Clip extreme values
    paper = paper * intensity
    
    if len(image.shape) == 3:
        paper = np.expand_dims(paper, axis=-1)
    
    # Apply as multiplicative blend (like paper absorption)
    result = img * (1 + paper)
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


# =============================================================================
# Phase 3 Augmentations: Segment-Specific Degradations
# =============================================================================

def apply_grayscale_conversion(
    image: np.ndarray,
    keep_channels: bool = True,
    add_tint: bool = False,
    tint_color: Optional[Tuple[float, float, float]] = None,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Convert image to grayscale (simulating B&W scans for segments 0004, 0012).
    
    Args:
        image: (H, W, C) RGB image, uint8
        keep_channels: If True, output is still 3-channel (grayscale replicated)
        add_tint: If True, add slight color tint (aged paper look)
        tint_color: Optional RGB tint (0-1 scale), random if None
        seed: optional random seed
    
    Returns:
        grayscale_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    # Convert to grayscale using luminance weights
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    
    if keep_channels:
        result = np.stack([gray, gray, gray], axis=-1)
    else:
        result = gray
    
    # Add optional color tint (aged/sepia-like effect)
    if add_tint and len(result.shape) == 3:
        if tint_color is None:
            # Random warm tint (yellowed paper)
            tint_color = (
                1.0 + random.uniform(0, 0.08),   # R: slightly boosted
                1.0 + random.uniform(0, 0.04),   # G: slightly boosted
                1.0 - random.uniform(0, 0.05),   # B: slightly reduced
            )
        result = result * np.array(tint_color)
    
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


def apply_vignetting(
    image: np.ndarray,
    intensity: float = 0.3,
    radius: float = 0.8,
    center: Optional[Tuple[float, float]] = None,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply vignetting effect (darker corners) to simulate camera lens distortion.
    
    Common in mobile phone photos (segments 0005, 0006).
    
    Args:
        image: (H, W, C) RGB image
        intensity: How dark the corners get (0-1)
        radius: Vignette radius (0.5 = strong central focus, 1.0 = subtle)
        center: Vignette center as (y_frac, x_frac), random offset if None
        seed: optional random seed
    
    Returns:
        vignetted_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    # Vignette center (slight random offset for realism)
    if center is None:
        cy = 0.5 + random.uniform(-0.05, 0.05)
        cx = 0.5 + random.uniform(-0.05, 0.05)
    else:
        cy, cx = center
    
    # Create distance field from center
    y = np.linspace(0, 1, H)
    x = np.linspace(0, 1, W)
    xx, yy = np.meshgrid(x, y)
    
    # Elliptical distance (accounts for aspect ratio)
    dist = np.sqrt(((xx - cx) ** 2) + ((yy - cy) ** 2))
    
    # Vignette mask: 1 at center, decreases toward edges
    vignette = 1 - intensity * np.clip((dist / radius) ** 2, 0, 1)
    
    if len(image.shape) == 3:
        vignette = np.expand_dims(vignette, axis=-1)
    
    result = img * vignette
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


def apply_moire_pattern(
    image: np.ndarray,
    intensity: float = 0.1,
    frequency: float = 0.02,
    angle: Optional[float] = None,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply Moiré pattern to simulate interference from photographing screens.
    
    Common when taking photos of ECGs displayed on laptop screens (segment 0006).
    
    Args:
        image: (H, W, C) RGB image
        intensity: Pattern visibility (0-1)
        frequency: Wave frequency (cycles per pixel)
        angle: Pattern angle in degrees, random if None
        seed: optional random seed
    
    Returns:
        moire_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    # Random angle if not specified
    if angle is None:
        angle = random.uniform(0, 180)
    
    angle_rad = np.deg2rad(angle)
    
    # Create coordinate grids
    y = np.arange(H)
    x = np.arange(W)
    xx, yy = np.meshgrid(x, y)
    
    # Rotated coordinates for angled pattern
    u = xx * np.cos(angle_rad) + yy * np.sin(angle_rad)
    
    # Create Moiré pattern (combination of two frequencies)
    freq1 = frequency
    freq2 = frequency * 1.1  # Slightly different frequency creates interference
    
    pattern1 = np.sin(2 * np.pi * freq1 * u)
    pattern2 = np.sin(2 * np.pi * freq2 * u)
    
    # Combine patterns for Moiré effect
    moire = (pattern1 + pattern2) / 2.0 * intensity
    
    if len(image.shape) == 3:
        moire = np.expand_dims(moire, axis=-1)
    
    result = img + moire
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


def apply_screen_glare(
    image: np.ndarray,
    intensity: float = 0.3,
    num_spots: int = 1,
    spot_size_range: Tuple[float, float] = (0.1, 0.3),
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply screen glare/reflection spots to simulate photographing displays.
    
    Common when taking photos of ECGs on screens (segment 0006).
    
    Args:
        image: (H, W, C) RGB image
        intensity: Glare brightness (0-1)
        num_spots: Number of glare spots
        spot_size_range: (min, max) size as fraction of image dimension
        seed: optional random seed
    
    Returns:
        glared_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    glare_mask = np.zeros((H, W), dtype=np.float32)
    
    for _ in range(num_spots):
        # Random position (more likely in center/upper portion)
        cy = random.uniform(0.2, 0.7) * H
        cx = random.uniform(0.2, 0.8) * W
        
        # Random elliptical size
        size_frac = random.uniform(*spot_size_range)
        ry = size_frac * H * random.uniform(0.5, 1.5)
        rx = size_frac * W * random.uniform(0.5, 1.5)
        
        # Create elliptical glare spot
        y = np.arange(H)
        x = np.arange(W)
        xx, yy = np.meshgrid(x, y)
        
        # Elliptical distance
        dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        
        # Soft falloff glare
        spot = np.exp(-dist * 2) * intensity * random.uniform(0.7, 1.0)
        glare_mask = np.maximum(glare_mask, spot)
    
    if len(image.shape) == 3:
        glare_mask = np.expand_dims(glare_mask, axis=-1)
    
    # Additive blend (glare adds brightness)
    result = img + glare_mask
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


def apply_water_stain(
    image: np.ndarray,
    intensity: float = 0.4,
    num_stains: int = 2,
    stain_size_range: Tuple[float, float] = (0.05, 0.2),
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply water stain marks to simulate soaked/stained paper.
    
    Common in segment 0009 (stained and soaked printed ECGs).
    
    Args:
        image: (H, W, C) RGB image
        intensity: Stain visibility (0-1)
        num_stains: Number of stain regions
        stain_size_range: (min, max) size as fraction of image dimension
        seed: optional random seed
    
    Returns:
        stained_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    stain_mask = np.zeros((H, W), dtype=np.float32)
    stain_color = np.zeros((H, W, 3), dtype=np.float32)
    
    for _ in range(num_stains):
        # Random position
        cy = random.uniform(0.1, 0.9) * H
        cx = random.uniform(0.1, 0.9) * W
        
        # Irregular stain shape using noise
        size = random.uniform(*stain_size_range) * min(H, W)
        
        y = np.arange(H)
        x = np.arange(W)
        xx, yy = np.meshgrid(x, y)
        
        # Distance from center
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        
        # Add irregularity with noise
        noise_scale = max(H // 16, 8)
        noise = cv2.resize(
            np.random.randn(H // noise_scale + 1, W // noise_scale + 1).astype(np.float32),
            (W, H),
            interpolation=cv2.INTER_LINEAR
        )
        
        # Stain with irregular edges
        base_stain = np.clip(1.0 - dist / size, 0, 1)
        irregular_edge = np.clip(base_stain + noise * 0.3, 0, 1)
        stain = np.where(irregular_edge > 0.3, base_stain, 0)
        
        stain_mask = np.maximum(stain_mask, stain)
        
        # Random yellowish-brown stain color
        color = (
            random.uniform(0.7, 0.9),   # R
            random.uniform(0.6, 0.8),   # G
            random.uniform(0.3, 0.5),   # B
        )
        for c in range(3):
            stain_color[:, :, c] = np.maximum(
                stain_color[:, :, c],
                stain * color[c]
            )
    
    # Apply stain as color overlay
    stain_mask_3d = np.expand_dims(stain_mask, axis=-1)
    result = img * (1 - stain_mask_3d * intensity) + stain_color * stain_mask_3d * intensity * 0.5
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


def apply_fold_crease(
    image: np.ndarray,
    intensity: float = 0.3,
    num_folds: int = 1,
    fold_width: int = 8,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply fold/crease lines to simulate physically folded paper.
    
    Common in segment 0010 (extensively damaged printed ECGs).
    
    Args:
        image: (H, W, C) RGB image
        intensity: Fold line visibility (0-1)
        num_folds: Number of fold lines
        fold_width: Width of fold effect in pixels
        seed: optional random seed
    
    Returns:
        folded_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    fold_mask = np.ones((H, W), dtype=np.float32)
    
    for _ in range(num_folds):
        # Random fold orientation (horizontal or vertical)
        is_horizontal = random.random() > 0.5
        
        if is_horizontal:
            # Horizontal fold
            pos = random.randint(H // 4, 3 * H // 4)
            y = np.arange(H)
            dist = np.abs(y - pos)
            fold_profile = np.clip(1.0 - dist.astype(np.float32) / fold_width, 0, 1)
            fold_effect = fold_profile.reshape(-1, 1)
        else:
            # Vertical fold
            pos = random.randint(W // 4, 3 * W // 4)
            x = np.arange(W)
            dist = np.abs(x - pos)
            fold_profile = np.clip(1.0 - dist.astype(np.float32) / fold_width, 0, 1)
            fold_effect = fold_profile.reshape(1, -1)
        
        # Fold creates both shadow and highlight
        shadow = 1.0 - fold_effect * intensity * 0.5
        highlight_offset = 2
        
        if is_horizontal:
            highlight_pos = min(pos + highlight_offset, H - 1)
            highlight_dist = np.abs(np.arange(H) - highlight_pos)
            highlight_profile = np.clip(1.0 - highlight_dist.astype(np.float32) / (fold_width // 2), 0, 1)
            highlight = 1.0 + highlight_profile.reshape(-1, 1) * intensity * 0.3
        else:
            highlight_pos = min(pos + highlight_offset, W - 1)
            highlight_dist = np.abs(np.arange(W) - highlight_pos)
            highlight_profile = np.clip(1.0 - highlight_dist.astype(np.float32) / (fold_width // 2), 0, 1)
            highlight = 1.0 + highlight_profile.reshape(1, -1) * intensity * 0.3
        
        fold_mask = fold_mask * shadow * highlight
    
    if len(image.shape) == 3:
        fold_mask = np.expand_dims(fold_mask, axis=-1)
    
    result = img * fold_mask
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


def apply_mold_patches(
    image: np.ndarray,
    intensity: float = 0.3,
    num_patches: int = 3,
    patch_size_range: Tuple[float, float] = (0.02, 0.08),
    color_type: str = 'random',
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply mold/fungus patches to simulate aged/moldy paper.
    
    Common in segments 0011, 0012 (scans with mold).
    
    Args:
        image: (H, W, C) RGB image
        intensity: Mold visibility (0-1)
        num_patches: Number of mold spots
        patch_size_range: (min, max) size as fraction of image dimension
        color_type: 'green', 'brown', 'black', or 'random'
        seed: optional random seed
    
    Returns:
        moldy_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    H, W = image.shape[:2]
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    mold_overlay = np.zeros((H, W, 3), dtype=np.float32)
    
    mold_colors = {
        'green': (0.2, 0.4, 0.1),    # Greenish mold
        'brown': (0.4, 0.3, 0.1),    # Brownish mold
        'black': (0.1, 0.1, 0.1),    # Dark mold
    }
    
    for _ in range(num_patches):
        # Random position (more likely near edges)
        if random.random() > 0.5:
            cy = random.choice([random.uniform(0.02, 0.15), random.uniform(0.85, 0.98)]) * H
        else:
            cy = random.uniform(0.1, 0.9) * H
        
        if random.random() > 0.5:
            cx = random.choice([random.uniform(0.02, 0.15), random.uniform(0.85, 0.98)]) * W
        else:
            cx = random.uniform(0.1, 0.9) * W
        
        # Mold patch size
        size = random.uniform(*patch_size_range) * min(H, W)
        
        y = np.arange(H)
        x = np.arange(W)
        xx, yy = np.meshgrid(x, y)
        
        # Irregular organic shape using multiple blobs
        patch = np.zeros((H, W), dtype=np.float32)
        for _ in range(random.randint(3, 7)):
            offset_y = random.uniform(-size * 0.5, size * 0.5)
            offset_x = random.uniform(-size * 0.5, size * 0.5)
            blob_size = size * random.uniform(0.3, 0.8)
            
            dist = np.sqrt((xx - cx - offset_x) ** 2 + (yy - cy - offset_y) ** 2)
            blob = np.clip(1.0 - dist / blob_size, 0, 1) ** 2
            patch = np.maximum(patch, blob)
        
        # Choose mold color
        if color_type == 'random':
            color_choice = random.choice(list(mold_colors.keys()))
        else:
            color_choice = color_type
        
        base_color = mold_colors.get(color_choice, mold_colors['green'])
        # Add some variation
        color = (
            base_color[0] + random.uniform(-0.05, 0.05),
            base_color[1] + random.uniform(-0.05, 0.05),
            base_color[2] + random.uniform(-0.05, 0.05),
        )
        
        for c in range(3):
            mold_overlay[:, :, c] = np.maximum(
                mold_overlay[:, :, c],
                patch * color[c] * intensity
            )
    
    # Blend mold overlay
    result = img * (1 - np.max(mold_overlay, axis=2, keepdims=True) * 0.5) + mold_overlay
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


def apply_color_bleeding(
    image: np.ndarray,
    blur_amount: float = 5.0,
    intensity: float = 0.3,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Apply color bleeding effect to simulate water-damaged ink.
    
    Common in segment 0009 (stained and soaked printed ECGs).
    
    Args:
        image: (H, W, C) RGB image
        blur_amount: Amount of bleeding/spread (kernel size)
        intensity: Effect strength (0-1)
        seed: optional random seed
    
    Returns:
        bled_image: same shape and dtype as input
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    is_uint8 = image.dtype == np.uint8
    
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)
    
    # Detect dark regions (ink/lines)
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    dark_mask = (gray < 0.5).astype(np.float32)
    
    # Blur the dark regions
    ksize = int(blur_amount * 2 + 1)
    if ksize % 2 == 0:
        ksize += 1
    ksize = max(3, ksize)
    
    # Blur the image colors in dark regions
    blurred = cv2.GaussianBlur(img, (ksize, ksize), blur_amount / 2)
    
    # Expand dark mask
    dark_mask_expanded = cv2.GaussianBlur(dark_mask, (ksize, ksize), blur_amount / 2)
    dark_mask_expanded = np.expand_dims(dark_mask_expanded, axis=-1)
    
    # Blend: more bleeding in dark areas
    result = img * (1 - dark_mask_expanded * intensity) + blurred * dark_mask_expanded * intensity
    result = np.clip(result, 0, 1)
    
    if is_uint8:
        return (result * 255).astype(np.uint8)
    return result


# =============================================================================
# Combined Augmentation Pipeline
# =============================================================================


class ECGAugmentation:
    """
    Combined augmentation pipeline for ECG predictor training.
    """
    
    def __init__(
        self,
        # Perlin noise
        perlin_prob: float = 0.5,
        perlin_intensity: float = 0.1,
        perlin_min_intensity: float = 0.0,  # minimum intensity floor
        perlin_octaves: int = 4,
        # Perlin cache settings (for faster augmentation)
        perlin_cache_size: int = 32,  # number of pre-computed noise maps (0 = disable cache)
        # Texture noise
        texture_prob: float = 0.3,
        texture_intensity: float = 0.05,
        texture_min_intensity: float = 0.0,  # minimum intensity floor
        texture_types: Tuple[str, ...] = ('grid', 'horizontal', 'vertical', 'random'),
        # Perspective warp
        perspective_prob: float = 0.3,
        perspective_max_warp: float = 0.03,
        # Color jittering
        color_prob: float = 0.5,
        brightness: float = 0.1,
        contrast: float = 0.1,
        saturation: float = 0.1,
        hue: float = 0.05,
        # Rotation
        rotation_prob: float = 0.3,
        max_rotation: float = 3.0,
        # === New augmentations (Phase 2) ===
        # Gaussian blur
        blur_prob: float = 0.0,
        blur_sigma_max: float = 2.0,
        blur_sigma_min: float = 0.5,
        # JPEG artifacts
        jpeg_prob: float = 0.0,
        jpeg_quality_min: int = 40,
        jpeg_quality_max: int = 85,
        # Shadow overlay
        shadow_prob: float = 0.0,
        shadow_intensity: float = 0.3,
        shadow_min_intensity: float = 0.1,
        # Gaussian noise
        gaussian_noise_prob: float = 0.0,
        gaussian_noise_std: float = 0.05,
        gaussian_noise_min_std: float = 0.01,
        # Paper texture
        paper_texture_prob: float = 0.0,
        paper_texture_intensity: float = 0.1,
        paper_texture_min_intensity: float = 0.03,
        # === New augmentations (Phase 3 - Segment-specific) ===
        # Grayscale conversion (0004, 0012)
        grayscale_prob: float = 0.0,
        grayscale_add_tint: bool = True,
        # Vignetting (0005, 0006)
        vignetting_prob: float = 0.0,
        vignetting_intensity: float = 0.3,
        vignetting_radius: float = 0.8,
        # Moiré pattern (0006)
        moire_prob: float = 0.0,
        moire_intensity: float = 0.1,
        moire_frequency: float = 0.02,
        # Screen glare (0006)
        screen_glare_prob: float = 0.0,
        screen_glare_intensity: float = 0.3,
        # Water stain (0009)
        water_stain_prob: float = 0.0,
        water_stain_intensity: float = 0.4,
        water_stain_num: int = 2,
        # Fold crease (0010)
        fold_crease_prob: float = 0.0,
        fold_crease_intensity: float = 0.3,
        fold_crease_num: int = 1,
        # Mold patches (0011, 0012)
        mold_prob: float = 0.0,
        mold_intensity: float = 0.3,
        mold_num_patches: int = 3,
        # Color bleeding (0009)
        color_bleeding_prob: float = 0.0,
        color_bleeding_intensity: float = 0.3,
        color_bleeding_blur: float = 5.0,
    ):
        self.perlin_prob = perlin_prob
        self.perlin_intensity = perlin_intensity
        self.perlin_min_intensity = perlin_min_intensity
        self.perlin_octaves = perlin_octaves
        self.perlin_cache_size = perlin_cache_size  # 0 = no caching
        
        # Noise cache will be initialized lazily per image shape
        self._noise_cache = None
        self._noise_cache_shape = None
        
        self.texture_prob = texture_prob
        self.texture_intensity = texture_intensity
        self.texture_min_intensity = texture_min_intensity
        self.texture_types = texture_types
        
        self.perspective_prob = perspective_prob
        self.perspective_max_warp = perspective_max_warp
        
        self.color_prob = color_prob
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        
        self.rotation_prob = rotation_prob
        self.max_rotation = max_rotation
        
        # New augmentations (Phase 2)
        self.blur_prob = blur_prob
        self.blur_sigma_max = blur_sigma_max
        self.blur_sigma_min = blur_sigma_min
        
        self.jpeg_prob = jpeg_prob
        self.jpeg_quality_min = jpeg_quality_min
        self.jpeg_quality_max = jpeg_quality_max
        
        self.shadow_prob = shadow_prob
        self.shadow_intensity = shadow_intensity
        self.shadow_min_intensity = shadow_min_intensity
        
        self.gaussian_noise_prob = gaussian_noise_prob
        self.gaussian_noise_std = gaussian_noise_std
        self.gaussian_noise_min_std = gaussian_noise_min_std
        
        self.paper_texture_prob = paper_texture_prob
        self.paper_texture_intensity = paper_texture_intensity
        self.paper_texture_min_intensity = paper_texture_min_intensity
        
        # New augmentations (Phase 3 - Segment-specific)
        self.grayscale_prob = grayscale_prob
        self.grayscale_add_tint = grayscale_add_tint
        
        self.vignetting_prob = vignetting_prob
        self.vignetting_intensity = vignetting_intensity
        self.vignetting_radius = vignetting_radius
        
        self.moire_prob = moire_prob
        self.moire_intensity = moire_intensity
        self.moire_frequency = moire_frequency
        
        self.screen_glare_prob = screen_glare_prob
        self.screen_glare_intensity = screen_glare_intensity
        
        self.water_stain_prob = water_stain_prob
        self.water_stain_intensity = water_stain_intensity
        self.water_stain_num = water_stain_num
        
        self.fold_crease_prob = fold_crease_prob
        self.fold_crease_intensity = fold_crease_intensity
        self.fold_crease_num = fold_crease_num
        
        self.mold_prob = mold_prob
        self.mold_intensity = mold_intensity
        self.mold_num_patches = mold_num_patches
        
        self.color_bleeding_prob = color_bleeding_prob
        self.color_bleeding_intensity = color_bleeding_intensity
        self.color_bleeding_blur = color_bleeding_blur
    
    def __call__(self, image: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
        """
        Apply augmentation pipeline.
        
        Args:
            image: (H, W, C) RGB image, uint8 or float
            seed: optional seed for reproducibility
        
        Returns:
            augmented_image: same shape and dtype
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        result = image.copy()
        
        # Apply augmentations in random order for more variety
        augmentations = []
        
        if random.random() < self.perlin_prob:
            augmentations.append(('perlin', self._apply_perlin))
        
        if random.random() < self.texture_prob:
            augmentations.append(('texture', self._apply_texture))
        
        if random.random() < self.perspective_prob:
            augmentations.append(('perspective', self._apply_perspective))
        
        if random.random() < self.color_prob:
            augmentations.append(('color', self._apply_color))
        
        if random.random() < self.rotation_prob:
            augmentations.append(('rotation', self._apply_rotation))
        
        # New Phase 2 augmentations
        if random.random() < self.blur_prob:
            augmentations.append(('blur', self._apply_blur))
        
        if random.random() < self.jpeg_prob:
            augmentations.append(('jpeg', self._apply_jpeg))
        
        if random.random() < self.shadow_prob:
            augmentations.append(('shadow', self._apply_shadow))
        
        if random.random() < self.gaussian_noise_prob:
            augmentations.append(('gaussian_noise', self._apply_gaussian_noise))
        
        if random.random() < self.paper_texture_prob:
            augmentations.append(('paper_texture', self._apply_paper_texture))
        
        # New Phase 3 augmentations (segment-specific)
        if random.random() < self.grayscale_prob:
            augmentations.append(('grayscale', self._apply_grayscale))
        
        if random.random() < self.vignetting_prob:
            augmentations.append(('vignetting', self._apply_vignetting))
        
        if random.random() < self.moire_prob:
            augmentations.append(('moire', self._apply_moire))
        
        if random.random() < self.screen_glare_prob:
            augmentations.append(('screen_glare', self._apply_screen_glare))
        
        if random.random() < self.water_stain_prob:
            augmentations.append(('water_stain', self._apply_water_stain))
        
        if random.random() < self.fold_crease_prob:
            augmentations.append(('fold_crease', self._apply_fold_crease))
        
        if random.random() < self.mold_prob:
            augmentations.append(('mold', self._apply_mold))
        
        if random.random() < self.color_bleeding_prob:
            augmentations.append(('color_bleeding', self._apply_color_bleeding))
        
        # Shuffle order
        random.shuffle(augmentations)
        
        # Track timing for slow augmentations
        import time
        aug_timings = {}
        total_aug_start = time.time()
        
        for name, fn in augmentations:
            t0 = time.time()
            result = fn(result)
            elapsed = time.time() - t0
            aug_timings[name] = elapsed
        
        # Log if any augmentation took > 5 seconds
        total_aug_time = time.time() - total_aug_start
        if total_aug_time > 5.0:
            slow_augs = {k: f"{v*1000:.1f}ms" for k, v in aug_timings.items() if v > 0.1}
            print(f"[SLOW AUG pid={os.getpid()}] total={total_aug_time*1000:.1f}ms augs={slow_augs}")
        
        return result
    
    def _apply_perlin(self, image: np.ndarray) -> np.ndarray:
        """Apply Perlin noise, using cache if available for speed."""
        H, W = image.shape[:2]
        intensity = random.uniform(self.perlin_min_intensity, self.perlin_intensity)
        
        # Use unified cache system for faster augmentation
        if self.perlin_cache_size > 0:
            try:
                from augmentation_cache import get_cache
                cache = get_cache('perlin', (H, W))
                noise = cache.get_mask(intensity=intensity)
                
                # Apply cached noise to image
                is_uint8 = image.dtype == np.uint8
                if is_uint8:
                    img_float = image.astype(np.float32) / 255.0
                else:
                    img_float = image.astype(np.float32)
                
                # Expand to 3 channels if needed
                if len(image.shape) == 3 and image.shape[2] == 3:
                    noise = np.stack([noise, noise, noise], axis=-1)
                
                noised = np.clip(img_float + noise, 0, 1)
                
                if is_uint8:
                    return (noised * 255).astype(np.uint8)
                return noised
            except Exception:
                # Fall back to old cache if unified cache fails
                pass
        
        # Fallback to old PerlinNoiseCache or direct generation
        if self.perlin_cache_size > 0:
            cache = PerlinNoiseCache.get_instance(
                shape=(H, W),
                cache_size=self.perlin_cache_size,
                octaves=self.perlin_octaves,
            )
            noise = cache.get_noise(intensity=intensity)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            if len(image.shape) == 3 and image.shape[2] == 3:
                noise = np.stack([noise, noise, noise], axis=-1)
            
            noised = np.clip(img_float + noise, 0, 1)
            
            if is_uint8:
                return (noised * 255).astype(np.uint8)
            return noised
        else:
            # Fallback to original (slower) generation
            return apply_perlin_noise(
                image,
                intensity=intensity,
                octaves=self.perlin_octaves
            )
    
    def _apply_texture(self, image: np.ndarray) -> np.ndarray:
        """Apply texture noise using cached masks for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        intensity = random.uniform(self.texture_min_intensity, self.texture_intensity)
        
        try:
            cache = get_cache('texture', (H, W))
            noise = cache.get_mask(intensity=intensity)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Expand to 3 channels
            if img_float.ndim == 3:
                noise = np.stack([noise, noise, noise], axis=-1)
            
            result = np.clip(img_float + noise, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            # Fallback to original method
            pattern = random.choice(self.texture_types)
            return apply_texture_noise(image, intensity=intensity, pattern_type=pattern)
    
    def _apply_perspective(self, image: np.ndarray) -> np.ndarray:
        return apply_perspective_warp(
            image,
            max_warp=self.perspective_max_warp
        )
    
    def _apply_color(self, image: np.ndarray) -> np.ndarray:
        return apply_color_jitter(
            image,
            brightness=self.brightness,
            contrast=self.contrast,
            saturation=self.saturation,
            hue=self.hue
        )
    
    def _apply_rotation(self, image: np.ndarray) -> np.ndarray:
        return apply_random_rotation(
            image,
            max_angle=self.max_rotation
        )
    
    # === New Phase 2 augmentation methods ===
    
    def _apply_blur(self, image: np.ndarray) -> np.ndarray:
        sigma = random.uniform(self.blur_sigma_min, self.blur_sigma_max)
        return apply_gaussian_blur(image, sigma=sigma)
    
    def _apply_jpeg(self, image: np.ndarray) -> np.ndarray:
        quality = random.randint(self.jpeg_quality_min, self.jpeg_quality_max)
        return apply_jpeg_artifacts(image, quality=quality)
    
    def _apply_shadow(self, image: np.ndarray) -> np.ndarray:
        """Apply shadow overlay using cached masks for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        intensity = random.uniform(self.shadow_min_intensity, self.shadow_intensity)
        
        try:
            cache = get_cache('shadow', (H, W))
            shadow_mask = cache.get_mask(intensity=1.0)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Darken image based on shadow mask
            shadow_factor = 1.0 - shadow_mask * intensity
            if img_float.ndim == 3:
                shadow_factor = shadow_factor[:, :, np.newaxis]
            
            result = np.clip(img_float * shadow_factor, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_shadow_overlay(image, intensity=intensity)
    
    def _apply_gaussian_noise(self, image: np.ndarray) -> np.ndarray:
        """Apply Gaussian noise using cached noise arrays for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        std = random.uniform(self.gaussian_noise_min_std, self.gaussian_noise_std)
        
        try:
            cache = get_cache('gaussian_noise', (H, W))
            noise = cache.get_mask(intensity=std)  # Pre-normalized noise * std
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Ensure noise has 3 channels
            if noise.ndim == 2 and img_float.ndim == 3:
                noise = np.stack([noise, noise, noise], axis=-1)
            
            result = np.clip(img_float + noise, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_gaussian_noise(image, std=std)
    
    def _apply_paper_texture(self, image: np.ndarray) -> np.ndarray:
        """Apply paper texture using cached masks for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        intensity = random.uniform(self.paper_texture_min_intensity, self.paper_texture_intensity)
        
        try:
            cache = get_cache('paper_texture', (H, W))
            texture = cache.get_mask(intensity=intensity)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Expand to 3 channels
            if img_float.ndim == 3:
                texture = texture[:, :, np.newaxis]
            
            result = np.clip(img_float + texture, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_paper_texture(image, intensity=intensity)
    
    # === New Phase 3 augmentation methods (segment-specific) ===
    
    def _apply_grayscale(self, image: np.ndarray) -> np.ndarray:
        return apply_grayscale_conversion(
            image,
            keep_channels=True,
            add_tint=self.grayscale_add_tint
        )
    
    def _apply_vignetting(self, image: np.ndarray) -> np.ndarray:
        """Apply vignetting using cached masks for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        intensity = random.uniform(self.vignetting_intensity * 0.5, self.vignetting_intensity)
        
        try:
            cache = get_cache('vignette', (H, W))
            vignette_mask = cache.get_mask(intensity=1.0)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Darken edges based on vignette mask
            darken = 1.0 - vignette_mask * intensity
            if img_float.ndim == 3:
                darken = darken[:, :, np.newaxis]
            
            result = np.clip(img_float * darken, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_vignetting(image, intensity=intensity, radius=self.vignetting_radius)
    
    def _apply_moire(self, image: np.ndarray) -> np.ndarray:
        """Apply moire pattern using cached masks for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        intensity = random.uniform(self.moire_intensity * 0.5, self.moire_intensity)
        
        try:
            cache = get_cache('moire', (H, W))
            moire_mask = cache.get_mask(intensity=1.0)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Add moire as subtle pattern
            if img_float.ndim == 3:
                moire_mask = moire_mask[:, :, np.newaxis]
            
            result = np.clip(img_float + (moire_mask - 0.5) * intensity * 2, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_moire_pattern(image, intensity=intensity, frequency=self.moire_frequency)
    
    def _apply_screen_glare(self, image: np.ndarray) -> np.ndarray:
        """Apply screen glare using cached masks for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        intensity = random.uniform(self.screen_glare_intensity * 0.5, self.screen_glare_intensity)
        
        try:
            cache = get_cache('screen_glare', (H, W))
            glare_mask = cache.get_mask(intensity=1.0)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Add bright glare
            if img_float.ndim == 3:
                glare_mask = glare_mask[:, :, np.newaxis]
            
            result = np.clip(img_float + glare_mask * intensity, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_screen_glare(image, intensity=intensity, num_spots=1)
    
    def _apply_water_stain(self, image: np.ndarray) -> np.ndarray:
        """Apply water stain using cached masks for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        intensity = random.uniform(self.water_stain_intensity * 0.5, self.water_stain_intensity)
        
        try:
            cache = get_cache('water_stain', (H, W))
            stain_mask = cache.get_mask(intensity=1.0)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Apply brownish stain color
            stain_color = np.array([0.85, 0.75, 0.6])  # Light brown
            if img_float.ndim == 3:
                stain_mask = stain_mask[:, :, np.newaxis]
            
            result = img_float * (1 - stain_mask * intensity) + stain_color * stain_mask * intensity
            result = np.clip(result, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_water_stain(image, intensity=intensity, num_stains=self.water_stain_num)
    
    def _apply_fold_crease(self, image: np.ndarray) -> np.ndarray:
        """Apply fold crease using cached masks for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        intensity = random.uniform(self.fold_crease_intensity * 0.5, self.fold_crease_intensity)
        
        try:
            cache = get_cache('fold_crease', (H, W))
            crease_mask = cache.get_mask(intensity=1.0)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Darken along fold line
            darken = 1.0 - crease_mask * intensity
            if img_float.ndim == 3:
                darken = darken[:, :, np.newaxis]
            
            result = np.clip(img_float * darken, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_fold_crease(image, intensity=intensity, num_folds=self.fold_crease_num)
    
    def _apply_mold(self, image: np.ndarray) -> np.ndarray:
        """Apply mold patches using cached masks for speed."""
        from augmentation_cache import get_cache
        
        H, W = image.shape[:2]
        intensity = random.uniform(self.mold_intensity * 0.5, self.mold_intensity)
        
        try:
            cache = get_cache('mold', (H, W))
            mold_mask = cache.get_mask(intensity=1.0)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Random mold color (greenish/brownish/dark)
            mold_colors = [
                np.array([0.2, 0.4, 0.1]),  # Green
                np.array([0.4, 0.3, 0.1]),  # Brown
                np.array([0.1, 0.1, 0.1]),  # Dark
            ]
            mold_color = random.choice(mold_colors)
            
            if img_float.ndim == 3:
                mold_mask_3d = mold_mask[:, :, np.newaxis]
                mold_overlay = mold_mask_3d * mold_color
                result = img_float * (1 - mold_mask_3d * intensity) + mold_overlay * intensity
            else:
                result = img_float * (1 - mold_mask * intensity)
            
            result = np.clip(result, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_mold_patches(image, intensity=intensity, num_patches=self.mold_num_patches)
    
    def _apply_color_bleeding(self, image: np.ndarray) -> np.ndarray:
        """Apply color bleeding using cached masks for speed."""
        from augmentation_cache import get_cache
        import cv2
        
        H, W = image.shape[:2]
        blur_amount = self.color_bleeding_blur * random.uniform(0.7, 1.3)
        intensity = random.uniform(self.color_bleeding_intensity * 0.5, self.color_bleeding_intensity)
        
        try:
            cache = get_cache('color_bleeding', (H, W))
            bleed_mask = cache.get_mask(intensity=1.0)
            
            is_uint8 = image.dtype == np.uint8
            if is_uint8:
                img_float = image.astype(np.float32) / 255.0
            else:
                img_float = image.astype(np.float32)
            
            # Apply blur in masked regions
            ksize = int(blur_amount * 2 + 1)
            if ksize % 2 == 0:
                ksize += 1
            ksize = max(3, ksize)
            
            blurred = cv2.GaussianBlur(img_float, (ksize, ksize), blur_amount / 2)
            
            if img_float.ndim == 3:
                bleed_mask = bleed_mask[:, :, np.newaxis]
            
            result = img_float * (1 - bleed_mask * intensity) + blurred * bleed_mask * intensity
            result = np.clip(result, 0, 1)
            
            if is_uint8:
                return (result * 255).astype(np.uint8)
            return result
        except Exception:
            return apply_color_bleeding(image, blur_amount=blur_amount, intensity=intensity)


# =============================================================================
# Segment-Aware Augmentation
# =============================================================================

# Segment type definitions:
# 0001: Original color ECG (minimal aug)
# 0003: Printed color → scanned color (scanning artifacts)
# 0004: Printed color → scanned B&W (grayscale + scanning)
# 0005: Mobile photos of printed ECGs (vignetting, camera noise)
# 0006: Mobile photos of screen (moiré, glare, vignetting)
# 0009: Stained/soaked ECGs (water stains, color bleeding)
# 0010: Extensively damaged ECGs (fold creases)
# 0011: Scans with mold (color)
# 0012: Scans with mold (B&W)

SEGMENT_AUGMENTATION_PROFILES = {
    '0001': {
        'description': 'Original color ECG - minimal segment-specific aug',
        'augmentations': [],  # No segment-specific augmentations
    },
    '0003': {
        'description': 'Printed color, scanned color',
        'augmentations': [
            ('paper_texture', {'intensity': 0.08}),
        ],
    },
    '0004': {
        'description': 'Printed color, scanned B&W',
        'augmentations': [
            ('grayscale', {'add_tint': True}),
            ('paper_texture', {'intensity': 0.08}),
        ],
    },
    '0005': {
        'description': 'Mobile photos of printed ECGs',
        'augmentations': [
            ('vignetting', {'intensity': 0.25, 'radius': 0.75}),
            ('gaussian_noise', {'std': 0.04}),
        ],
    },
    '0006': {
        'description': 'Mobile photos of ECGs on laptop screen',
        'augmentations': [
            ('vignetting', {'intensity': 0.2, 'radius': 0.8}),
            ('moire', {'intensity': 0.08, 'frequency': 0.02}),
            ('screen_glare', {'intensity': 0.2, 'num_spots': 1}),
        ],
    },
    '0009': {
        'description': 'Stained and soaked printed ECGs',
        'augmentations': [
            ('water_stain', {'intensity': 0.35, 'num_stains': 2}),
            ('color_bleeding', {'intensity': 0.2, 'blur_amount': 5.0}),
        ],
    },
    '0010': {
        'description': 'Extensively damaged printed ECGs',
        'augmentations': [
            ('fold_crease', {'intensity': 0.3, 'num_folds': 1}),
            ('paper_texture', {'intensity': 0.1}),
        ],
    },
    '0011': {
        'description': 'Scans with mold (color)',
        'augmentations': [
            ('mold', {'intensity': 0.25, 'num_patches': 3}),
        ],
    },
    '0012': {
        'description': 'Scans with mold (B&W)',
        'augmentations': [
            ('grayscale', {'add_tint': True}),
            ('mold', {'intensity': 0.25, 'num_patches': 3}),
        ],
    },
}


class SegmentAwareAugmentation:
    """
    Segment-aware augmentation that applies degradations matching
    the characteristics of each training segment type.
    
    Args:
        base_augmentation: ECGAugmentation instance for common augmentations
        segment_aug_prob: Probability of applying segment-specific augmentations
        use_segment_profiles: If True, apply segment-specific augmentations
    
    Example:
        base_aug = ECGAugmentation(perlin_prob=0.5, ...)
        seg_aug = SegmentAwareAugmentation(base_aug, segment_aug_prob=0.7)
        augmented = seg_aug(image, segment='0006')
    """
    
    def __init__(
        self,
        base_augmentation: Optional[ECGAugmentation] = None,
        segment_aug_prob: float = 0.7,  # Probability of applying segment-specific aug
    ):
        self.base_augmentation = base_augmentation
        self.segment_aug_prob = segment_aug_prob
    
    def __call__(
        self,
        image: np.ndarray,
        segment: str,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Apply augmentations with segment awareness.
        
        Args:
            image: (H, W, C) RGB image
            segment: Segment identifier (e.g., '0001', '0006')
            seed: Optional random seed
            
        Returns:
            augmented_image: Same shape and dtype as input
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        result = image.copy()
        
        # Apply base augmentations (Perlin noise, color jitter, etc.)
        if self.base_augmentation is not None:
            result = self.base_augmentation(result, seed=seed)
        
        # Apply segment-specific augmentations
        if random.random() < self.segment_aug_prob:
            result = self._apply_segment_augmentations(result, segment)
        
        return result
    
    def _apply_segment_augmentations(
        self,
        image: np.ndarray,
        segment: str
    ) -> np.ndarray:
        """Apply augmentations specific to the given segment."""
        profile = SEGMENT_AUGMENTATION_PROFILES.get(segment)
        
        if profile is None or not profile['augmentations']:
            return image
        
        result = image
        
        for aug_name, params in profile['augmentations']:
            # Apply each augmentation with some randomness in intensity
            intensity_scale = random.uniform(0.7, 1.0)  # Vary intensity
            
            if aug_name == 'grayscale':
                result = apply_grayscale_conversion(
                    result,
                    keep_channels=True,
                    add_tint=params.get('add_tint', True),
                )
            
            elif aug_name == 'vignetting':
                result = apply_vignetting(
                    result,
                    intensity=params.get('intensity', 0.25) * intensity_scale,
                    radius=params.get('radius', 0.8),
                )
            
            elif aug_name == 'moire':
                result = apply_moire_pattern(
                    result,
                    intensity=params.get('intensity', 0.08) * intensity_scale,
                    frequency=params.get('frequency', 0.02) * random.uniform(0.8, 1.2),
                )
            
            elif aug_name == 'screen_glare':
                result = apply_screen_glare(
                    result,
                    intensity=params.get('intensity', 0.25) * intensity_scale,
                    num_spots=params.get('num_spots', 1),
                )
            
            elif aug_name == 'water_stain':
                result = apply_water_stain(
                    result,
                    intensity=params.get('intensity', 0.35) * intensity_scale,
                    num_stains=params.get('num_stains', 2),
                )
            
            elif aug_name == 'color_bleeding':
                result = apply_color_bleeding(
                    result,
                    intensity=params.get('intensity', 0.2) * intensity_scale,
                    blur_amount=params.get('blur_amount', 5.0),
                )
            
            elif aug_name == 'fold_crease':
                result = apply_fold_crease(
                    result,
                    intensity=params.get('intensity', 0.3) * intensity_scale,
                    num_folds=params.get('num_folds', 1),
                )
            
            elif aug_name == 'mold':
                result = apply_mold_patches(
                    result,
                    intensity=params.get('intensity', 0.25) * intensity_scale,
                    num_patches=params.get('num_patches', 3),
                    color_type='random',
                )
            
            elif aug_name == 'paper_texture':
                result = apply_paper_texture(
                    result,
                    intensity=params.get('intensity', 0.1) * intensity_scale,
                )
            
            elif aug_name == 'gaussian_noise':
                result = apply_gaussian_noise(
                    result,
                    std=params.get('std', 0.04) * intensity_scale,
                )
        
        return result


# =============================================================================
# Test functions
# =============================================================================

def test_augmentations():
    """Test augmentation functions with a dummy image."""
    import matplotlib.pyplot as plt
    
    # Create test image (simple gradient with grid)
    H, W = 512, 640
    image = np.zeros((H, W, 3), dtype=np.uint8)
    
    # Add gradient background
    for i in range(H):
        image[i, :, 0] = int(200 * i / H) + 55
        image[i, :, 1] = int(200 * i / H) + 55
        image[i, :, 2] = int(200 * i / H) + 55
    
    # Add grid lines
    for i in range(0, H, 40):
        image[i:i+2, :] = [200, 200, 200]
    for j in range(0, W, 40):
        image[:, j:j+2] = [200, 200, 200]
    
    # Test individual augmentations
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(apply_perlin_noise(image, intensity=0.15))
    axes[0, 1].set_title('Perlin Noise')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(apply_texture_noise(image, intensity=0.1, pattern_type='grid'))
    axes[0, 2].set_title('Texture Noise')
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(apply_perspective_warp(image, max_warp=0.05))
    axes[1, 0].set_title('Perspective Warp')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(apply_color_jitter(image, brightness=0.2, contrast=0.2))
    axes[1, 1].set_title('Color Jitter')
    axes[1, 1].axis('off')
    
    # Combined augmentation
    aug = ECGAugmentation(
        perlin_prob=0.8, perlin_intensity=0.15,
        texture_prob=0.5, texture_intensity=0.1,
        perspective_prob=0.5, perspective_max_warp=0.03,
        color_prob=0.5
    )
    axes[1, 2].imshow(aug(image, seed=42))
    axes[1, 2].set_title('Combined')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('augmentation_test.png')
    plt.close()
    print("Test image saved to augmentation_test.png")


if __name__ == '__main__':
    test_augmentations()
