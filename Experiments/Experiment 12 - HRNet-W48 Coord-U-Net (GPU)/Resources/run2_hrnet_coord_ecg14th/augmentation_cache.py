"""
Precomputed Augmentation Mask Caches

This module provides cached augmentation masks for fast data loading.
Masks are pre-computed once and stored as memory-mapped files for
efficient sharing across DataLoader workers.

Usage:
    from augmentation_cache import prewarm_all_augmentation_caches, set_cache_dir
    
    # Optionally set a persistent cache directory (default: ./augmentation_cache/)
    set_cache_dir('/path/to/persistent/cache')
    
    # Call before creating DataLoader (only rank 0 computes, others load)
    prewarm_all_augmentation_caches(shape=(1696, 2176), config=aug_config)
"""

import hashlib
import os
import random
from typing import Dict, Optional, Tuple, Any

import numpy as np
from multiprocessing import shared_memory

# Global storage for in-memory caches (used by main process after computing)
_CACHE_STORAGE: Dict[str, np.ndarray] = {}
_CACHE_INITIALIZED: set = set()

# Global cache directory (can be configured via set_cache_dir or config)
_CACHE_DIR: str = "./augmentation_cache"

# Global cache seed (for reproducibility across instances)
# Change this to generate a different set of cached masks
_CACHE_SEED: int = 0
_SEED_MULTIPLIER: int = 12345

# Global registry of prewarmed cache sizes (cache_type -> size)
# This is saved to disk so workers can load the correct sizes
_CACHE_SIZES: Dict[str, int] = {}
_CACHE_SIZES_FILE = "cache_sizes.json"


def set_cache_dir(cache_dir: str) -> None:
    """Set the directory for storing augmentation caches.
    
    Args:
        cache_dir: Path to cache directory. Will be created if it doesn't exist.
    """
    global _CACHE_DIR
    _CACHE_DIR = cache_dir
    os.makedirs(_CACHE_DIR, exist_ok=True)
    print(f"[augmentation_cache] Cache directory set to: {_CACHE_DIR}")
    # Load cache sizes if they exist
    _load_cache_sizes()


def set_cache_seed(seed: int) -> None:
    """Set the base seed for cache generation.
    
    Different seeds produce different cached masks while maintaining
    reproducibility. Use this to generate different cache versions.
    
    Args:
        seed: Base seed value. The actual seed for mask i will be:
              seed + i * 12345
    """
    global _CACHE_SEED
    _CACHE_SEED = seed
    print(f"[augmentation_cache] Cache seed set to: {_CACHE_SEED}")


def get_cache_seed() -> int:
    """Get the current cache seed."""
    global _CACHE_SEED
    return _CACHE_SEED


_CACHE_SIZES_LOADED = False  # Track if we've tried loading


def _load_cache_sizes() -> None:
    """Load cache sizes from disk."""
    global _CACHE_SIZES, _CACHE_SIZES_LOADED
    _CACHE_SIZES_LOADED = True
    sizes_path = os.path.join(get_cache_dir(), _CACHE_SIZES_FILE)
    pid = os.getpid()
    if os.path.exists(sizes_path):
        try:
            import json
            with open(sizes_path, 'r') as f:
                _CACHE_SIZES = json.load(f)
            print(f"[augmentation_cache pid={pid}] Loaded cache sizes from {sizes_path}: {_CACHE_SIZES}")
        except Exception as e:
            print(f"[augmentation_cache pid={pid}] Failed to load cache sizes: {e}")
    else:
        print(f"[augmentation_cache pid={pid}] Cache sizes file not found: {sizes_path}")


def _save_cache_sizes() -> None:
    """Save cache sizes to disk for workers to use."""
    global _CACHE_SIZES
    sizes_path = os.path.join(get_cache_dir(), _CACHE_SIZES_FILE)
    try:
        import json
        with open(sizes_path, 'w') as f:
            json.dump(_CACHE_SIZES, f)
        print(f"[augmentation_cache] Saved cache sizes to {sizes_path}")
    except Exception as e:
        print(f"[augmentation_cache] Failed to save cache sizes: {e}")


def get_cache_size(cache_type: str) -> int:
    """Get the prewarmed cache size for a cache type.
    
    Returns the size that was used during prewarming, or default from registry.
    """
    global _CACHE_SIZES, _CACHE_SIZES_LOADED
    if not _CACHE_SIZES_LOADED:
        _load_cache_sizes()
    
    # If we have the size in our loaded config, use it
    if cache_type in _CACHE_SIZES:
        return _CACHE_SIZES[cache_type]
    
    # Default fallback sizes based on config recommendations
    default_sizes = {
        'perlin': 256,
        'mold': 256,
        'texture': 128,
        'water_stain': 128,
        'vignette': 128,
        'shadow': 128,
        'paper_texture': 128,
        'gaussian_noise': 128,
        'screen_glare': 64,
        'moire': 64,
        'fold_crease': 64,
        'color_bleeding': 64,
    }
    return default_sizes.get(cache_type, 128)


def get_cache_dir() -> str:
    """Get the current cache directory."""
    global _CACHE_DIR
    os.makedirs(_CACHE_DIR, exist_ok=True)
    return _CACHE_DIR


def _get_cache_path(cache_type: str, shape: Tuple[int, int], cache_size: int) -> str:
    """Generate unique cache file path based on parameters."""
    key = f"{cache_type}_{shape[0]}_{shape[1]}_{cache_size}"
    hash_suffix = hashlib.md5(key.encode()).hexdigest()[:8]
    cache_dir = get_cache_dir()
    return os.path.join(cache_dir, f"aug_cache_{cache_type}_{hash_suffix}.npy")


# Global storage for SharedMemory references (to prevent GC)
_SHM_REFS: Dict[str, shared_memory.SharedMemory] = {}
# Global storage for numpy arrays wrapper around shared memory
_RAM_CACHE: Dict[str, np.ndarray] = {}
_RAM_CACHE_LOADED: bool = False


def _get_shm_name(cache_type: str, shape: Tuple[int, int], cache_size: int) -> str:
    """Generate unique shared memory name."""
    # Name must be <= 31 chars usually on Linux, but Python's SharedMemory handles names
    # typical limit is /dev/shm/name
    key = f"{cache_type}_{shape[0]}_{shape[1]}_{cache_size}"
    return f"aug_{hashlib.md5(key.encode()).hexdigest()}"


def create_shared_memory_caches(shape: Tuple[int, int] = (1696, 2176)) -> None:
    """
    Load augmentation caches from disk into SharedMemory.
    Call this from the MAIN process before starting workers.
    """
    global _SHM_REFS
    
    # Ensure cache sizes are loaded
    if not _CACHE_SIZES:
        _load_cache_sizes()
        
    pid = os.getpid()
    print(f"[config_shm pid={pid}] Creating SharedMemory for augmentation caches...")
    
    loaded_count = 0
    total_bytes = 0
    
    for cache_type in ['perlin', 'texture', 'mold', 'water_stain', 'vignette', 
                       'screen_glare', 'shadow', 'paper_texture', 'moire', 
                       'fold_crease', 'gaussian_noise', 'color_bleeding']:
        
        cache_size = get_cache_size(cache_type)
        shm_name = _get_shm_name(cache_type, shape, cache_size)
        cache_path = _get_cache_path(cache_type, shape, cache_size)
        
        if not os.path.exists(cache_path):
            continue
            
        try:
            # 1. Load data from disk primarily to get shape/dtype and content
            # We use mmap=None to load into temp RAM first
            temp_data = np.load(cache_path, mmap_mode=None)
            nbytes = temp_data.nbytes
            
            # 2. Create SharedMemory block
            # If it already exists (from previous run that didn't clean up), unlink it
            try:
                shm = shared_memory.SharedMemory(name=shm_name, create=True, size=nbytes)
            except FileExistsError:
                # Attach, unlink, and recreate
                old_shm = shared_memory.SharedMemory(name=shm_name)
                old_shm.unlink()
                old_shm.close()
                shm = shared_memory.SharedMemory(name=shm_name, create=True, size=nbytes)
            
            # 3. Copy data into SharedMemory
            shared_arr = np.ndarray(temp_data.shape, dtype=temp_data.dtype, buffer=shm.buf)
            shared_arr[:] = temp_data[:]
            
            # 4. Keep reference so it stays alive
            _SHM_REFS[shm_name] = shm
            
            loaded_count += 1
            total_bytes += nbytes
            
            # Free temp memory
            del temp_data
            del shared_arr
            
        except Exception as e:
            print(f"[config_shm pid={pid}] Warning: failed to create SHM for {cache_type}: {e}")

    print(f"[config_shm pid={pid}] Created {loaded_count} SHM blocks ({total_bytes/1e9:.1f}GB)")


def attach_shared_memory_caches(shape: Tuple[int, int] = (1696, 2176)) -> None:
    """
    Attach to existing SharedMemory blocks.
    Call this from WORKER processes.
    """
    global _RAM_CACHE, _RAM_CACHE_LOADED, _SHM_REFS
    
    if _RAM_CACHE_LOADED:
        return

    pid = os.getpid()
    
    # Ensure cache sizes loaded
    if not _CACHE_SIZES:
        _load_cache_sizes()

    loaded_count = 0
    
    for cache_type in ['perlin', 'texture', 'mold', 'water_stain', 'vignette', 
                       'screen_glare', 'shadow', 'paper_texture', 'moire', 
                       'fold_crease', 'gaussian_noise', 'color_bleeding']:
                       
        cache_size = get_cache_size(cache_type)
        shm_name = _get_shm_name(cache_type, shape, cache_size)
        key = (cache_type, shape, cache_size)
        
        try:
            # Attach to existing SHM
            shm = shared_memory.SharedMemory(name=shm_name)
            _SHM_REFS[shm_name] = shm  # Keep alive
            
            # Create numpy wrapper
            # We assume float32 as that's what we save. 
            # Ideally we'd store metadata but we know the shape/dtype from config/convention
            
            # Need to know exact shape to reconstruct ndarray
            # AugmentationMaskCache stores (N, H, W)
            full_shape = (cache_size, shape[0], shape[1])
            
            arr = np.ndarray(full_shape, dtype=np.float32, buffer=shm.buf)
            _RAM_CACHE[key] = arr
            loaded_count += 1
            
        except Exception:
            # SHM might not exist if cache wasn't prewarmed or config disabled it
            pass
            
    _RAM_CACHE_LOADED = True
    # Only print for one worker to avoid log spam? or print logic
    # print(f"[worker pid={pid}] Attached to {loaded_count} SHM caches")


def cleanup_shared_memory() -> None:
    """Unlink all shared memory blocks. Call at end of training."""
    global _SHM_REFS
    count = 0
    for name, shm in _SHM_REFS.items():
        try:
            shm.close()
            shm.unlink()
            count += 1
        except Exception:
            pass
    _SHM_REFS.clear()
    if count > 0:
        print(f"[cleanup] Unlinked {count} SHM blocks")


def get_ram_cache(cache_type: str, shape: Tuple[int, int], cache_size: int) -> Optional[np.ndarray]:
    """Get a cache array from RAM (shared memory) if available."""
    global _RAM_CACHE
    key = (cache_type, shape, cache_size)
    return _RAM_CACHE.get(key)


class AugmentationMaskCache:
    """
    Base class for precomputed augmentation masks with mmap sharing.
    
    Subclasses implement _generate_mask() to create specific mask types.
    Masks are stored as memory-mapped files for efficient worker sharing.
    """
    
    _instances: Dict[str, 'AugmentationMaskCache'] = {}
    
    def __init__(
        self,
        cache_type: str,
        shape: Tuple[int, int],
        cache_size: int = 32,
    ):
        self.cache_type = cache_type
        self.shape = shape
        self.cache_size = cache_size
        self._key = (cache_type, shape, cache_size)
        self._mmap_path = _get_cache_path(cache_type, shape, cache_size)
        self._mmap_cache = None
    
    @classmethod
    def get_instance(
        cls,
        cache_type: str,
        shape: Tuple[int, int],
        cache_size: int = 32,
    ) -> 'AugmentationMaskCache':
        """Get or create a cache instance (singleton per configuration)."""
        key = (cache_type, shape, cache_size)
        if key not in cls._instances:
            cls._instances[key] = cls(cache_type, shape, cache_size)
        return cls._instances[key]
    
    def _ensure_initialized(self):
        """Initialize cache if not already done."""
        global _CACHE_STORAGE, _CACHE_INITIALIZED, _RAM_CACHE
        
        # First check if cache is preloaded into RAM
        ram_data = get_ram_cache(self.cache_type, self.shape, self.cache_size)
        if ram_data is not None:
            self._mmap_cache = ram_data
            _CACHE_INITIALIZED.add(self._key)
            return
        
        # Next check if we can load from memory-mapped file
        if self._mmap_cache is None and os.path.exists(self._mmap_path):
            try:
                # Use mmap for memory efficiency
                # Page cache is warmed during prewarm_all_augmentation_caches()
                self._mmap_cache = np.load(self._mmap_path, mmap_mode='r')
                if self._mmap_cache.shape[0] >= self.cache_size:
                    _CACHE_INITIALIZED.add(self._key)
                    return
            except Exception:
                self._mmap_cache = None
        
        if self._key in _CACHE_INITIALIZED:
            return
        
        pid = os.getpid()
        print(f"[{self.cache_type}Cache pid={pid}] Computing {self.cache_size} masks of shape {self.shape}...")
        
        masks = []
        base_seed = get_cache_seed()
        for i in range(self.cache_size):
            mask = self._generate_mask(seed=base_seed + i * _SEED_MULTIPLIER)
            masks.append(mask.astype(np.float32))
        
        cache_array = np.stack(masks, axis=0)
        _CACHE_STORAGE[self._key] = cache_array
        _CACHE_INITIALIZED.add(self._key)
        
        # Save to memory-mapped file for workers
        try:
            np.save(self._mmap_path, cache_array)
            print(f"[{self.cache_type}Cache pid={pid}] Cache saved to {self._mmap_path}")
        except Exception as e:
            print(f"[{self.cache_type}Cache pid={pid}] Warning: failed to save cache: {e}")
        
        print(f"[{self.cache_type}Cache pid={pid}] Cache ready with {len(masks)} masks.")
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        """Generate a single mask. Override in subclasses."""
        raise NotImplementedError("Subclasses must implement _generate_mask")
    
    def get_mask(self, intensity: float = 1.0) -> np.ndarray:
        """
        Get a random mask with random transforms for variety.
        
        Args:
            intensity: Scale factor for the mask
            
        Returns:
            mask: Transformed mask scaled by intensity
        """
        self._ensure_initialized()
        
        # Use mmap cache if available, else in-memory
        if self._mmap_cache is not None:
            cache = self._mmap_cache
        else:
            cache = _CACHE_STORAGE.get(self._key)
            if cache is None:
                raise RuntimeError(f"{self.cache_type} cache not initialized")
        
        # Select random mask
        idx = random.randint(0, len(cache) - 1)
        mask = cache[idx].copy()
        
        # Random transforms for variety
        if random.random() > 0.5:
            mask = np.fliplr(mask)
        if random.random() > 0.5:
            mask = np.flipud(mask)
        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            mask = np.rot90(mask, k)
        
        # Resize if rotation changed dimensions
        if mask.shape[:2] != self.shape:
            from cv2 import resize, INTER_LINEAR
            if mask.ndim == 3:
                mask = resize(mask, (self.shape[1], self.shape[0]), interpolation=INTER_LINEAR)
            else:
                mask = resize(mask, (self.shape[1], self.shape[0]), interpolation=INTER_LINEAR)
        
        return mask * intensity


# =============================================================================
# Specific Cache Implementations
# =============================================================================

class PerlinMaskCache(AugmentationMaskCache):
    """Pre-computed Perlin/fractal noise patterns."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 256, octaves: int = 4):
        self.octaves = octaves
        super().__init__("perlin", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        """Generate fractal Perlin noise."""
        from augmentations import generate_fractal_noise_2d
        
        noise = generate_fractal_noise_2d(
            self.shape,
            octaves=self.octaves,
            seed=seed,
        )
        return noise.astype(np.float32)

class TextureMaskCache(AugmentationMaskCache):
    """Pre-computed texture/grid noise patterns."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 32):
        super().__init__("texture", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        random.seed(seed)  # Also seed Python's random for randint
        H, W = self.shape
        
        # Grid-based texture noise
        grid_size = random.randint(4, 16)
        grid_h = H // grid_size
        grid_w = W // grid_size
        
        # Create small noise grid and upscale
        small_noise = np.random.rand(grid_h, grid_w).astype(np.float32)
        
        from cv2 import resize, INTER_LINEAR
        texture = resize(small_noise, (W, H), interpolation=INTER_LINEAR)
        
        # Normalize to [-1, 1] range
        texture = (texture - 0.5) * 2.0
        return texture


class MoldMaskCache(AugmentationMaskCache):
    """Pre-computed organic mold/fungus patch masks."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 32):
        super().__init__("mold", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        random.seed(seed)
        H, W = self.shape
        
        # Generate mold patches (organic blob shapes)
        mask = np.zeros((H, W), dtype=np.float32)
        num_patches = random.randint(2, 4)
        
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
            
            # Patch size
            size = random.uniform(0.02, 0.08) * min(H, W)
            
            y = np.arange(H)
            x = np.arange(W)
            xx, yy = np.meshgrid(x, y)
            
            # Create organic shape with multiple blobs
            patch = np.zeros((H, W), dtype=np.float32)
            for _ in range(random.randint(3, 6)):
                offset_y = random.uniform(-size * 0.5, size * 0.5)
                offset_x = random.uniform(-size * 0.5, size * 0.5)
                blob_size = size * random.uniform(0.3, 0.8)
                
                dist = np.sqrt((xx - cx - offset_x) ** 2 + (yy - cy - offset_y) ** 2)
                blob = np.clip(1.0 - dist / blob_size, 0, 1) ** 2
                patch = np.maximum(patch, blob)
            
            mask = np.maximum(mask, patch)
        
        return mask


class WaterStainMaskCache(AugmentationMaskCache):
    """Pre-computed water stain/damage masks."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 32):
        super().__init__("water_stain", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        random.seed(seed)
        H, W = self.shape
        
        mask = np.zeros((H, W), dtype=np.float32)
        num_stains = random.randint(1, 3)
        
        for _ in range(num_stains):
            # Random position
            cy = random.uniform(0.1, 0.9) * H
            cx = random.uniform(0.1, 0.9) * W
            
            # Stain size (larger than mold)
            size = random.uniform(0.05, 0.15) * min(H, W)
            
            y = np.arange(H)
            x = np.arange(W)
            xx, yy = np.meshgrid(x, y)
            
            # Irregular organic shape
            stain = np.zeros((H, W), dtype=np.float32)
            for _ in range(random.randint(4, 8)):
                offset_y = random.uniform(-size * 0.7, size * 0.7)
                offset_x = random.uniform(-size * 0.7, size * 0.7)
                blob_size = size * random.uniform(0.4, 1.0)
                
                dist = np.sqrt((xx - cx - offset_x) ** 2 + (yy - cy - offset_y) ** 2)
                blob = np.clip(1.0 - dist / blob_size, 0, 1) ** 1.5
                stain = np.maximum(stain, blob)
            
            mask = np.maximum(mask, stain)
        
        return mask


class VignetteMaskCache(AugmentationMaskCache):
    """Pre-computed vignette (radial darkening) masks."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 16):
        super().__init__("vignette", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        random.seed(seed)
        H, W = self.shape
        
        # Create radial gradient
        y = np.linspace(-1, 1, H)
        x = np.linspace(-1, 1, W)
        xx, yy = np.meshgrid(x, y)
        
        # Random center offset
        cx = random.uniform(-0.1, 0.1)
        cy = random.uniform(-0.1, 0.1)
        
        # Random radius
        radius = random.uniform(0.7, 0.9)
        
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        vignette = np.clip((dist - radius * 0.5) / (radius * 0.5), 0, 1)
        vignette = vignette ** random.uniform(1.5, 2.5)
        
        return vignette.astype(np.float32)


class ScreenGlareMaskCache(AugmentationMaskCache):
    """Pre-computed screen glare/reflection masks."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 16):
        super().__init__("screen_glare", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        random.seed(seed)
        H, W = self.shape
        
        # Create gradient glare
        y = np.linspace(0, 1, H)
        x = np.linspace(0, 1, W)
        xx, yy = np.meshgrid(x, y)
        
        # Random glare position and direction
        cx = random.uniform(0.2, 0.8)
        cy = random.uniform(0.2, 0.8)
        angle = random.uniform(0, 2 * np.pi)
        
        # Elongated ellipse for glare
        a = random.uniform(0.3, 0.6)
        b = random.uniform(0.1, 0.2)
        
        # Rotate coordinates
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        dx = xx - cx
        dy = yy - cy
        rx = dx * cos_a + dy * sin_a
        ry = -dx * sin_a + dy * cos_a
        
        dist = (rx / a) ** 2 + (ry / b) ** 2
        glare = np.clip(1.0 - dist, 0, 1) ** 2
        
        return glare.astype(np.float32)


class ShadowMaskCache(AugmentationMaskCache):
    """Pre-computed shadow overlay masks."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 16):
        super().__init__("shadow", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        random.seed(seed)
        H, W = self.shape
        
        # Create smooth gradient shadow
        y = np.linspace(0, 1, H)
        x = np.linspace(0, 1, W)
        xx, yy = np.meshgrid(x, y)
        
        # Random shadow direction
        angle = random.uniform(0, 2 * np.pi)
        shadow = np.sin(xx * np.cos(angle) + yy * np.sin(angle) + random.uniform(0, np.pi))
        shadow = (shadow + 1) / 2  # Normalize to [0, 1]
        
        # Add some noise for realism
        noise = np.random.rand(H // 8, W // 8).astype(np.float32)
        from cv2 import resize, INTER_LINEAR
        noise = resize(noise, (W, H), interpolation=INTER_LINEAR)
        shadow = shadow * 0.8 + noise * 0.2
        
        return shadow.astype(np.float32)


class PaperTextureMaskCache(AugmentationMaskCache):
    """Pre-computed paper texture/grain masks."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 32):
        super().__init__("paper_texture", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        H, W = self.shape
        
        # Fine grain noise at multiple scales
        from cv2 import resize, INTER_LINEAR
        
        texture = np.zeros((H, W), dtype=np.float32)
        
        # Multi-scale noise
        for scale, weight in [(4, 0.5), (8, 0.3), (16, 0.2)]:
            small = np.random.rand(H // scale, W // scale).astype(np.float32)
            large = resize(small, (W, H), interpolation=INTER_LINEAR)
            texture += large * weight
        
        # Normalize to [-1, 1]
        texture = (texture - 0.5) * 2.0
        return texture


class MoireMaskCache(AugmentationMaskCache):
    """Pre-computed moiré interference pattern masks."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 16):
        super().__init__("moire", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        random.seed(seed)
        H, W = self.shape
        
        y = np.arange(H)
        x = np.arange(W)
        xx, yy = np.meshgrid(x, y)
        
        # Random frequency and angle
        freq = random.uniform(0.015, 0.03)
        angle = random.uniform(0, np.pi)
        
        # Create moiré pattern
        pattern = np.sin(2 * np.pi * freq * (xx * np.cos(angle) + yy * np.sin(angle)))
        pattern = (pattern + 1) / 2  # Normalize to [0, 1]
        
        return pattern.astype(np.float32)


class FoldCreaseMaskCache(AugmentationMaskCache):
    """Pre-computed fold/crease line masks."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 16):
        super().__init__("fold_crease", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        random.seed(seed)
        H, W = self.shape
        
        mask = np.zeros((H, W), dtype=np.float32)
        
        # Create 1-2 fold lines
        num_folds = random.randint(1, 2)
        
        for _ in range(num_folds):
            # Mostly horizontal or vertical folds
            if random.random() > 0.5:
                # Horizontal fold
                y_pos = int(random.uniform(0.2, 0.8) * H)
                thickness = int(random.uniform(2, 6))
                mask[max(0, y_pos - thickness):min(H, y_pos + thickness), :] = 1.0
            else:
                # Vertical fold
                x_pos = int(random.uniform(0.2, 0.8) * W)
                thickness = int(random.uniform(2, 6))
                mask[:, max(0, x_pos - thickness):min(W, x_pos + thickness)] = 1.0
        
        # Blur to soften edges
        from cv2 import GaussianBlur
        mask = GaussianBlur(mask, (15, 15), 5)
        
        return mask


class GaussianNoiseMaskCache(AugmentationMaskCache):
    """Pre-computed Gaussian noise arrays."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 32):
        super().__init__("gaussian_noise", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        H, W = self.shape
        
        # Generate normalized Gaussian noise for each channel
        noise = np.random.randn(H, W, 3).astype(np.float32)
        return noise


class ColorBleedingMaskCache(AugmentationMaskCache):
    """Pre-computed color bleeding/blur direction masks."""
    
    def __init__(self, shape: Tuple[int, int], cache_size: int = 16):
        super().__init__("color_bleeding", shape, cache_size)
    
    def _generate_mask(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        random.seed(seed)
        H, W = self.shape
        
        # Create directional blur kernel indicator
        y = np.linspace(0, 1, H)
        x = np.linspace(0, 1, W)
        xx, yy = np.meshgrid(x, y)
        
        # Random regions with different intensities
        mask = np.zeros((H, W), dtype=np.float32)
        for _ in range(random.randint(2, 4)):
            cx = random.uniform(0.1, 0.9)
            cy = random.uniform(0.1, 0.9)
            size = random.uniform(0.1, 0.3)
            
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            blob = np.clip(1.0 - dist / size, 0, 1)
            mask = np.maximum(mask, blob)
        
        return mask


# =============================================================================
# Cache Management Functions
# =============================================================================

# Registry of all cache classes
CACHE_REGISTRY = {
    'perlin': (PerlinMaskCache, 256),
    'texture': (TextureMaskCache, 32),
    'mold': (MoldMaskCache, 32),
    'water_stain': (WaterStainMaskCache, 32),
    'vignette': (VignetteMaskCache, 16),
    'screen_glare': (ScreenGlareMaskCache, 16),
    'shadow': (ShadowMaskCache, 16),
    'paper_texture': (PaperTextureMaskCache, 32),
    'moire': (MoireMaskCache, 16),
    'fold_crease': (FoldCreaseMaskCache, 16),
    'gaussian_noise': (GaussianNoiseMaskCache, 32),
    'color_bleeding': (ColorBleedingMaskCache, 16),
}


def prewarm_all_augmentation_caches(
    shape: Tuple[int, int],
    config: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str] = None,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """
    Pre-warm all augmentation caches with optional distributed computation.
    
    Call this in the main process BEFORE creating DataLoader to ensure
    workers can load pre-computed masks from memory-mapped files.
    
    If cache files already exist from a previous run, they will be reused
    (not recomputed), saving significant startup time.
    
    For DDP training, pass rank and world_size to distribute cache computation
    across multiple processes. Each rank computes its assigned subset, then
    loads the caches computed by other ranks.
    
    Args:
        shape: (H, W) shape of augmentation masks (should match model_input_size)
        config: Optional augmentation config to determine which caches to warm
                and their sizes (e.g., texture_cache_size, mold_cache_size).
                Can also include 'augmentation_cache_dir' to set cache directory.
        cache_dir: Optional directory for cache files. If not specified, uses
                   config['augmentation_cache_dir'] or default './augmentation_cache/'
        rank: DDP rank (0-indexed). Each rank computes different cache types.
        world_size: Total number of DDP processes.
    """
    # Set cache directory if specified
    if cache_dir is not None:
        set_cache_dir(cache_dir)
    elif config is not None and 'augmentation_cache_dir' in config:
        set_cache_dir(config['augmentation_cache_dir'])
    
    # Set cache seed if specified in config
    if config is not None and 'cache_seed' in config:
        set_cache_seed(int(config['cache_seed']))
    
    pid = os.getpid()
    cache_path = get_cache_dir()
    print(f"[prewarm_all_caches rank={rank} pid={pid}] Cache directory: {cache_path}")
    print(f"[prewarm_all_caches rank={rank}] Pre-warming augmentation caches for shape {shape}...")
    
    # Mapping from cache type to config keys (prob_key, cache_size_key)
    cache_config_map = {
        'perlin': ('perlin_prob', 'perlin_cache_size'),
        'texture': ('texture_prob', 'texture_cache_size'),
        'mold': ('mold_prob', 'mold_cache_size'),
        'water_stain': ('water_stain_prob', 'water_stain_cache_size'),
        'vignette': ('vignetting_prob', 'vignetting_cache_size'),
        'screen_glare': ('screen_glare_prob', 'screen_glare_cache_size'),
        'shadow': ('shadow_prob', 'shadow_cache_size'),
        'paper_texture': ('paper_texture_prob', 'paper_texture_cache_size'),
        'moire': ('moire_prob', 'moire_cache_size'),
        'fold_crease': ('fold_crease_prob', 'fold_crease_cache_size'),
        'gaussian_noise': ('gaussian_noise_prob', 'gaussian_noise_cache_size'),
        'color_bleeding': ('color_bleeding_prob', 'color_bleeding_cache_size'),
    }
    
    # Default cache size if not specified
    default_cache_size = 512
    
    # Determine which caches to warm based on config
    caches_to_warm = []
    cache_sizes = {}
    
    if config is None:
        for cache_type in CACHE_REGISTRY.keys():
            caches_to_warm.append(cache_type)
            cache_sizes[cache_type] = default_cache_size
    else:
        for cache_type, (prob_key, size_key) in cache_config_map.items():
            if config.get(prob_key, 0) > 0:
                caches_to_warm.append(cache_type)
                cache_sizes[cache_type] = int(config.get(size_key, default_cache_size))
    
    total = len(caches_to_warm)
    
    # NEW STRATEGY: Process cache types sequentially, but distribute work within each cache
    # across all ranks. This eliminates idle time and balances load better.
    
    computed_count = 0
    loaded_count = 0
    
    # Process each cache type sequentially
    for cache_type in caches_to_warm:
        cache_cls, _ = CACHE_REGISTRY[cache_type]
        cache_size = cache_sizes.get(cache_type, default_cache_size)
        cache_file = _get_cache_path(cache_type, shape, cache_size)
        
        # Check if final cache already exists
        if os.path.exists(cache_file):
            try:
                existing = np.load(cache_file, mmap_mode='r')
                if existing.shape[0] >= cache_size:
                    if rank == 0:
                        print(f"[prewarm_all_caches rank={rank}] {cache_type}: using existing cache (size={cache_size})")
                    loaded_count += 1
                    continue
            except Exception:
                pass
        
        # Compute partial cache for this rank
        # Each rank computes masks at indices: rank, rank+world_size, rank+2*world_size, ...
        cache_instance = cache_cls(shape, cache_size)
        my_indices = list(range(rank, cache_size, world_size))
        
        if rank == 0:
            print(f"[prewarm_all_caches rank={rank}] Computing {cache_type} cache (size={cache_size}) collaboratively...")
        
        # Compute masks for this rank's indices
        base_seed = get_cache_seed()
        my_masks = []
        for i in my_indices:
            mask = cache_instance._generate_mask(seed=base_seed + i * _SEED_MULTIPLIER)
            my_masks.append(mask.astype(np.float32))
        
        # Save partial results to temporary file
        import hashlib
        hash_suffix = hashlib.md5(f"{cache_type}_{shape}_{cache_size}".encode()).hexdigest()[:8]
        partial_file = os.path.join(cache_path, f"aug_cache_{cache_type}_rank{rank}_partial_{hash_suffix}.npy")
        
        if my_masks:
            partial_array = np.stack(my_masks, axis=0)
            np.save(partial_file, partial_array)
            if rank == 0 or world_size == 1:
                print(f"[prewarm_all_caches rank={rank}] {cache_type}: computed {len(my_masks)} masks (indices {my_indices[0]}..{my_indices[-1]})")
        
        # Wait for all ranks to finish their partial computations
        if world_size > 1:
            import time
            max_wait = 14400  # 4 hours
            poll_interval = 1.0
            waited = 0
            
            while waited < max_wait:
                all_partials_ready = True
                for r in range(world_size):
                    r_partial_file = os.path.join(cache_path, f"aug_cache_{cache_type}_rank{r}_partial_{hash_suffix}.npy")
                    if not os.path.exists(r_partial_file):
                        all_partials_ready = False
                        break
                
                if all_partials_ready:
                    break
                
                time.sleep(poll_interval)
                waited += poll_interval
            
            if waited >= max_wait:
                print(f"[prewarm_all_caches rank={rank}] WARNING: Timeout waiting for partial caches of {cache_type}")
                continue
        
        # Rank 0 merges all partial files into final cache
        if rank == 0:
            all_masks = [None] * cache_size
            
            for r in range(world_size):
                r_partial_file = os.path.join(cache_path, f"aug_cache_{cache_type}_rank{r}_partial_{hash_suffix}.npy")
                if os.path.exists(r_partial_file):
                    r_partial = np.load(r_partial_file)
                    r_indices = list(range(r, cache_size, world_size))
                    for idx, mask in zip(r_indices, r_partial):
                        all_masks[idx] = mask
            
            # Stack and save final cache
            final_array = np.stack(all_masks, axis=0)
            np.save(cache_file, final_array)
            print(f"[prewarm_all_caches rank={rank}] {cache_type}: merged and saved to {cache_file}")
            
            # Clean up partial files
            for r in range(world_size):
                r_partial_file = os.path.join(cache_path, f"aug_cache_{cache_type}_rank{r}_partial_{hash_suffix}.npy")
                try:
                    if os.path.exists(r_partial_file):
                        os.remove(r_partial_file)
                except Exception:
                    pass
        
        # Wait for rank 0 to finish merging
        if world_size > 1:
            import time
            max_wait = 300  # 5 minutes for merge
            poll_interval = 0.5
            waited = 0
            
            while waited < max_wait:
                if os.path.exists(cache_file):
                    break
                time.sleep(poll_interval)
                waited += poll_interval
            
            if waited >= max_wait:
                print(f"[prewarm_all_caches rank={rank}] WARNING: Timeout waiting for merged cache file {cache_type}")
        
        computed_count += 1
    
    print(f"[prewarm_all_caches rank={rank}] Done: {computed_count} computed, {loaded_count} loaded.")
    
    # Save cache sizes to disk for workers to use
    global _CACHE_SIZES
    _CACHE_SIZES.update(cache_sizes)
    _save_cache_sizes()
    print(f"[prewarm_all_caches rank={rank}] Cache sizes saved for workers.")
    
    # CRITICAL: Warm the OS page cache by reading all cache files
    # This ensures workers can access the data quickly via mmap
    print(f"[prewarm_all_caches rank={rank}] Warming page cache for all augmentation files...")
    import time
    warm_start = time.time()
    for cache_type in caches_to_warm:
        cache_size = cache_sizes.get(cache_type, default_cache_size)
        cache_file = _get_cache_path(cache_type, shape, cache_size)
        if os.path.exists(cache_file):
            try:
                # Load via mmap and read all data to warm page cache
                data = np.load(cache_file, mmap_mode='r')
                _ = data.sum()  # Force read all pages into memory
                del data
            except Exception as e:
                print(f"[prewarm_all_caches rank={rank}] Warning: failed to warm {cache_type}: {e}")
    warm_time = time.time() - warm_start
    print(f"[prewarm_all_caches rank={rank}] Page cache warmed in {warm_time:.1f}s")


def get_cache(cache_type: str, shape: Tuple[int, int], cache_size: Optional[int] = None) -> AugmentationMaskCache:
    """Get a cache instance by type and shape.
    
    Args:
        cache_type: Type of cache (e.g., 'texture', 'mold')
        shape: (H, W) shape of masks
        cache_size: Number of masks in cache. If None, uses the size from prewarming.
    """
    if cache_type not in CACHE_REGISTRY:
        raise ValueError(f"Unknown cache type: {cache_type}")
    
    # If no size specified, look up the prewarmed size
    if cache_size is None:
        cache_size = get_cache_size(cache_type)
    
    cache_cls, _ = CACHE_REGISTRY[cache_type]
    cache = cache_cls(shape, cache_size)
    return cache
