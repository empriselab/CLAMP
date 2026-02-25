"""
Haptic Time Series Data Augmentation Module

This module provides data augmentation techniques specifically designed for 
haptic sensor time series data. These augmentations help improve model 
generalization by simulating variations in:
- Sensor noise and calibration differences
- Grasp timing and duration variations
- Multi-sensor synchronization offsets
- Environmental variations

Key augmentations:
1. Temporal augmentations (jitter, scaling, warping)
2. Magnitude augmentations (scaling, noise injection)
3. Sensor-specific augmentations (per-channel variations)
4. Mixup and cutmix for haptic data
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple, List, Union
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


class HapticTimeSeriesAugmentation:
    """
    Collection of augmentation techniques for haptic time series data.
    
    Designed to work with CLAMP dataset format:
    - Input shape: (channels, sequence_length) = (9, 491)
    - Channels: force, thermal, IMU, contact microphone, etc.
    """
    
    def __init__(
        self,
        p_jitter: float = 0.5,
        p_scaling: float = 0.5,
        p_time_warp: float = 0.3,
        p_window_slice: float = 0.3,
        p_channel_dropout: float = 0.2,
        p_gaussian_noise: float = 0.5,
        p_magnitude_warp: float = 0.3,
        seed: Optional[int] = None
    ):
        """
        Args:
            p_jitter: Probability of applying jittering
            p_scaling: Probability of applying scaling
            p_time_warp: Probability of applying time warping
            p_window_slice: Probability of applying window slicing
            p_channel_dropout: Probability of dropping channels
            p_gaussian_noise: Probability of adding Gaussian noise
            p_magnitude_warp: Probability of magnitude warping
            seed: Random seed for reproducibility
        """
        self.p_jitter = p_jitter
        self.p_scaling = p_scaling
        self.p_time_warp = p_time_warp
        self.p_window_slice = p_window_slice
        self.p_channel_dropout = p_channel_dropout
        self.p_gaussian_noise = p_gaussian_noise
        self.p_magnitude_warp = p_magnitude_warp
        
        if seed is not None:
            np.random.seed(seed)
            
    def __call__(
        self, 
        x: np.ndarray, 
        augment_all: bool = False
    ) -> np.ndarray:
        """
        Apply random augmentations to haptic time series.
        
        Args:
            x: Input array of shape (channels, seq_len)
            augment_all: If True, apply all augmentations; otherwise random selection
            
        Returns:
            Augmented array of same shape
        """
        x = x.copy()
        
        if augment_all or np.random.random() < self.p_jitter:
            x = self.jitter(x)
            
        if augment_all or np.random.random() < self.p_scaling:
            x = self.scaling(x)
            
        if augment_all or np.random.random() < self.p_gaussian_noise:
            x = self.gaussian_noise(x)
            
        if augment_all or np.random.random() < self.p_time_warp:
            x = self.time_warp(x)
            
        if augment_all or np.random.random() < self.p_magnitude_warp:
            x = self.magnitude_warp(x)
            
        if augment_all or np.random.random() < self.p_channel_dropout:
            x = self.channel_dropout(x)
            
        if augment_all or np.random.random() < self.p_window_slice:
            x = self.window_slice(x)
            
        return x
    
    def jitter(
        self, 
        x: np.ndarray, 
        sigma: float = 0.03
    ) -> np.ndarray:
        """
        Add random jitter to the time series.
        Simulates sensor measurement noise.
        
        Args:
            x: Input array of shape (channels, seq_len)
            sigma: Standard deviation of noise relative to signal std
            
        Returns:
            Jittered array
        """
        noise = np.random.randn(*x.shape) * sigma * np.std(x, axis=1, keepdims=True)
        return x + noise
    
    def scaling(
        self, 
        x: np.ndarray, 
        sigma: float = 0.1
    ) -> np.ndarray:
        """
        Apply random scaling to the magnitude.
        Simulates sensor calibration variations.
        
        Args:
            x: Input array of shape (channels, seq_len)
            sigma: Standard deviation of scaling factor
            
        Returns:
            Scaled array
        """
        factor = np.random.normal(1.0, sigma, (x.shape[0], 1))
        return x * factor
    
    def gaussian_noise(
        self, 
        x: np.ndarray, 
        sigma_range: Tuple[float, float] = (0.01, 0.05)
    ) -> np.ndarray:
        """
        Add channel-specific Gaussian noise.
        Different channels may have different noise levels.
        
        Args:
            x: Input array
            sigma_range: Range for noise standard deviation
            
        Returns:
            Noisy array
        """
        sigma = np.random.uniform(*sigma_range)
        channel_scales = np.abs(x).mean(axis=1, keepdims=True) + 1e-8
        noise = np.random.randn(*x.shape) * sigma * channel_scales
        return x + noise
    
    def time_warp(
        self, 
        x: np.ndarray, 
        sigma: float = 0.2, 
        num_knots: int = 4
    ) -> np.ndarray:
        """
        Apply smooth time warping using cubic splines.
        Simulates variations in grasp timing and speed.
        
        Args:
            x: Input array of shape (channels, seq_len)
            sigma: Standard deviation for warping
            num_knots: Number of knots for spline interpolation
            
        Returns:
            Time-warped array
        """
        seq_len = x.shape[1]
        orig_steps = np.arange(seq_len)
        
        random_warps = np.random.normal(
            loc=1.0, 
            scale=sigma, 
            size=(num_knots + 2,)
        )
        random_warps[0] = 1.0
        random_warps[-1] = 1.0
        
        warp_steps = np.linspace(0, seq_len - 1, num_knots + 2)
        
        cs = CubicSpline(warp_steps, random_warps * warp_steps)
        warped_steps = cs(orig_steps)
        warped_steps = np.clip(warped_steps, 0, seq_len - 1)
        
        warped_x = np.zeros_like(x)
        for i in range(x.shape[0]):
            warped_x[i] = np.interp(orig_steps, warped_steps, x[i])
            
        return warped_x
    
    def magnitude_warp(
        self, 
        x: np.ndarray, 
        sigma: float = 0.2, 
        num_knots: int = 4
    ) -> np.ndarray:
        """
        Apply smooth magnitude warping.
        Simulates gradual changes in sensor sensitivity over time.
        
        Args:
            x: Input array
            sigma: Standard deviation for warping
            num_knots: Number of knots for spline
            
        Returns:
            Magnitude-warped array
        """
        seq_len = x.shape[1]
        
        warp_knots = np.random.normal(loc=1.0, scale=sigma, size=(num_knots + 2,))
        warp_steps = np.linspace(0, seq_len - 1, num_knots + 2)
        
        cs = CubicSpline(warp_steps, warp_knots)
        warp_curve = cs(np.arange(seq_len))
        
        return x * warp_curve
    
    def channel_dropout(
        self, 
        x: np.ndarray, 
        drop_prob: float = 0.1,
        max_channels: int = 2
    ) -> np.ndarray:
        """
        Randomly drop sensor channels.
        Simulates sensor failures or missing data.
        
        Args:
            x: Input array
            drop_prob: Probability of dropping each channel
            max_channels: Maximum number of channels to drop
            
        Returns:
            Array with some channels zeroed
        """
        num_channels = x.shape[0]
        num_to_drop = min(
            np.random.binomial(num_channels, drop_prob),
            max_channels
        )
        
        if num_to_drop > 0:
            channels_to_drop = np.random.choice(
                num_channels, 
                size=num_to_drop, 
                replace=False
            )
            x = x.copy()
            x[channels_to_drop] = 0
            
        return x
    
    def window_slice(
        self, 
        x: np.ndarray, 
        reduce_ratio_range: Tuple[float, float] = (0.8, 0.95)
    ) -> np.ndarray:
        """
        Extract a random window and resize to original length.
        Simulates variations in contact duration.
        
        Args:
            x: Input array
            reduce_ratio_range: Range for window size as fraction of original
            
        Returns:
            Window-sliced array
        """
        seq_len = x.shape[1]
        reduce_ratio = np.random.uniform(*reduce_ratio_range)
        window_size = int(seq_len * reduce_ratio)
        
        start = np.random.randint(0, seq_len - window_size + 1)
        window = x[:, start:start + window_size]
        
        resized = np.zeros_like(x)
        for i in range(x.shape[0]):
            resized[i] = np.interp(
                np.linspace(0, window_size - 1, seq_len),
                np.arange(window_size),
                window[i]
            )
            
        return resized
    
    def permutation(
        self, 
        x: np.ndarray, 
        max_segments: int = 5
    ) -> np.ndarray:
        """
        Randomly permute segments of the time series.
        Helps learn order-invariant features.
        
        Args:
            x: Input array
            max_segments: Maximum number of segments
            
        Returns:
            Permuted array
        """
        seq_len = x.shape[1]
        num_segments = np.random.randint(2, max_segments + 1)
        
        split_points = sorted(np.random.choice(
            range(1, seq_len), 
            size=num_segments - 1, 
            replace=False
        ))
        split_points = [0] + split_points + [seq_len]
        
        segments = [x[:, split_points[i]:split_points[i+1]] for i in range(num_segments)]
        np.random.shuffle(segments)
        
        return np.concatenate(segments, axis=1)
    
    def smooth(
        self, 
        x: np.ndarray, 
        sigma_range: Tuple[float, float] = (1, 3)
    ) -> np.ndarray:
        """
        Apply Gaussian smoothing.
        Simulates lower sampling rate or filtering.
        
        Args:
            x: Input array
            sigma_range: Range for Gaussian sigma
            
        Returns:
            Smoothed array
        """
        sigma = np.random.uniform(*sigma_range)
        smoothed = np.zeros_like(x)
        for i in range(x.shape[0]):
            smoothed[i] = gaussian_filter1d(x[i], sigma)
        return smoothed


class HapticMixup:
    """
    Mixup augmentation for haptic data.
    
    Creates virtual training examples by linear interpolation
    between pairs of samples and their labels.
    """
    
    def __init__(self, alpha: float = 0.4):
        """
        Args:
            alpha: Beta distribution parameter for mixing coefficient
        """
        self.alpha = alpha
        
    def __call__(
        self, 
        x1: np.ndarray, 
        x2: np.ndarray, 
        y1: int, 
        y2: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mix two samples and their labels.
        
        Args:
            x1, x2: Input arrays
            y1, y2: Labels (as integers)
            
        Returns:
            mixed_x: Mixed input
            mixed_y: Mixed label (soft label as probability distribution)
        """
        lam = np.random.beta(self.alpha, self.alpha)
        
        mixed_x = lam * x1 + (1 - lam) * x2
        
        num_classes = max(y1, y2) + 1
        mixed_y = np.zeros(num_classes)
        mixed_y[y1] = lam
        mixed_y[y2] = 1 - lam
        
        return mixed_x, mixed_y


class HapticCutMix:
    """
    CutMix augmentation for haptic time series.
    
    Replaces a segment of one sample with a segment from another,
    creating more challenging training examples.
    """
    
    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: Beta distribution parameter
        """
        self.alpha = alpha
        
    def __call__(
        self, 
        x1: np.ndarray, 
        x2: np.ndarray, 
        y1: int, 
        y2: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply CutMix to two samples.
        
        Args:
            x1, x2: Input arrays of shape (channels, seq_len)
            y1, y2: Labels
            
        Returns:
            mixed_x: CutMixed input
            mixed_y: Mixed label
        """
        seq_len = x1.shape[1]
        lam = np.random.beta(self.alpha, self.alpha)
        
        cut_len = int(seq_len * (1 - lam))
        cut_start = np.random.randint(0, seq_len - cut_len + 1)
        cut_end = cut_start + cut_len
        
        mixed_x = x1.copy()
        mixed_x[:, cut_start:cut_end] = x2[:, cut_start:cut_end]
        
        lam_actual = 1 - cut_len / seq_len
        
        num_classes = max(y1, y2) + 1
        mixed_y = np.zeros(num_classes)
        mixed_y[y1] = lam_actual
        mixed_y[y2] = 1 - lam_actual
        
        return mixed_x, mixed_y


class SensorSpecificAugmentation:
    """
    Augmentations tailored to specific sensor modalities in CLAMP.
    
    Different sensors have different noise characteristics and
    should be augmented differently.
    """
    
    FORCE_CHANNELS = [0, 7]
    THERMAL_CHANNELS = [1, 2, 3, 4]
    AUDIO_CHANNELS = [5]
    IMU_CHANNELS = [6, 8]
    IMPEDANCE_CHANNELS = [9]
    
    def __init__(self):
        self.force_aug = HapticTimeSeriesAugmentation(
            p_jitter=0.5, p_scaling=0.3, p_gaussian_noise=0.3
        )
        self.thermal_aug = HapticTimeSeriesAugmentation(
            p_jitter=0.3, p_scaling=0.2, p_magnitude_warp=0.4
        )
        self.audio_aug = HapticTimeSeriesAugmentation(
            p_jitter=0.6, p_scaling=0.4, p_gaussian_noise=0.5
        )
        self.imu_aug = HapticTimeSeriesAugmentation(
            p_jitter=0.4, p_scaling=0.3, p_time_warp=0.3
        )
        
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Apply sensor-specific augmentations.
        
        Args:
            x: Input array of shape (channels, seq_len)
            
        Returns:
            Augmented array
        """
        x = x.copy()
        num_channels = x.shape[0]
        
        for ch in self.FORCE_CHANNELS:
            if ch < num_channels:
                x[ch:ch+1] = self.force_aug(x[ch:ch+1])
                
        for ch in self.THERMAL_CHANNELS:
            if ch < num_channels:
                x[ch:ch+1] = self.thermal_aug(x[ch:ch+1])
                
        for ch in self.AUDIO_CHANNELS:
            if ch < num_channels:
                x[ch:ch+1] = self.audio_aug(x[ch:ch+1])
                
        for ch in self.IMU_CHANNELS:
            if ch < num_channels:
                x[ch:ch+1] = self.imu_aug(x[ch:ch+1])
                
        return x


class AugmentedHapticDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset wrapper with on-the-fly augmentation.
    """
    
    def __init__(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        vision_probs: Optional[np.ndarray] = None,
        augmentation: Optional[HapticTimeSeriesAugmentation] = None,
        use_mixup: bool = False,
        mixup_alpha: float = 0.4
    ):
        """
        Args:
            data: Haptic data array of shape (N, channels, seq_len)
            labels: Labels array of shape (N,)
            vision_probs: Optional vision probabilities
            augmentation: Augmentation object
            use_mixup: Whether to use mixup
            mixup_alpha: Mixup alpha parameter
        """
        self.data = data
        self.labels = labels
        self.vision_probs = vision_probs
        self.augmentation = augmentation
        self.use_mixup = use_mixup
        self.mixup = HapticMixup(alpha=mixup_alpha) if use_mixup else None
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx].copy()
        y = self.labels[idx]
        
        if self.augmentation is not None:
            x = self.augmentation(x)
            
        if self.use_mixup and self.training and np.random.random() < 0.5:
            idx2 = np.random.randint(len(self.data))
            x2 = self.data[idx2].copy()
            if self.augmentation is not None:
                x2 = self.augmentation(x2)
            y2 = self.labels[idx2]
            x, y = self.mixup(x, x2, y, y2)
        
        result = {
            'haptic': torch.tensor(x, dtype=torch.float32),
            'label': torch.tensor(y, dtype=torch.long if isinstance(y, int) else torch.float32)
        }
        
        if self.vision_probs is not None:
            result['vision_probs'] = torch.tensor(
                self.vision_probs[idx], 
                dtype=torch.float32
            )
            
        return result
