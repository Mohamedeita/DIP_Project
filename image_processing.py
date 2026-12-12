"""Hand-written image processing routines for the DIP course project."""

import math
from collections import deque

import numpy as np


def to_gray(image):
    if image.ndim == 2:
        return image.astype(np.uint8)
    rgb = image[:, :, :3].astype(np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return np.clip(gray, 0, 255).astype(np.uint8)


def to_binary(image, threshold=128):
    gray = to_gray(image)
    return np.where(gray >= threshold, 255, 0).astype(np.uint8)


def adjust_brightness(image, amount=30):
    return np.clip(image.astype(np.int16) + amount, 0, 255).astype(np.uint8)


def contrast_stretch(image):
    data = image.astype(np.float32)
    low, high = float(data.min()), float(data.max())
    if high == low:
        return image.copy()
    return np.clip((data - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)


def histogram_equalization(image):
    gray = to_gray(image)
    hist = np.zeros(256, dtype=np.int64)
    for value in gray.flat:
        hist[int(value)] += 1
    cdf = np.cumsum(hist)
    nonzero = cdf[cdf > 0]
    if len(nonzero) == 0 or nonzero[-1] == nonzero[0]:
        return gray.copy()
    lut = np.clip((cdf - nonzero[0]) * 255.0 / (gray.size - nonzero[0]), 0, 255).astype(np.uint8)
    return lut[gray]


def gamma_correction(image, gamma=1.5):
    gamma = max(float(gamma), 0.05)
    lut = np.array([round(((i / 255.0) ** (1.0 / gamma)) * 255) for i in range(256)], dtype=np.uint8)
    return lut[image]


def _convolve_channel(channel, kernel):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(channel.astype(np.float32), ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros(channel.shape, dtype=np.float32)
    for y in range(channel.shape[0]):
        for x in range(channel.shape[1]):
            region = padded[y:y + kh, x:x + kw]
            out[y, x] = np.sum(region * kernel)
    return out


def _apply_kernel(image, kernel):
    if image.ndim == 2:
        return np.clip(_convolve_channel(image, kernel), 0, 255).astype(np.uint8)
    channels = [_convolve_channel(image[:, :, c], kernel) for c in range(image.shape[2])]
    return np.clip(np.stack(channels, axis=2), 0, 255).astype(np.uint8)


def average_filter(image, size=3):
    size = max(3, min(15, int(size) | 1))
    return _apply_kernel(image, np.ones((size, size), dtype=np.float32) / (size * size))


def median_filter(image, size=3):
    size = max(3, min(15, int(size) | 1))
    pad = size // 2
    if image.ndim == 2:
        channels = [image]
        squeeze = True
    else:
        channels = [image[:, :, c] for c in range(image.shape[2])]
        squeeze = False
    results = []
    for channel in channels:
        padded = np.pad(channel, pad, mode="edge")
        out = np.zeros_like(channel)
        for y in range(channel.shape[0]):
            for x in range(channel.shape[1]):
                out[y, x] = np.median(padded[y:y + size, x:x + size])
        results.append(out)
    return results[0] if squeeze else np.stack(results, axis=2)


def gaussian_filter(image, size=5, sigma=1.0):
    size = max(3, min(15, int(size) | 1))
    sigma = max(float(sigma), 0.1)
    center = size // 2
    kernel = np.zeros((size, size), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            distance = (x - center) ** 2 + (y - center) ** 2
            kernel[y, x] = math.exp(-distance / (2 * sigma * sigma))
    kernel /= kernel.sum()
    return _apply_kernel(image, kernel)


def sobel_edges(image):
    gray = to_gray(image).astype(np.float32)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    gx, gy = _convolve_channel(gray, kx), _convolve_channel(gray, ky)
    magnitude = np.sqrt(gx * gx + gy * gy)
    peak = float(magnitude.max())
    if peak == 0:
        return np.zeros_like(gray, dtype=np.uint8)
    return np.clip(magnitude * 255.0 / peak, 0, 255).astype(np.uint8)


def laplacian_edges(image):
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    return np.clip(np.abs(_convolve_channel(to_gray(image), kernel)), 0, 255).astype(np.uint8)


def sharpen(image, amount=1.0):
    blurred = gaussian_filter(image, 5, 1.0).astype(np.float32)
    result = image.astype(np.float32) + float(amount) * (image.astype(np.float32) - blurred)
    return np.clip(result, 0, 255).astype(np.uint8)


def frequency_filter(image, cutoff=30, mode="gaussian_low"):
    """Apply an ideal or Gaussian frequency-domain low/high pass filter."""
    gray = to_gray(image).astype(np.float32)
    rows, cols = gray.shape
    cy, cx = rows // 2, cols // 2
    yy, xx = np.ogrid[:rows, :cols]
    distance = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    cutoff = max(float(cutoff), 1.0)
    if mode.startswith("ideal"):
        low = (distance <= cutoff).astype(np.float32)
    else:
        low = np.exp(-(distance ** 2) / (2 * cutoff * cutoff)).astype(np.float32)
    mask = low if mode.endswith("low") else 1.0 - low
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    result = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * mask)))
    result -= result.min()
    peak = result.max()
    if peak > 0:
        result *= 255.0 / peak
    return np.clip(result, 0, 255).astype(np.uint8)


def knn_color_segmentation(image, seed_x=0, seed_y=0, neighbors=3):
    """Classify pixels as foreground/background using sampled RGB colors and KNN."""
    if image.ndim == 2:
        rgb = np.repeat(image[:, :, None], 3, axis=2)
    else:
        rgb = image[:, :, :3]
    height, width = rgb.shape[:2]
    sx = max(0, min(width - 1, int(seed_x)))
    sy = max(0, min(height - 1, int(seed_y)))
    step_y, step_x = max(1, height // 30), max(1, width // 30)
    # A small patch around the selected object point is the foreground training set.
    target = rgb[max(0, sy - 1):min(height, sy + 2), max(0, sx - 1):min(width, sx + 2)].reshape(-1, 3)
    # Border colors provide background examples.
    border = np.concatenate((rgb[0::step_y, 0, :], rgb[0::step_y, -1, :],
                             rgb[0, 0::step_y, :], rgb[-1, 0::step_y, :]), axis=0)
    samples = np.concatenate((target, border), axis=0).astype(np.float32)
    labels = np.concatenate((np.ones(len(target), dtype=np.uint8), np.zeros(len(border), dtype=np.uint8)))
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    mask = np.zeros(len(pixels), dtype=np.uint8)
    k = max(1, min(7, int(neighbors), len(samples)))
    # Process chunks to bound temporary memory while keeping distance math in NumPy.
    chunk = 4096
    for start in range(0, len(pixels), chunk):
        part = pixels[start:start + chunk]
        distances = np.sum((part[:, None, :] - samples[None, :, :]) ** 2, axis=2)
        closest = np.argpartition(distances, k - 1, axis=1)[:, :k]
        votes = labels[closest].sum(axis=1)
        mask[start:start + len(part)] = votes * 2 >= k
    return (mask.reshape(height, width) * 255).astype(np.uint8)


def edge_segmentation(image, threshold=45):
    """Find enclosed regions from Sobel edges and fill holes by border flood fill."""
    edges = sobel_edges(image)
    wall = edges >= int(threshold)
    height, width = wall.shape
    exterior = np.zeros_like(wall, dtype=bool)
    queue = deque()
    for x in range(width):
        if not wall[0, x]:
            exterior[0, x] = True
            queue.append((0, x))
        if height > 1 and not wall[height - 1, x] and not exterior[height - 1, x]:
            exterior[height - 1, x] = True
            queue.append((height - 1, x))
    for y in range(height):
        for x in (0, width - 1):
            if not wall[y, x] and not exterior[y, x]:
                exterior[y, x] = True
                queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < height and 0 <= nx < width and not wall[ny, nx] and not exterior[ny, nx]:
                exterior[ny, nx] = True
                queue.append((ny, nx))
    return (~exterior).astype(np.uint8) * 255


OPERATIONS = {
    "grayscale": ("تحويل لرمادي", lambda img, p: to_gray(img)),
    "binary": ("أبيض وأسود", lambda img, p: to_binary(img, p["threshold"])),
    "brighter": ("تفتيح الصورة", lambda img, p: adjust_brightness(img, abs(p["amount"]))),
    "darker": ("تغميق الصورة", lambda img, p: adjust_brightness(img, -abs(p["amount"]))),
    "stretch": ("تحسين التباين (Contrast Stretching)", lambda img, p: contrast_stretch(img)),
    "equalize": ("تسوية Histogram", lambda img, p: histogram_equalization(img)),
    "gamma": ("تصحيح Gamma", lambda img, p: gamma_correction(img, p["gamma"])),
    "average": ("إزالة الضوضاء (Average)", lambda img, p: average_filter(img, p["size"])),
    "median": ("إزالة ضوضاء الملح والفلفل (Median)", lambda img, p: median_filter(img, p["size"])),
    "gaussian": ("تنعيم Gaussian", lambda img, p: gaussian_filter(img, p["size"], p["sigma"])),
    "sobel": ("اكتشاف الحواف (Sobel)", lambda img, p: sobel_edges(img)),
    "laplacian": ("اكتشاف الحواف (Laplacian)", lambda img, p: laplacian_edges(img)),
    "sharpen": ("زيادة الحدة", lambda img, p: sharpen(img, p["strength"])),
    "ideal_low": ("Ideal Low Pass", lambda img, p: frequency_filter(img, p["cutoff"], "ideal_low")),
    "ideal_high": ("Ideal High Pass", lambda img, p: frequency_filter(img, p["cutoff"], "ideal_high")),
    "gaussian_low": ("Gaussian Low Pass", lambda img, p: frequency_filter(img, p["cutoff"], "gaussian_low")),
    "gaussian_high": ("Gaussian High Pass", lambda img, p: frequency_filter(img, p["cutoff"], "gaussian_high")),
    "edge_segmentation": ("فصل الأجسام (حواف وملء الثقوب)", lambda img, p: edge_segmentation(img, p["threshold"])),
    "knn_segmentation": ("فصل الأجسام (KNN للألوان)", lambda img, p: knn_color_segmentation(img, p["seed_x"], p["seed_y"], p["neighbors"])),
}


def apply_operation(image, operation, params):
    if operation not in OPERATIONS:
        raise ValueError("اختار عملية من القائمة")
    return OPERATIONS[operation][1](image, params)
