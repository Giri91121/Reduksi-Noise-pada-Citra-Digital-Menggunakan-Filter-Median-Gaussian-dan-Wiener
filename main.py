import numpy as np
from scipy.signal import wiener
import matplotlib.pyplot as plt
from PIL import Image
import os

# ─────────────────────────────────────────────
# 1. UTILITAS: Load & Save
# ─────────────────────────────────────────────

def load_image(path: str, size: int = 256) -> np.ndarray:
    """Muat gambar, konversi ke grayscale, resize ke size x size."""
    img = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    return np.array(img, dtype=np.float64)

def save_image(array: np.ndarray, path: str):
    """Simpan array NumPy sebagai gambar PNG."""
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(path)


# ─────────────────────────────────────────────
# 2. PENAMBAHAN NOISE
# ─────────────────────────────────────────────

def add_gaussian_noise(img: np.ndarray, mean: float = 0, std: float = 30) -> np.ndarray:
    """Tambahkan Gaussian noise (distribusi normal)."""
    noise = np.random.normal(mean, std, img.shape)
    return np.clip(img + noise, 0, 255)

def add_salt_pepper_noise(img: np.ndarray, ratio: float = 0.07) -> np.ndarray:
    """Tambahkan Salt-and-Pepper noise (piksel putih/hitam acak)."""
    noisy = img.copy()
    n = int(img.size * ratio / 2)
    for val in [255, 0]:  # salt=255, pepper=0
        coords = [np.random.randint(0, s, n) for s in img.shape]
        noisy[tuple(coords)] = val
    return noisy


# ─────────────────────────────────────────────
# 3. FILTER — Semua implementasi manual
# ─────────────────────────────────────────────

def median_filter(img, k=3):
    pad = k // 2
    h, w = img.shape
    padded = np.pad(img, pad, mode='reflect')
    result = np.zeros_like(img)
    for i in range(h):
        for j in range(w):
            result[i, j] = np.median(padded[i:i+k, j:j+k])
    return result


def gaussian_kernel(size, sigma):
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    # Persamaan: h(x,y) = exp(-(x2+y2)/(2*sigma2)) / (2*pi*sigma2)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return k / k.sum() # normalisasi agar total bobot = 1
 
def convolve2d(img, kernel):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph,ph),(pw,pw)), mode='reflect')
    flipped = kernel[::-1, ::-1] # flip kernel (konvolusi sejati)
    result = np.zeros_like(img, dtype=np.float64)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            result[i,j] = np.sum(padded[i:i+kh, j:j+kw] * flipped)
    return result
 
def gaussian_filter(img, size=5, sigma=1.5):
    return convolve2d(img, gaussian_kernel(size, sigma))

def wiener_filter(img, k=5):
    """
    Filter Wiener manual. Persamaan per piksel:
    g(x,y) = mu + ((sigma2 - N2) / sigma2) * (f(x,y) - mu)
    """
    pad = k // 2
    h, w = img.shape
    padded = np.pad(img, pad, mode='reflect')
    
    # -- Langkah 1: Hitung local mean (mu) dan local variance (sigma2) -
    local_mean = np.zeros((h, w), dtype=np.float64)
    local_var = np.zeros((h, w), dtype=np.float64)
    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k] # window k x k
    local_mean[i,j] = np.mean(window) # mu
    local_var[i,j] = np.var(window) # sigma2
    
    # -- Langkah 2: Estimasi noise power (N2) -
    N2 = np.mean(local_var) # rata-rata semua sigma2 di seluruh citra
    
    # -- Langkah 3: Terapkan persamaan Wiener -
    # g = mu + ((sigma2 - N2) / sigma2) * (f - mu)
    sigma2 = local_var
    mu = local_mean
    g = mu + ((sigma2 - N2) / np.maximum(sigma2, N2)) * (img - mu)
    return np.clip(g, 0, 255)


# ─────────────────────────────────────────────
# 4. METRIK KUALITAS
# ─────────────────────────────────────────────

def mse(original: np.ndarray, filtered: np.ndarray) -> float:
    """Mean Squared Error — semakin kecil semakin baik."""
    return np.mean((original - np.clip(filtered, 0, 255))**2)

def psnr(original: np.ndarray, filtered: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio (dB) — semakin besar semakin baik."""
    m = mse(original, filtered)
    return float('inf') if m == 0 else 10 * np.log10(max_val**2 / m)

def snr(original: np.ndarray, filtered: np.ndarray) -> float:
    """Signal-to-Noise Ratio (dB) — semakin besar semakin baik."""
    signal_p = np.mean(original**2)
    noise_p  = np.mean((original - np.clip(filtered, 0, 255))**2)
    return float('inf') if noise_p == 0 else 10 * np.log10(signal_p / noise_p)


# ─────────────────────────────────────────────
# 5. VISUALISASI
# ─────────────────────────────────────────────

def plot_experiment(original, noisy, results: dict, title: str, outpath: str):
    """Plot perbandingan citra + histogram untuk semua metode."""
    n = len(results)
    fig, axes = plt.subplots(2, n + 2, figsize=(3.5 * (n + 2), 7))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    all_imgs = [("Original", original), ("Noisy", noisy)] + list(results.items())
    hist_colors = ['steelblue', 'tomato', 'mediumseagreen', 'orchid', 'goldenrod']

    for col, (name, img) in enumerate(all_imgs):
        clipped = np.clip(img, 0, 255)
        # Baris atas: gambar
        axes[0, col].imshow(clipped, cmap='gray', vmin=0, vmax=255)
        p = psnr(original, clipped) if col > 0 else None
        label = name if p is None else f"{name}\nPSNR: {p:.1f} dB"
        axes[0, col].set_title(label, fontsize=9, fontweight='bold' if col == 0 else 'normal')
        axes[0, col].axis('off')
        # Baris bawah: histogram
        axes[1, col].hist(clipped.flatten(), bins=64, color=hist_colors[col], alpha=0.85, edgecolor='none')
        axes[1, col].set_title(f"Hist: {name}", fontsize=8)
        axes[1, col].set_xlim(0, 255)
        axes[1, col].tick_params(labelsize=6)

    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [✓] Disimpan: {outpath}")

def print_metrics(original, noisy, results: dict):
    """Cetak tabel metrik ke terminal."""
    print(f"\n  {'Metode':<22} {'MSE':>8} {'PSNR':>9} {'SNR':>9}")
    print(f"  {'─'*50}")
    print(f"  {'Noisy (tanpa filter)':<22} {mse(original,noisy):>8.1f} {psnr(original,noisy):>9.2f} {snr(original,noisy):>9.2f}")
    for name, img in results.items():
        print(f"  {name:<22} {mse(original,img):>8.1f} {psnr(original,img):>9.2f} {snr(original,img):>9.2f}")


# ─────────────────────────────────────────────
# 6. MAIN — Ubah path citra di sini
# ─────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)  # untuk reprodusibilitas

    # === GANTI PATH CITRA SESUAI FILE LOKAL ANDA ===
    images = {
        "MenaraPisa": "pexels-hiteshchoudhary-1144271.jpg",
        "Candi":      "pexels-yusronell-18795131.jpg",
        "Colosseum":  "pexels-c1superstar-18001389.jpg",
    }

    os.makedirs("output", exist_ok=True)

    all_metrics = []

    for img_name, img_path in images.items():
        if not os.path.exists(img_path):
            print(f"[!] File tidak ditemukan: {img_path}, lewati.")
            continue

        print(f"\n{'='*55}")
        print(f" Memproses: {img_name}")
        print(f"{'='*55}")

        original = load_image(img_path)
        save_image(original, f"output/{img_name.lower()}_original.png")

        for noise_type in ["Gaussian", "SaltPepper"]:
            noisy = (add_gaussian_noise(original, std=30)
                     if noise_type == "Gaussian"
                     else add_salt_pepper_noise(original, ratio=0.07))

            print(f"\n  [{noise_type} Noise]")
            results = {
                "Median (3×3)":      median_filter(noisy, k=3),
                "Gaussian (σ=1.5)":  gaussian_filter(noisy, size=5, sigma=1.5),
                "Wiener (5×5)":      wiener_filter(noisy, k=5),
            }

            print_metrics(original, noisy, results)

            outpath = f"output/{img_name.lower()}_{noise_type.lower()}.png"
            plot_experiment(original, noisy, results,
                            f"{img_name} — {noise_type} Noise", outpath)

            for method, filtered in results.items():
                all_metrics.append((img_name, noise_type, method,
                                    mse(original, filtered),
                                    psnr(original, filtered),
                                    snr(original, filtered)))

    # Simpan ringkasan metrik
    with open("output/metrics_summary.txt", "w", encoding='utf-8') as f:
        f.write(f"{'Citra':<14} {'Noise':<12} {'Metode':<22} {'MSE':>8} {'PSNR':>9} {'SNR':>9}\n")
        f.write("="*75 + "\n")
        for r in all_metrics:
            f.write(f"{r[0]:<14} {r[1]:<12} {r[2]:<22} {r[3]:>8.1f} {r[4]:>9.2f} {r[5]:>9.2f}\n")

    print("\n[✓] Semua eksperimen selesai! Lihat folder 'output/'.")
