from assignment_utils import cv2, load_gray_image, np, plt, save_figure


def show_fft(kernel, ax, title, size=256):
    canvas = np.zeros((size, size), dtype=np.float32)
    kh, kw = kernel.shape
    cy, cx = size // 2 - kh // 2, size // 2 - kw // 2
    canvas[cy:cy + kh, cx:cx + kw] = kernel
    freq = np.fft.fftshift(np.fft.fft2(canvas))
    ax.imshow(np.log1p(np.abs(freq)), cmap="inferno")
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def fft_1d_slice(kernel, size=256):
    canvas = np.zeros((size, size), dtype=np.float32)
    kh, kw = kernel.shape
    cy, cx = size // 2 - kh // 2, size // 2 - kw // 2
    canvas[cy:cy + kh, cx:cx + kw] = kernel
    freq = np.fft.fftshift(np.fft.fft2(canvas))
    return np.abs(freq[size // 2, :])


def make_gaussian(size, sigma):
    axis = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def snr(clean, filtered):
    signal_power = np.mean(clean**2)
    noise_power = np.mean((clean - filtered) ** 2)
    return 10 * np.log10(signal_power / (noise_power + 1e-10))


def main():
    ksize = 15
    box = np.ones((ksize, ksize), dtype=np.float32) / (ksize * ksize)
    gauss = make_gaussian(ksize, sigma=3)
    laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    kernels = [(box, "Box filter"), (gauss, "Gaussian filter"), (laplacian, "Laplacian filter")]
    for col, (kernel, name) in enumerate(kernels):
        image = axes[0, col].imshow(kernel, cmap="viridis")
        axes[0, col].set_title(f"{name}\n(spatial domain)", fontsize=11)
        axes[0, col].axis("off")
        plt.colorbar(image, ax=axes[0, col], fraction=0.046)
        show_fft(kernel, axes[1, col], f"{name}\n(frequency domain)")
    plt.suptitle("Q11b - Spatial kernels and frequency responses", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_figure("q11b_filter_responses.png")

    size = 256
    freqs = np.fft.fftshift(np.fft.fftfreq(size))
    fig, ax = plt.subplots(figsize=(10, 5))
    for kernel, name, color in [(box, "Box filter", "steelblue"), (gauss, "Gaussian filter", "darkorange"), (laplacian, "Laplacian filter", "crimson")]:
        response = fft_1d_slice(kernel, size)
        response /= response.max() + 1e-10
        ax.plot(freqs, response, label=name, color=color, linewidth=2)
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Normalized frequency")
    ax.set_ylabel("Magnitude (normalized)")
    ax.set_title("Q11b - 1D frequency response")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_figure("q11b_rolloff.png")

    test_img = load_gray_image("women.png").astype(np.float32) / 255.0
    rows, cols = test_img.shape
    freq_img = np.fft.fftshift(np.fft.fft2(test_img))
    y, x = np.ogrid[:rows, :cols]
    cy, cx = rows // 2, cols // 2
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    ideal_lpf_mask = (dist <= 30).astype(np.float32)
    gauss_lpf_mask = np.exp(-dist**2 / (2 * 30**2))

    filtered_ideal = np.fft.ifft2(np.fft.ifftshift(freq_img * ideal_lpf_mask)).real
    filtered_gauss = np.fft.ifft2(np.fft.ifftshift(freq_img * gauss_lpf_mask)).real
    filtered_ideal = np.clip(filtered_ideal, 0, 1)
    filtered_gauss = np.clip(filtered_gauss, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, image, title in zip(axes, [test_img, filtered_ideal, filtered_gauss], ["Original", "Ideal LPF", "Gaussian LPF"]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    plt.suptitle("Q11c - Ringing comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_figure("q11c_ringing.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(ideal_lpf_mask, cmap="gray")
    axes[0].set_title("Ideal LPF mask")
    axes[0].axis("off")
    axes[1].imshow(gauss_lpf_mask, cmap="gray")
    axes[1].set_title("Gaussian LPF mask")
    axes[1].axis("off")
    plt.suptitle("Q11c - Frequency domain masks", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_figure("q11c_masks.png")

    rng = np.random.default_rng(42)
    noisy = np.clip(test_img + rng.normal(0, 0.08, test_img.shape).astype(np.float32), 0, 1)
    denoised_box = cv2.filter2D(noisy, -1, box)
    denoised_gauss = cv2.GaussianBlur(noisy, (ksize, ksize), sigmaX=3)
    denoised_lap = cv2.filter2D(noisy, -1, laplacian)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, image, title in zip(axes, [noisy, denoised_box, denoised_gauss, np.clip(denoised_lap, 0, 1)], ["Noisy", "Box filtered", "Gaussian filtered", "Laplacian filtered"]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.suptitle("Q11d - Filter comparison on Gaussian-noisy image", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_figure("q11d_noise_comparison.png")

    print(f"[Q11d] SNR - Box filter:      {snr(test_img, denoised_box):.2f} dB")
    print(f"[Q11d] SNR - Gaussian filter: {snr(test_img, denoised_gauss):.2f} dB")
    print(f"[Q11d] SNR - Laplacian:       {snr(test_img, denoised_lap):.2f} dB")


if __name__ == "__main__":
    main()
