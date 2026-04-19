from assignment_utils import cv2, load_gray_image, np, plt, save_figure


def homomorphic_filter(img_float, sigma=30, gamma_high=2.0, gamma_low=0.5):
    rows, cols = img_float.shape
    log_img = np.log1p(img_float.astype(np.float64))
    freq = np.fft.fft2(log_img)
    freq_shift = np.fft.fftshift(freq)

    cy, cx = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    dist_sq = (x - cx) ** 2 + (y - cy) ** 2
    gaussian = np.exp(-dist_sq / (2 * sigma**2))
    filt = (gamma_high - gamma_low) * (1 - gaussian) + gamma_low

    filtered = np.fft.ifft2(np.fft.ifftshift(freq_shift * filt)).real
    out = np.expm1(filtered)
    out = (out - out.min()) / (out.max() - out.min() + 1e-10)
    return out.astype(np.float32), filt


def main():
    homo_uint8 = load_gray_image("foot.jpg")
    homo_src = homo_uint8.astype(np.float32) / 255.0
    log_img = np.log1p(homo_src.astype(np.float64))
    log_img_display = (log_img - log_img.min()) / (log_img.max() - log_img.min())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(homo_src, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(log_img_display, cmap="gray")
    axes[1].set_title("After log transform")
    axes[1].axis("off")
    plt.suptitle("Q12b - Log transform separates illumination and reflectance", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_figure("q12b_log_transform.png")

    homo_result, h_filter = homomorphic_filter(homo_src)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(h_filter, cmap="viridis")
    ax.set_title("Homomorphic filter H")
    ax.axis("off")
    plt.tight_layout()
    save_figure("q12c_filter_H.png")

    hist_eq = cv2.equalizeHist(homo_uint8) / 255.0
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, image, title in zip(axes[0], [homo_src, homo_result, hist_eq], ["Original", "Homomorphic filtering", "Histogram equalization"]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    for ax, image, title, color in zip(axes[1], [homo_src, homo_result, hist_eq], ["Original histogram", "Homomorphic histogram", "Hist. eq. histogram"], ["steelblue", "darkorange", "seagreen"]):
        ax.hist(image.ravel(), bins=128, color=color, edgecolor="none")
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Count")
        ax.set_title(title, fontsize=11)
    plt.suptitle("Q12d - Homomorphic filtering vs histogram equalization", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_figure("q12d_comparison.png")

    row, col, size = 50, 50, 120
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, image, title in zip(axes, [homo_src, homo_result, hist_eq], ["Original (crop)", "Homomorphic (crop)", "Hist. eq. (crop)"]):
        ax.imshow(image[row:row + size, col:col + size], cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    plt.suptitle("Q12e - Crop comparison showing detail recovery", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_figure("q12e_crop_detail.png")

    print(f"[Q12e] Original  - mean: {homo_src.mean():.3f}  std: {homo_src.std():.3f}")
    print(f"[Q12e] Homomorph - mean: {homo_result.mean():.3f}  std: {homo_result.std():.3f}")
    print(f"[Q12e] Hist. eq. - mean: {hist_eq.mean():.3f}  std: {hist_eq.std():.3f}")


if __name__ == "__main__":
    main()
