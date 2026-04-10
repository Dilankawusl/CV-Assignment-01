from assignment_utils import cv2, load_gray_image, np, plt, save_figure


def bilateral_filter_manual(img, diameter, sigma_s, sigma_r):
    radius = diameter // 2
    padded = np.pad(img, radius, mode="reflect")
    out = np.zeros_like(img)
    axis = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    spatial_gauss = np.exp(-(xx**2 + yy**2) / (2 * sigma_s**2))

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            patch = padded[i:i + diameter, j:j + diameter]
            center = img[i, j]
            range_gauss = np.exp(-((patch - center) ** 2) / (2 * sigma_r**2))
            weights = spatial_gauss * range_gauss
            out[i, j] = np.sum(weights * patch) / (np.sum(weights) + 1e-10)
    return out


def main():
    bilateral_uint8 = load_gray_image("rice.png")
    bilateral_src = bilateral_uint8.astype(np.float32) / 255.0
    bilateral_manual = bilateral_filter_manual(bilateral_src, diameter=9, sigma_s=5, sigma_r=0.1)
    bilateral_gauss_cv = cv2.GaussianBlur(bilateral_uint8, (9, 9), sigmaX=5) / 255.0
    bilateral_cv = cv2.bilateralFilter(bilateral_uint8, d=9, sigmaColor=25, sigmaSpace=5) / 255.0

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    images = [bilateral_src, bilateral_gauss_cv, bilateral_cv, bilateral_manual]
    titles = ["Original", "Gaussian (cv)", "Bilateral (cv)", "Bilateral (manual)"]
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    plt.suptitle("Q10 - Bilateral Filtering", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_figure("q10_bilateral.png")


if __name__ == "__main__":
    main()
