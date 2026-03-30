from assignment_utils import cv2, load_gray_image, np, plt, save_figure


def main():
    woman_uint8 = load_gray_image("women.png")
    woman_gray = woman_uint8.astype(np.float32) / 255.0
    thresh_val, binary_mask = cv2.threshold(woman_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    fg_mask = binary_mask == 255
    fg_pixels = woman_gray[fg_mask]
    fg_uint8 = (fg_pixels * 255).astype(np.uint8)
    hist_fg, _ = np.histogram(fg_uint8, bins=256, range=(0, 255))
    cdf_fg = np.cumsum(hist_fg / hist_fg.sum())

    result = woman_gray.copy()
    result[fg_mask] = cdf_fg[fg_uint8]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(woman_gray, cmap="gray")
    axes[0].set_title("Original Grayscale")
    axes[0].axis("off")
    axes[1].imshow(fg_mask, cmap="gray")
    axes[1].set_title(f"Otsu Mask (thresh={thresh_val})")
    axes[1].axis("off")
    axes[2].imshow(result, cmap="gray")
    axes[2].set_title("Foreground Equalized")
    axes[2].axis("off")
    plt.suptitle("Q4 - Otsu + Foreground Histogram Equalization", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q4_otsu_fg_eq.png")


if __name__ == "__main__":
    main()
