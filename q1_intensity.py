from assignment_utils import histogram_equalization_custom, load_gray_image, np, plt, save_figure


def contrast_stretch(img_norm, r1=0.2, r2=0.8):
    out = np.zeros_like(img_norm, dtype=np.float32)
    out[img_norm < r1] = 0.0
    mask = (img_norm >= r1) & (img_norm <= r2)
    out[mask] = (img_norm[mask] - r1) / (r2 - r1)
    out[img_norm > r2] = 1.0
    return out


def main():
    runway = load_gray_image("runway.png")
    runway_norm = runway / 255.0
    gamma_05 = np.power(runway_norm, 0.5)
    gamma_2 = np.power(runway_norm, 2.0)
    stretch_img = contrast_stretch(runway_norm)
    equalized_img, _, _ = histogram_equalization_custom(runway)

    plt.figure(figsize=(12, 10))
    images = [
        (runway, "Original Runway"),
        (gamma_05, "Gamma = 0.5"),
        (gamma_2, "Gamma = 2"),
        (stretch_img, "Contrast Stretching"),
        (equalized_img, "Histogram Equalized"),
    ]
    for idx, (img, title) in enumerate(images, start=1):
        plt.subplot(2, 3, idx)
        plt.imshow(img, cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.suptitle("Question 1 - Image Transformations", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q1_image_transformations.png")


if __name__ == "__main__":
    main()
