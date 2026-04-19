from assignment_utils import histogram_equalization_custom, load_gray_image, plt, save_figure


def main():
    runway = load_gray_image("runway.png")
    equalized_img, hist_original, hist_equalized = histogram_equalization_custom(runway)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(runway, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(equalized_img, cmap="gray")
    plt.title("Histogram Equalized")
    plt.axis("off")
    plt.suptitle("Question 3 - Histogram Equalization Result", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q3_histogram_equalized_image.png")

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.bar(range(256), hist_original, width=1.0)
    plt.title("Original Histogram")
    plt.xlabel("Intensity")
    plt.ylabel("Frequency")
    plt.subplot(1, 2, 2)
    plt.bar(range(256), hist_equalized, width=1.0)
    plt.title("Equalized Histogram")
    plt.xlabel("Intensity")
    plt.ylabel("Frequency")
    plt.suptitle("Question 3 - Histograms for Equalization", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q3_histograms_equalization.png")


if __name__ == "__main__":
    main()
