from assignment_utils import cv2, load_gray_image, np, plt, save_figure


def main():
    img = load_gray_image("taylor.jpg")
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(img, -1, kernel)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(sharpened, cmap="gray")
    plt.title("Sharpened Image")
    plt.axis("off")
    plt.suptitle("Question 9 - Image Sharpening", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q9_image_sharpening.png")


if __name__ == "__main__":
    main()
