from assignment_utils import cv2, load_gray_image, np, plt, save_figure


def add_salt_pepper_noise(img, salt_prob=0.03, pepper_prob=0.03, seed=42):
    rng = np.random.default_rng(seed)
    noisy = img.copy()
    num_salt = int(salt_prob * img.size)
    salt_coords = [rng.integers(0, dim, num_salt) for dim in img.shape]
    noisy[salt_coords[0], salt_coords[1]] = 255
    num_pepper = int(pepper_prob * img.size)
    pepper_coords = [rng.integers(0, dim, num_pepper) for dim in img.shape]
    noisy[pepper_coords[0], pepper_coords[1]] = 0
    return noisy


def main():
    img = load_gray_image("emma.jpg")
    noisy_img = add_salt_pepper_noise(img, 0.09, 0.09)
    gaussian = cv2.GaussianBlur(noisy_img, (5, 5), 1.0)
    median = cv2.medianBlur(noisy_img, 5)

    plt.figure(figsize=(15, 4))
    images = [(img, "Original Image"), (noisy_img, "Salt & Pepper Noise"), (gaussian, "Gaussian Smoothing"), (median, "Median Filtering")]
    for idx, (image, title) in enumerate(images, start=1):
        plt.subplot(1, 4, idx)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.suptitle("Question 8 - Noise Reduction Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q8_noise_reduction_comparison.png")


if __name__ == "__main__":
    main()
