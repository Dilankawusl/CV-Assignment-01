from assignment_utils import cv2, load_gray_image, np, plt, save_figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def gaussian_2d(x, y, sigma):
    return (1 / (2 * np.pi * sigma**2)) * np.exp(-(x**2 + y**2) / (2 * sigma**2))


def dog_kernels(size=5, sigma=2):
    k = size // 2
    x, y = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    gaussian = gaussian_2d(x, y, sigma)
    gx = -(x / sigma**2) * gaussian
    gy = -(y / sigma**2) * gaussian
    gx = gx / np.sum(np.abs(gx))
    gy = gy / np.sum(np.abs(gy))
    return gx, gy


def dog_kernel_large(size=51, sigma=2, direction="x"):
    k = size // 2
    x, y = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    gaussian = gaussian_2d(x, y, sigma)
    kernel = -(x / sigma**2) * gaussian if direction == "x" else -(y / sigma**2) * gaussian
    kernel = kernel / np.sum(np.abs(kernel))
    return x, y, kernel


def main():
    gx_5, gy_5 = dog_kernels()
    x, y, kernel = dog_kernel_large()
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(x, y, kernel, cmap="viridis")
    ax.set_title("3D Surface Plot of 51x51 Derivative-of-Gaussian Kernel")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Kernel Value")
    plt.suptitle("Question 6 - 3D DoG Kernel Visualization", fontsize=14, fontweight="bold")
    save_figure("q6_3d_dog_kernel.png")

    img = load_gray_image("sapphire.jpg")
    grad_x = cv2.filter2D(img, cv2.CV_64F, gx_5)
    grad_y = cv2.filter2D(img, cv2.CV_64F, gy_5)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    plt.figure(figsize=(15, 5))
    for idx, (image, title) in enumerate(
        [(img, "Original Image"), (grad_x, "Gradient X (DoG)"), (grad_y, "Gradient Y (DoG)"), (grad_mag, "Gradient Magnitude")],
        start=1,
    ):
        plt.subplot(1, 4, idx)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.suptitle("Question 6 - DoG Gradients and Magnitude", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q6_dog_gradients_magnitude.png")

    sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=5)
    sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=5)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)

    plt.figure(figsize=(15, 8))
    images = [
        (grad_x, "DoG X"),
        (grad_y, "DoG Y"),
        (grad_mag, "DoG Magnitude"),
        (sobel_x, "Sobel X"),
        (sobel_y, "Sobel Y"),
        (sobel_mag, "Sobel Magnitude"),
    ]
    for idx, (image, title) in enumerate(images, start=1):
        plt.subplot(2, 3, idx)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.suptitle("Question 6 - DoG vs Sobel Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q6_dog_vs_sobel_comparison.png")


if __name__ == "__main__":
    main()
