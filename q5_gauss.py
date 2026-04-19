from assignment_utils import cv2, load_gray_image, np, plt, save_figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def gaussian_kernel(size, sigma):
    axis = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)


def main():
    kernel_5x5 = gaussian_kernel(5, 2)
    kernel_51x51 = gaussian_kernel(51, 2)
    x = np.arange(51)
    y = np.arange(51)
    xx, yy = np.meshgrid(x, y)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(xx, yy, kernel_51x51, cmap="viridis")
    ax.set_title("3D Surface Plot of 51x51 Gaussian Kernel")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Kernel Value")
    plt.suptitle("Question 5 - 3D Plot of 51x51 Gaussian Kernel", fontsize=14, fontweight="bold")
    save_figure("q5_3d_gaussian_kernel.png")

    img = load_gray_image("women.png")
    filtered_manual = cv2.filter2D(img, -1, kernel_5x5)
    filtered_cv = cv2.GaussianBlur(img, (5, 5), 2)

    plt.figure(figsize=(12, 4))
    for idx, (image, title) in enumerate(
        [(img, "Original Image"), (filtered_manual, "Manual Gaussian Filter"), (filtered_cv, "OpenCV GaussianBlur")],
        start=1,
    ):
        plt.subplot(1, 3, idx)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.suptitle("Question 5 - Gaussian Filtering Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q5_gaussian_filtering_comparison.png")


if __name__ == "__main__":
    main()
