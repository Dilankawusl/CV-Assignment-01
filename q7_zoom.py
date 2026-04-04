from assignment_utils import load_gray_image, np, plt, save_figure


def zoom_image(img, target_shape, method="nearest"):
    h, w = img.shape[:2]
    new_h, new_w = target_shape
    out = np.zeros((new_h, new_w), dtype=np.float32)

    for i in range(new_h):
        for j in range(new_w):
            x = j * (w - 1) / max(new_w - 1, 1)
            y = i * (h - 1) / max(new_h - 1, 1)
            if method == "nearest":
                x_n = min(max(int(round(x)), 0), w - 1)
                y_n = min(max(int(round(y)), 0), h - 1)
                out[i, j] = img[y_n, x_n]
            else:
                x1 = max(int(np.floor(x)), 0)
                y1 = max(int(np.floor(y)), 0)
                x2 = min(x1 + 1, w - 1)
                y2 = min(y1 + 1, h - 1)
                dx = x - x1
                dy = y - y1
                a = img[y1, x1]
                b = img[y1, x2]
                c = img[y2, x1]
                d = img[y2, x2]
                out[i, j] = (1 - dx) * (1 - dy) * a + dx * (1 - dy) * b + (1 - dx) * dy * c + dx * dy * d

    return np.clip(out, 0, 255).astype(np.uint8)


def normalized_ssd(img1, img2):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    return np.sum((img1 - img2) ** 2) / img1.size


def main():
    orig = load_gray_image("taylor.jpg")
    small = load_gray_image("taylor_small.jpg")
    up_nearest = zoom_image(small, orig.shape, method="nearest")
    up_bilinear = zoom_image(small, orig.shape, method="bilinear")
    ssd_nearest = normalized_ssd(orig, up_nearest)
    ssd_bilinear = normalized_ssd(orig, up_bilinear)
    print(f"Normalized SSD (Nearest Neighbor): {ssd_nearest:.4f}")
    print(f"Normalized SSD (Bilinear): {ssd_bilinear:.4f}")

    plt.figure(figsize=(15, 5))
    images = [
        (orig, "Original Large Image"),
        (small, "Small Input Image"),
        (up_nearest, f"Nearest\nSSD={ssd_nearest:.2f}"),
        (up_bilinear, f"Bilinear\nSSD={ssd_bilinear:.2f}"),
    ]
    for idx, (image, title) in enumerate(images, start=1):
        plt.subplot(1, 4, idx)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.suptitle("Question 7 - Image Resizing and SSD Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q7_resizing_ssd_comparison.png")


if __name__ == "__main__":
    main()
