from assignment_utils import cv2, load_color_image, np, plt, save_figure


def main():
    img = load_color_image("foot.jpg")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    l_corrected = np.uint8(np.power(l_channel / 255.0, 0.5) * 255)
    corrected = cv2.cvtColor(cv2.merge((l_corrected, a_channel, b_channel)), cv2.COLOR_LAB2RGB)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img_rgb)
    plt.title("Original Image")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(corrected)
    plt.title("Gamma Corrected in L*a*b*")
    plt.axis("off")
    plt.suptitle("Question 2 - Gamma Correction in L*a*b* Color Space", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q2_gamma_corrected_lab.png")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(l_channel.ravel(), bins=256, range=[0, 256], color="blue")
    plt.title("Histogram of Original L Channel")
    plt.xlabel("Intensity")
    plt.ylabel("Frequency")
    plt.subplot(1, 2, 2)
    plt.hist(l_corrected.ravel(), bins=256, range=[0, 256], color="blue")
    plt.title("Histogram of Corrected L Channel")
    plt.xlabel("Intensity")
    plt.ylabel("Frequency")
    plt.suptitle("Question 2 - Histograms of L Channel", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure("q2_histograms_l_channel.png")


if __name__ == "__main__":
    main()
