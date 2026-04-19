import os
import site
import sys
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".matplotlib").resolve())

try:
    import cv2
except ModuleNotFoundError:
    # Some IDE sessions start Python without the user site-packages path.
    user_site = site.getusersitepackages()
    if user_site and user_site not in sys.path:
        sys.path.append(user_site)
    import cv2
import matplotlib

# Keep inline / interactive backends when running inside VS Code or a notebook.
if "VSCODE_PID" not in os.environ and "JPY_PARENT_PID" not in os.environ:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

Path(os.environ["MPLCONFIGDIR"]).mkdir(exist_ok=True)

IMAGES_DIR = Path("images")
IMAGES_DIR.mkdir(exist_ok=True)
ORIGINAL_IMAGES_DIR = IMAGES_DIR / "Original images" / "CV Assignement Images"
OUTPUTS_DIR = IMAGES_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


def load_gray_image(filename):
    candidate_paths = [ORIGINAL_IMAGES_DIR / filename]
    for image_path in candidate_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            return image
    raise FileNotFoundError(f"Missing image: {filename}")


def load_color_image(filename):
    candidate_paths = [ORIGINAL_IMAGES_DIR / filename]
    for image_path in candidate_paths:
        image = cv2.imread(str(image_path))
        if image is not None:
            return image
    raise FileNotFoundError(f"Missing image: {filename}")


def save_figure(filename, show=True):
    output_path = OUTPUTS_DIR / filename
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    backend = matplotlib.get_backend().lower()
    interactive_backend = "agg" not in backend
    if show and interactive_backend:
        plt.show()
    plt.close()
    print(f"Saved output to: {output_path}")


def histogram_equalization_custom(gray_img):
    hist = np.zeros(256, dtype=np.int64)
    for pixel in gray_img.ravel():
        hist[pixel] += 1

    pdf = hist / gray_img.size
    cdf = np.cumsum(pdf)
    transform = np.floor(255 * cdf).astype(np.uint8)
    equalized = transform[gray_img]

    hist_eq = np.zeros(256, dtype=np.int64)
    for pixel in equalized.ravel():
        hist_eq[pixel] += 1

    return equalized, hist, hist_eq
