from pathlib import Path
import cv2
import matplotlib.pyplot as plt

from image_processor import process_image

# get all test images
paths = [
    p for p in Path("images").iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

print(f"Found {len(paths)} images")

# test each image
for path in paths:

    print(f"Processing: {path.name}")

    result = process_image(str(path))

    if not result["success"]:
        print(result["error"])
        continue

    images = {
        "original": result["stages"]["warped"],
        "roi overlay": result["roi_overlay"]
    }

    images.update(result["rois"]["color"])
    images["face"] = result["face"]

    fig, axes = plt.subplots(3, 3, figsize=(18, 10))

    for ax in axes.flat:
        ax.axis("off")

    for ax, (name, image) in zip(axes.flat, images.items()):

        ax.set_title(name)

        if image is not None:

            if image.ndim == 2:
                ax.imshow(image, cmap="gray")
            else:
                ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    fig.suptitle(path.name)
    plt.tight_layout()
    plt.show()
