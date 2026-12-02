
import cv2

from image_processor import process_image


# Inlocuieste cu calea catre fotografia ta.
image_path = "test_buletin.jpg"

result = process_image(image_path)

if not result["success"]:
    print("Eroare:", result["error"])

else:
    print("Imagine procesata cu succes!")

    warped = result["stages"]["warped"]

    print("Dimensiune imagine:")
    print(warped.shape)

    # Ar trebui sa fie:
    # (700, 1000, 3)

    cv2.imshow(
        "Buletin indreptat",
        warped
    )

    cv2.imshow(
        "Canny Edges",
        result["stages"]["canny"]
    )

    cv2.imshow(
        "Contur detectat",
        result["stages"]["contour"]
    )

    cv2.imshow(
        "Imagine binarizata",
        result["stages"]["binary"]
    )

    cv2.imshow(
        "ROI Overlay",
        result["roi_overlay"]
    )

    if result["face"] is not None:
        cv2.imshow(
            "Fotografia titularului",
            result["face"]
        )

    cv2.waitKey(0)
    cv2.destroyAllWindows()
