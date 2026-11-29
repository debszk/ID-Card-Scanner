
import streamlit as st
import cv2

from image_processor import process_image


st.title("IDVision - Image Processing")

uploaded_file = st.file_uploader(
    "Incarca o imagine",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    result = process_image(
        image_bytes
    )

    if not result["success"]:

        st.error(result["error"])

    else:

        st.success("Imagine procesata!")

        stages = result["stages"]

        # Afisam toate etapele pipeline-ului.
        for name, image in stages.items():

            st.subheader(name)

            if image.ndim == 2:
                st.image(
                    image,
                    caption=name,
                    clamp=True
                )
            else:
                # OpenCV foloseste BGR,
                # Streamlit asteapta RGB.
                rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                st.image(
                    rgb,
                    caption=name
                )

        st.subheader("ROI-uri")

        for roi_name, roi_image in (
            result["rois"]["clean"].items()
        ):

            st.write(roi_name)

            st.image(
                roi_image,
                clamp=True
            )

        if result["face"] is not None:

            st.subheader("Fotografia titularului")

            face_rgb = cv2.cvtColor(
                result["face"],
                cv2.COLOR_BGR2RGB
            )

            st.image(face_rgb)
