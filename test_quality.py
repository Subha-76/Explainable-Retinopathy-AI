
import cv2
from quality_utils import assess_image_quality

image = cv2.imread("train_images/0a902c80d5da.png")

if image is None:
    print("Please test using an actual retinal image path.")
else:
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    result = assess_image_quality(image)

    print("QUALITY ASSESSMENT RESULTS")
    print(result)
