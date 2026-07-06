import cv2
import easyocr
import numpy as np
import matplotlib.pyplot as plt
import re


# 1. Load the image
image_path = "plate.jpg"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found. Make sure plate.jpg is in the same folder as main.py")

# Make a copy of the original image
original = image.copy()


# 2. Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# 3. Apply blur to reduce noise
blurred = cv2.GaussianBlur(gray, (5, 5), 0)


# 4. Apply Canny Edge Detection
edges = cv2.Canny(blurred, 50, 150)


# 5. Find contours
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Sort contours by area, largest first
contours = sorted(contours, key=cv2.contourArea, reverse=True)


plate_contour = None

for contour in contours:
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

    # License plates are usually rectangular, so we look for 4 corners
    if len(approx) == 4:
        x, y, w, h = cv2.boundingRect(approx)

        aspect_ratio = w / h

        # Typical license plate ratio is wide rectangle
        if 2 < aspect_ratio < 6:
            plate_contour = approx
            break


# 6. Crop the detected plate region
if plate_contour is not None:
    x, y, w, h = cv2.boundingRect(plate_contour)
    cropped_plate = original[y:y+h, x:x+w]
    print("License plate contour detected and cropped.")
else:
    # Since this image is already a close-up plate image,
    # we use the whole image if no contour is detected.
    cropped_plate = original
    print("No clear plate contour found. Using the whole image as the plate region.")


# 7. Preprocess cropped plate for OCR
cropped_gray = cv2.cvtColor(cropped_plate, cv2.COLOR_BGR2GRAY)

# Increase contrast using thresholding
_, thresholded = cv2.threshold(
    cropped_gray,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)


# 8. OCR using EasyOCR
reader = easyocr.Reader(['en'], gpu=False)

results = reader.readtext(thresholded)

recognized_text = ""

for detection in results:
    text = detection[1]
    recognized_text += text + " "


# 9. Clean OCR result
recognized_text = recognized_text.upper()
recognized_text = re.sub(r"[^A-Z0-9 ]", "", recognized_text)
recognized_text = re.sub(r"\s+", " ", recognized_text).strip()


print("\nFinal Recognized License Plate:")
print(recognized_text)


# 10. Show processing steps
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(2, 2, 2)
plt.title("Grayscale")
plt.imshow(gray, cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.title("Canny Edges")
plt.imshow(edges, cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.title("Cropped / Thresholded Plate")
plt.imshow(thresholded, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()