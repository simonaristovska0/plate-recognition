# License Plate Detection - Digital Image Processing

#### Overview
This project implements a complete system for detecting vehicle license plates and recognizing the characters they contain. Developed as part of a course in Digital Image Processing, the project compares two different approaches for plate detection: a modern deep-learning method using YOLOv3, and a classical computer-vision method based on image preprocessing, edge detection, and contour analysis. Both pipelines integrate EasyOCR for character recognition.

#### YOLOv3-Based Detection
The first approach uses the YOLOv3 object-detection model to locate license plates in images. YOLOv3 performs predictions in real time and provides highly accurate bounding boxes even under challenging conditions such as variable lighting, different camera angles, or partially obstructed plates. After the plate is detected, it is cropped and passed to the OCR module for text extraction.

#### Classical Computer Vision Approach
The second method relies on traditional image-processing techniques including grayscale conversion, bilateral filtering, Canny edge detection, contour detection, and geometric approximation. The system identifies rectangular contours that resemble license plates and extracts the region of interest. This approach is fast and lightweight, making it suitable for devices with limited computational resources.

#### Character Recognition
Both detection pipelines use EasyOCR to read the characters from the extracted license plate image. EasyOCR performs optical character recognition using deep-learning models and provides reliable text extraction across different plate formats and image qualities.

#### Comparison of Approaches
According to the experimental evaluation, YOLOv3 provides higher detection accuracy, especially in complex real-world scenarios, while the classical method is faster and less computationally demanding. YOLOv3 demonstrates superior localization precision, whereas the classical method performs well on controlled or simpler images.

