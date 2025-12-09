import cv2
import matplotlib.pyplot as plt
import numpy as np
import imutils
import util
import os


def func(img_name,img_folder):
    img_path = os.path.join(img_folder, img_name)
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    edged = cv2.Canny(gray, 30, 200)

    keypoints = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(keypoints)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    location = None
    for c in contours:
        approx = cv2.approxPolyDP(c,10,True)
        if len(approx) == 4:
            location = approx
            break

    mask = np.zeros(gray.shape,np.uint8)
    cv2.drawContours(mask,[location],0,255,-1)
    temp = cv2.bitwise_and(img,img,mask=mask)


    (x, y) = np.where(mask == 255)
    (topx, topy) = (np.min(x), np.min(y))
    (bottomx, bottomy) = (np.max(x), np.max(y))
    cropped_image = gray[topx:bottomx + 1, topy:bottomy + 1]

    cv2.rectangle(img, tuple(approx[0][0]), tuple(approx[2][0]), (0,0,255),3)


    util.easyocr_read(approx[0][0][0],approx[1][0][1] + 60,img,cropped_image)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.show()

