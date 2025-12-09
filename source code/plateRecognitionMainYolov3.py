import os
import cv2
import matplotlib.pyplot as plt
import util


def func(img_name,img_folder):
    model_cfg_path = os.path.join('.', 'model', 'cfg', 'darknet-yolov3.cfg')
    model_weights_path = os.path.join('.', 'model', 'weights', 'model.weights')

    img_path = os.path.join(img_folder, img_name)

    net = cv2.dnn.readNetFromDarknet(model_cfg_path, model_weights_path)


    img = cv2.imread(img_path)
    H, W, _ = img.shape

    blob = cv2.dnn.blobFromImage(img, 1 / 255, (416, 416), (0, 0, 0), True)


    net.setInput(blob)
    detections = util.get_outputs(net)
    print(detections)

    bboxes = []
    scores = []

    for detection in detections:
        bbox = detection[:4]
        xc, yc, w, h = bbox
        bbox = [int(xc * W), int(yc * H), int(w * W), int(h * H)]

        score = detection[5]

        bboxes.append(bbox)
        scores.append(score)



    licence_plate_bbox, score = util.NMS(bboxes, scores)

    xc, yc, w, h = licence_plate_bbox[0]
    license_plate = img[int(yc - (h / 2)):int(yc + (h / 2)), int(xc - (w / 2)):int(xc + (w / 2)), :].copy()
    img = cv2.rectangle(img,
                        (int(xc - (w / 2)), int(yc - (h / 2))),
                        (int(xc + (w / 2)), int(yc + (h / 2))),
                        (0, 255, 0),
                        5)


    license_plate_gray = cv2.cvtColor(license_plate, cv2.COLOR_BGR2GRAY)


    util.easyocr_read(int(xc - (w / 2)), int(yc + (h / 2) + 30), img, license_plate_gray)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.show()









