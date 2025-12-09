import  plateRecognitionMainYolov3
import plateRecognitionMainNoAI
import os

img_folder = '/Users/matejmitev/Desktop/DPNS/PlateRecognitionOpenCVNoModel/sliki'

for img_name in os.listdir(img_folder):
    if not img_name.startswith("."):
        plateRecognitionMainYolov3.func(img_name,img_folder)
        plateRecognitionMainNoAI.func(img_name,img_folder)






