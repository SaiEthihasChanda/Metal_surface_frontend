def convert_to_thermal(img_gray):
    return cv2.applyColorMap(img_gray, cv2.COLORMAP_INFERNO)

def resize_image_for_yolo(image, size=(640, 640)):
    return cv2.resize(image, size)