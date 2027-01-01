from PIL import Image
import numpy as np
import cv2
import copy


def get_crop_box(box, expand):
    x, y, x1, y1 = box
    x_c, y_c = (x+x1)//2, (y+y1)//2
    w, h = x1-x, y1-y
    s = int(max(w, h)//2*expand)
    crop_box = [x_c-s, y_c-s, x_c+s, y_c+s]
    return crop_box, s


def face_seg(image, mode="raw", fp=None):
    """
    Run face parsing on the image to build a face-region mask.

    Args:
        image (PIL.Image): input image.

    Returns:
        PIL.Image: mask of the face region.
    """
    seg_image = fp(image, mode=mode)  # parse the face with FaceParsing
    if seg_image is None:
        print("error, no person_segment")  # no face detected — return
        return None

    seg_image = seg_image.resize(image.size)  # resize mask to the input
    return seg_image


def get_image(image, face, face_box, upper_boundary_ratio=0.5, expand=1.5, mode="raw", fp=None):
    """
    Paste the cropped face back onto the original image with light processing.

    Args:
        image (numpy.ndarray): the source image (full body frame).
        face (numpy.ndarray): the cropped face image.
        face_box (tuple): face bounding-box coords (x, y, x1, y1).
        upper_boundary_ratio (float): fraction of the face region to retain.
        expand (float): factor used to enlarge the crop box.
        mode: blend-mask construction mode 

    Returns:
        numpy.ndarray: the processed image.
    """
    # numpy array -> PIL image
    body = Image.fromarray(image[:, :, ::-1])  # body image (whole frame)
    face = Image.fromarray(face[:, :, ::-1])  # face image

    x, y, x1, y1 = face_box  # get face bbox coords
    crop_box, s = get_crop_box(face_box, expand)  # enlarged crop box
    x_s, y_s, x_e, y_e = crop_box  # crop box coords
    face_position = (x, y)  # face position in the original image

    # crop the expanded face region from the frame (chin sits below the boundary)
    face_large = body.crop(crop_box)
        
    ori_shape = face_large.size  # cropped image size

    # parse the cropped face region to build the mask
    mask_image = face_seg(face_large, mode=mode, fp=fp)
    
    mask_small = mask_image.crop((x - x_s, y - y_s, x1 - x_s, y1 - y_s))  # crop the face-region mask
    
    mask_image = Image.new('L', ori_shape, 0)  # black mask canvas
    mask_image.paste(mask_small, (x - x_s, y - y_s, x1 - x_s, y1 - y_s))  # paste face mask onto the canvas
    
    
    # keep the upper half of the face region (drives the speaking area)
    width, height = mask_image.size
    top_boundary = int(height * upper_boundary_ratio)  # upper-region boundary
    modified_mask_image = Image.new('L', ori_shape, 0)  # fresh black mask canvas
    modified_mask_image.paste(mask_image.crop((0, top_boundary, width, height)), (0, top_boundary))  # paste the upper mask half
    
    
    # blur the mask edges for a smoother blend
    blur_kernel_size = int(0.05 * ori_shape[0] // 2 * 2) + 1  # blur kernel size
    mask_array = cv2.GaussianBlur(np.array(modified_mask_image), (blur_kernel_size, blur_kernel_size), 0)  # gaussian blur
    #mask_array = np.array(modified_mask_image)
    mask_image = Image.fromarray(mask_array)  # blurred mask -> PIL image
    
    # paste the cropped face back into the expanded region
    face_large.paste(face, (x - x_s, y - y_s, x1 - x_s, y1 - y_s))
    
    body.paste(face_large, crop_box[:2], mask_image)
    
    body = np.array(body)  # PIL -> numpy

    return body[:, :, ::-1]  # return processed image (BGR -> RGB)


def get_image_blending(image, face, face_box, mask_array, crop_box):
    body = Image.fromarray(image[:,:,::-1])
    face = Image.fromarray(face[:,:,::-1])

    x, y, x1, y1 = face_box
    x_s, y_s, x_e, y_e = crop_box
    face_large = body.crop(crop_box)

    mask_image = Image.fromarray(mask_array)
    mask_image = mask_image.convert("L")
    face_large.paste(face, (x-x_s, y-y_s, x1-x_s, y1-y_s))
    body.paste(face_large, crop_box[:2], mask_image)
    body = np.array(body)
    return body[:,:,::-1]


def get_image_prepare_material(image, face_box, upper_boundary_ratio=0.5, expand=1.5, fp=None, mode="raw"):
    body = Image.fromarray(image[:,:,::-1])

    x, y, x1, y1 = face_box
    #print(x1-x,y1-y)
    crop_box, s = get_crop_box(face_box, expand)
    x_s, y_s, x_e, y_e = crop_box

    face_large = body.crop(crop_box)
    ori_shape = face_large.size

    mask_image = face_seg(face_large, mode=mode, fp=fp)
    mask_small = mask_image.crop((x-x_s, y-y_s, x1-x_s, y1-y_s))
    mask_image = Image.new('L', ori_shape, 0)
    mask_image.paste(mask_small, (x-x_s, y-y_s, x1-x_s, y1-y_s))

    # keep upper_boundary_ratio of talking area
    width, height = mask_image.size
    top_boundary = int(height * upper_boundary_ratio)
    modified_mask_image = Image.new('L', ori_shape, 0)
    modified_mask_image.paste(mask_image.crop((0, top_boundary, width, height)), (0, top_boundary))

    blur_kernel_size = int(0.1 * ori_shape[0] // 2 * 2) + 1
    mask_array = cv2.GaussianBlur(np.array(modified_mask_image), (blur_kernel_size, blur_kernel_size), 0)
    return mask_array, crop_box
