import numpy as np
import cv2

def get_image_blending(image,face,face_box,mask_array,crop_box):
    body = image
    x, y, x1, y1 = face_box
    x_s, y_s, x_e, y_e = crop_box
    # [NYX-MT-BLEND] 2026-12-31: clamp crop window to image bounds and take the
    # matching sub-rect of the stored mask; upstream assumes crop_box is always
    # inside the frame, which fails for tightly-cropped square portrait avatars
    # (cv2.blendLinear asserts src1/src2/weights identical sizes).
    H_img, W_img = body.shape[:2]
    xs_c, ys_c = max(int(x_s), 0), max(int(y_s), 0)
    xe_c, ye_c = min(int(x_e), W_img), min(int(y_e), H_img)
    face_large = body[ys_c:ye_c, xs_c:xe_c].copy()
    # [NYX-MT-BLEND r2] also clamp the FACE rect itself (review: face_box past an
    # image edge produced a shape-mismatch on the paste assignment)
    fx0, fy0 = max(int(x) - int(x_s), 0), max(int(y) - int(y_s), 0)
    fx1, fy1 = min(int(x1) - int(x_s), face_large.shape[1]), \
               min(int(y1) - int(y_s), face_large.shape[0])
    if fx1 > fx0 and fy1 > fy0:
        face_large[fy0:fy1, fx0:fx1] = face[
            fy0 - (int(y) - int(y_s)):fy1 - (int(y) - int(y_s)),
            fx0 - (int(x) - int(x_s)):fx1 - (int(x) - int(x_s))]

    mask_image = cv2.cvtColor(mask_array,cv2.COLOR_BGR2GRAY)
    mask_image = (mask_image/255).astype(np.float32)
    mask_image = mask_image[ys_c-int(y_s):ye_c-int(y_s), xs_c-int(x_s):xe_c-int(x_s)]

    body[ys_c:ye_c, xs_c:xe_c] = cv2.blendLinear(face_large,body[ys_c:ye_c, xs_c:xe_c],mask_image,1-mask_image)

    #body.paste(face_large, crop_box[:2], mask_image)
    return body