#MSDS24020
#Izba Atif
#Assignment 6

import numpy as np
import cv2
from scipy import fftpack, ndimage
import imageio

#function to find integral
def compute_integral_image_float(img_float):
    #returns (H+1, W+1) float image
    return cv2.integral((img_float * 255.0).astype(np.float32))


#computes average saliency inside a window using the integral image trick.
def ms_score_for_window(integral_img, x1, y1, x2, y2):
    #clamp coordinates
    #(H+1, W+1)
    H_int, W_int = integral_img.shape

    #Clamp all indices between [0, W_int - 1]
    x1i = max(0, min(int(x1), W_int - 1))
    y1i = max(0, min(int(y1), H_int - 1))
    x2i = max(0, min(int(x2 + 1), W_int - 1))
    y2i = max(0, min(int(y2 + 1), H_int - 1))

    #Compute sum inside the box using integral formula
    s = (integral_img[y2i, x2i]
         - integral_img[y1i, x2i]
         - integral_img[y2i, x1i]
         + integral_img[y1i, x1i])

    #area in original coordinates
    area = float((x2 - x1 + 1) * (y2 - y1 + 1))
    if area <= 0:
        return 0.0
    #return divided by 255 to normalize MS scores to 0–1 range.
    return float(s / (255.0 * area))

def spectral_residual(img):
    #takes as input 2d float image
    #convert to float
    arr = img.astype(np.float32)
    #get the image shape
    H, W = arr.shape

    # 2D FFT
    F = fftpack.fft2(arr)
    A = np.abs(F)
    P = np.angle(F)

    #log amplitude
    #add a small value to avoid log 0
    logA = np.log(A + 1e-8)

    #local average with 3x3 box filter
    kernel = np.ones((3, 3)) / 9.0
    avg_logA = ndimage.convolve(logA, kernel, mode='reflect')

    #spectral residual
    spec_res = logA - avg_logA

    #new amplitude
    new_A = np.exp(spec_res)

    #construct new complex spectrum with original phase
    F_new = new_A * np.exp(1j * P)

    #inverse FFT
    sal_complex = fftpack.ifft2(F_new)
    sal = np.abs(sal_complex) ** 2

    #gaussian smoothing
    sal_sm = ndimage.gaussian_filter(sal.astype(np.float32), sigma=2.0)

    #normalize to 0-1
    mi, ma = sal_sm.min(), sal_sm.max()
    if ma - mi > 1e-8:
        sal_norm = (sal_sm - mi) / (ma - mi)
    else:
        sal_norm = np.zeros_like(sal_sm, dtype=np.float32)
    
    #Returns saliency map (same size, float).
    return sal_norm.astype(np.float32)


#Compute MS saliency map as average spectral residual across channels and scales.
def multi_scale_saliency(image_rgb, scales=(16, 24, 32, 48, 64)):
    #Takes input image_rgb: HxWx3 uint8 or float 0-1
    img = image_rgb.astype(np.float32)
    #normalize rgb
    if img.max() > 1.0:
        img = img / 255.0

    H, W = img.shape[:2]
    channels = [img[:, :, c] for c in range(3)]
    accum = np.zeros((H, W), dtype=np.float32)
    count = 0
    for ch in channels:
        for s in scales:
            #downsample to s x s
            small = cv2.resize(ch, (s, s), interpolation=cv2.INTER_AREA)
            sal_small = spectral_residual(small)
            #upsample back
            sal_up = cv2.resize(sal_small, (W, H), interpolation=cv2.INTER_LINEAR)
            accum += sal_up
            count += 1
    if count > 0:
        accum /= float(count)
    #final normalize
    mi, ma = accum.min(), accum.max()
    if ma - mi > 1e-8:
        accum = (accum - mi) / (ma - mi)
    else:
        accum = np.zeros_like(accum)

    #returns saliency_map float32 0-1
    return accum.astype(np.float32)

#Threshold saliency map. return binary map
def binary_saliency(sal_map, thresh):
    return (sal_map >= thresh).astype(np.uint8)



#Learn best threshold per scale by maximizing IoU between connected components 
# and GT boxes across training images.
def learn_ms_thresholds(image_paths, gt_dict, scales=(16,24,32,48,64),
                        thresh=None, max_components=500):
    #takes inputs: images dir
    #gt_boxes: list of bbox tuples (xmin,ymin,xmax,ymax)
    #scales: scales used to compute saliency
    #thresh: list of thresholds to test (0-1)

    if thresh is None:
        thresh = np.linspace(0.05, 0.95, 1)

    # accumulate IoU scores for each threshold
    thresh_scores = {t: 0.0 for t in thresh}
    thresh_counts = {t: 0 for t in thresh}

    for img_path in image_paths:
        basename = img_path.split('/')[-1]
        gt_boxes = gt_dict.get(basename, [])
        if len(gt_boxes) == 0:
            continue

        
        img = imageio.imread(img_path)
        sal_map = multi_scale_saliency(img, scales=scales)
        for t in thresh:
            binmap = binary_saliency(sal_map, t)
            #connected components -> blobs
            num_labels, labels_im = cv2.connectedComponents(binmap.astype(np.uint8))
            #skip trivial
            if num_labels <= 1:
                continue
            # get bounding boxes per component
            comp_boxes = []
            for lab in range(1, num_labels):
                ys, xs = np.where(labels_im == lab)
                if xs.size == 0:
                    continue
                x1, x2 = xs.min(), xs.max()
                y1, y2 = ys.min(), ys.max()
                area = (x2 - x1 + 1) * (y2 - y1 + 1)
                if area == 0:
                    continue
                comp_boxes.append((x1, y1, x2, y2))
            #compute IoU between components and GT boxes; sum max IoU per GT (like coverage)
            total_iou = 0.0
            for gt in gt_boxes:
                gx1, gy1, gx2, gy2 = int(gt[0]), int(gt[1]), int(gt[2]), int(gt[3])
                best_iou = 0.0
                for cb in comp_boxes:
                    bx1, by1, bx2, by2 = cb
                    inter_x1 = max(gx1, bx1)
                    inter_y1 = max(gy1, by1)
                    inter_x2 = min(gx2, bx2)
                    inter_y2 = min(gy2, by2)
                    if inter_x2 >= inter_x1 and inter_y2 >= inter_y1:
                        inter_area = (inter_x2 - inter_x1 + 1) * (inter_y2 - inter_y1 + 1)
                        area_a = (gx2 - gx1 + 1) * (gy2 - gy1 + 1)
                        area_b = (bx2 - bx1 + 1) * (by2 - by1 + 1)
                        iou = inter_area / float(area_a + area_b - inter_area + 1e-12)
                        if iou > best_iou:
                            best_iou = iou
                total_iou += best_iou
            thresh_scores[t] += total_iou
            thresh_counts[t] += len(gt_boxes)

    # compute average IoU per GT across dataset for each threshold
    avg_scores = {}
    for t in thresh:
        cnt = thresh_counts[t] if thresh_counts[t] > 0 else 1
        avg_scores[t] = thresh_scores[t] / float(cnt)

    # pick threshold with maximum avg IoU
    best_t = max(avg_scores.items(), key=lambda x: x[1])[0]

    #Returns best_thresh (float) chosen over candidates for the combined saliency map
    return best_t, avg_scores