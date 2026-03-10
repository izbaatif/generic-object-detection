#MSDS24020
#Izba Atif
#Assignment 6


import numpy as np
import cv2
import imageio
from random import randint, uniform

from ss import intgrl_img, rect_sum_intgrl

def rgb_to_lab_uint8(image_rgb):
    #convert RGB image (uint8 or float) to LAB in OpenCV uint8 range (0..255)
    img = image_rgb
    if img.dtype != np.uint8:
        img = (img * 255.0).clip(0,255).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    return lab

def quantize_lab(image_rgb, bins=(4,4,4)):
    #Quantize LAB into discrete bin IDs.
    lab = rgb_to_lab_uint8(image_rgb)
    L = lab[:,:,0].astype(np.int32)
    A = lab[:,:,1].astype(np.int32)
    Bc = lab[:,:,2].astype(np.int32)
    #bins: tuple (bL, bA, bB)
    bL, bA, bB = bins
    Lq = (L * bL) // 256
    Aq = (A * bA) // 256
    Bq = (Bc * bB) // 256
    bin_id = (Lq * (bA*bB)) + (Aq * bB) + Bq
    num_bins = bL * bA * bB
    #Returns bin_id map (H,W) and total number of bins.
    return bin_id.astype(np.int32), num_bins


#Build a list of integral images, one per color bin.
def build_integral_histograms(bin_ids, num_bins):
    integrals = []
    H, W = bin_ids.shape
    for b in range(num_bins):
        mask = (bin_ids == b).astype(np.uint8)
        #integrals[b] is integral image for mask==b
        integrals.append(intgrl_img(mask))
    return integrals


#cmpute histogram vector for rectangle using integral histograms
def hist_from_integrals(integrals, x1, y1, x2, y2):
    h = np.zeros(len(integrals), dtype=np.float32)
    #get the rect sum
    for i, ii in enumerate(integrals):
        h[i] = rect_sum_intgrl(ii, x1, y1, x2, y2)
    #returns array length = num_bins
    return h


#calculate chi-square distance for normalized histograms.
def chi_square_distance(h1, h2):
    denom = h1 + h2 + 1e-12
    diff = (h1 - h2)
    chi = 0.5 * np.sum((diff * diff) / denom)
    return float(chi)

#Compute color contrast score between window and its surrounding
def cc_score_for_window(integrals, bin_ids, x1, y1, x2, y2, theta=1.4):
    H, W = bin_ids.shape
    #clamp window
    #compute bounding surround by expanding window by factor theta (centered)
    x1c, y1c = max(0, int(x1)), max(0, int(y1))
    x2c, y2c = min(W-1, int(x2)), min(H-1, int(y2))
    if x2c < x1c or y2c < y1c:
        return 0.0
    #window hist
    h_in = hist_from_integrals(integrals, x1c, y1c, x2c, y2c)
    #center and size
    cx = (x1c + x2c) / 2.0
    cy = (y1c + y2c) / 2.0
    w = (x2c - x1c + 1)
    h = (y2c - y1c + 1)
    w_sur = int(round(w * theta))
    h_sur = int(round(h * theta))
    xs1 = int(round(cx - w_sur/2.0))
    ys1 = int(round(cy - h_sur/2.0))
    xs2 = xs1 + w_sur - 1
    ys2 = ys1 + h_sur - 1
    #clip
    xs1 = max(0, xs1); ys1 = max(0, ys1)
    xs2 = min(W-1, xs2); ys2 = min(H-1, ys2)
    #hist of surround rect
    h_sur_rect = hist_from_integrals(integrals, xs1, ys1, xs2, ys2)
    #compute hist_in and hist_surround (surround_rect - window)
    h_sur = h_sur_rect - h_in
    #normalize histograms and compute chi-square
    sum_in = np.sum(h_in)
    sum_sur = np.sum(h_sur)
    if sum_in > 0:
        h_in_n = h_in / sum_in
    else:
        h_in_n = np.zeros_like(h_in)
    if sum_sur > 0:
        h_sur_n = h_sur / sum_sur
    else:
        h_sur_n = np.zeros_like(h_sur)
    #convert chi-square to bounded score in [0,1] via 1 - exp(-chi)
    chi = chi_square_distance(h_in_n, h_sur_n)
    # map to [0,1]
    score = 1.0 - np.exp(-chi)
    return float(score)

#get the cc scores positive and negative
#helper to create score distribution
def compute_cc_scores_for_windows(image_paths, gt_boxes, theta_list, bins=(4,4,4),
                                  sample_windows_fn=None, samples_per_image=500):

    #For each theta in theta_list, compute CC scores for random windows on training images
    if sample_windows_fn is None:
        raise ValueError("sample_windows_fn must be provided")
    results = {}
    for theta in theta_list:
        #positive and negative results
        pos_scores = []
        neg_scores = []
        #loop through images
        for img_path in image_paths:
            basename = img_path.split('/')[-1]
            gt_boxes = gt_boxes.get(basename, [])
            #read image and get bins
            img = imageio.imread(img_path)
            bin_ids, num_bins = quantize_lab(img, bins=bins)
            integrals = build_integral_histograms(bin_ids, num_bins)
            windows = sample_windows_fn(img.shape[:2], samples_per_image)
            for (x1, y1, x2, y2) in windows:
                #get scores
                score = cc_score_for_window(integrals, bin_ids, x1, y1, x2, y2, theta=theta)
                #IoU label
                max_iou = 0.0
                for gt in gt_boxes:
                    #calculate iou
                    gx1, gy1, gx2, gy2 = int(gt[0]), int(gt[1]), int(gt[2]), int(gt[3])
                    inter_x1 = max(gx1, x1)
                    inter_y1 = max(gy1, y1)
                    inter_x2 = min(gx2, x2)
                    inter_y2 = min(gy2, y2)
                    #get the areas
                    if inter_x2 >= inter_x1 and inter_y2 >= inter_y1:
                        inter_area = (inter_x2 - inter_x1 + 1) * (inter_y2 - inter_y1 + 1)
                        area_a = (gx2 - gx1 + 1) * (gy2 - gy1 + 1)
                        area_b = (x2 - x1 + 1) * (y2 - y1 + 1)
                        iou = inter_area / float(area_a + area_b - inter_area + 1e-12)
                        if iou > max_iou:
                            max_iou = iou
                #append to positive or negative respectively
                if max_iou >= 0.5:
                    pos_scores.append(score)
                else:
                    neg_scores.append(score)
        results[theta] = (pos_scores, neg_scores)
    return results
