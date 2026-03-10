#MSDS24020
#Izba Atif
#Assignment 6

import numpy as np
import cv2
from skimage.segmentation import slic
import imageio
from random import sample, randint

#compute_superpixels(image_rgb, n_segments, compactness) -> label map
def compute_superpixels(image_rgb, n_segments=400, compactness=10.0):
    #Compute SLIC superpixels.
    img = image_rgb.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    labels = slic(img, n_segments=n_segments, compactness=compactness, start_label=0)
    #Returns label map of shape (H, W) with integer labels (0..K-1)
    return labels.astype(np.int32)


def intgrl_img(img):
    #takes as input 2d array
    #turns image to float type
    img_float = img.astype(np.float64)
    #return integral image in shape (H+1, W+1)
    img = cv2.integral(img_float)
    return img

def rect_sum_intgrl(img, x1, y1, x2, y2):
    #Sum of rectangle [x1..x2, y1..y2] inclusive using integral image
    #Coordinates are 0-based pixels.
    #integral img indexing: ii[row+1, col+1]
    return float(img[y2+1, x2+1] - img[y1, x2+1] - img[y2+1, x1] + img[y1, x1])

#For each unique label, build integral image for its binary mask and compute size.
def build_superpixel_integrals(labels):
    #get unique labels
    unique_labels = np.unique(labels)
    integrals = {}
    sizes = {}
    #for those unique labels
    for lab in unique_labels:
        #get mask
        mask = (labels == lab).astype(np.uint8)
        #apply integral
        ii = intgrl_img(mask)
        #add to integrals and sizes dict
        integrals[int(lab)] = ii
        sizes[int(lab)] = int(mask.sum())
    #returns dicts: integrals[label] = integral image, sizes[label] = count pixels
    return integrals, sizes

#ss_score_for_window(labels, integrals, sizes, window)
def ss_score_for_window(labels, integrals, sizes, x1, y1, x2, y2):
    #get the shape of labels
    H, W = labels.shape
    #clip coordinates
    x1c, y1c = max(0, int(x1)), max(0, int(y1))
    x2c, y2c = min(W-1, int(x2)), min(H-1, int(y2))
    if x2c < x1c or y2c < y1c:
        return 0.0

    #crop label patch
    patch = labels[y1c:y2c+1, x1c:x2c+1]
    #get a unique patch
    touched = np.unique(patch)
    total_penalty = 0.0
    #loop through the patch
    for lab in touched:
        #find the area in integral
        ii = integrals[int(lab)]
        area_in = rect_sum_intgrl(ii, x1c, y1c, x2c, y2c)
        total = float(sizes[int(lab)])
        #get the output area
        area_out = total - area_in
        if total <= 0:
            continue
        #penalty computation
        pen = min(area_in, area_out) / (total + 1e-12)
        total_penalty += pen
    
    if touched.size == 0:
        return 0.0

    #get mean penalty and score
    mean_penalty = total_penalty / float(touched.size)
    score = 1.0 - mean_penalty
    return float(score)


#For each n_segments candidate, compute SS scores for random sampled windows on training set.
#helper to create score distribution
def compute_scores(image_paths, gt_boxes, n_segments_list, sample_windows_fn,
                                  samples_per_image=500):
    #store results
    results = {}
    for nseg in n_segments_list:
        #positive and negative results
        pos_scores = []
        neg_scores = []
        #loop through images
        for img_path in image_paths:
            basename = img_path.split('/')[-1]
            gt_boxes = gt_boxes.get(basename, [])

            #read image and get shape
            img = imageio.imread(img_path)
            H, W = img.shape[:2]
            #get the integrals and sizes
            labels = compute_superpixels(img, n_segments=nseg, compactness=10.0)
            integrals, sizes = build_superpixel_integrals(labels)

            #sample windows
            windows = sample_windows_fn((H, W), samples_per_image)
            for (x1, y1, x2, y2) in windows:
                #get the scores
                score = ss_score_for_window(labels, integrals, sizes, x1, y1, x2, y2)
                #find IoU with GT boxes
                max_iou = 0.0
                #loop over gt boxes
                for gt in gt_boxes:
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
                        #compute iou
                        iou = inter_area / float(area_a + area_b - inter_area + 1e-12)
                        if iou > max_iou:
                            max_iou = iou
                #append to positive or negative respectively
                if max_iou >= 0.5:
                    pos_scores.append(score)
                else:
                    neg_scores.append(score)
        results[nseg] = (pos_scores, neg_scores)
    return results
