#MSDS24020
#Izba Atif
#Assignment 6

import os
import glob
import random
import argparse
import numpy as np
import cv2
import imageio.v2 as imageio
from tqdm import tqdm
from lxml import etree
from matplotlib import pyplot as plt

from ms import (
    multi_scale_saliency,
    binary_saliency,
    learn_ms_thresholds,
    compute_integral_image_float,
    ms_score_for_window
)

from ss import (
    compute_superpixels,
    ss_score_for_window,
    build_superpixel_integrals
)

from cc import (
    quantize_lab,
    build_integral_histograms,
    cc_score_for_window
)



#function to store all bounding boxes from the XML annotation.
def read_boxes(xml_path):
    boxes = []
    if not os.path.exists(xml_path):
        return boxes
    tree = etree.parse(xml_path)
    root = tree.getroot()
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        xmin = int(float(bb.find("xmin").text))
        ymin = int(float(bb.find("ymin").text))
        xmax = int(float(bb.find("xmax").text))
        ymax = int(float(bb.find("ymax").text))
        boxes.append((xmin, ymin, xmax, ymax))
    return boxes

#Intersection-over-Union
def iou(A, B):
    #Unpack the coordinates
    ax1, ay1, ax2, ay2 = A
    bx1, by1, bx2, by2 = B
    #Compute intersection rectangle:
    #top-left corner = max of coords
    #bottom-right corner = min of coords
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    #If there is no overlap, IoU = 0.
    if ix2 < ix1 or iy2 < iy1:
        return 0.0
    #Compute area of intersection and areas of each bounding box
    inter = (ix2 - ix1 + 1) * (iy2 - iy1 + 1)
    areaA = (ax2 - ax1 + 1) * (ay2 - ay1 + 1)
    areaB = (bx2 - bx1 + 1) * (by2 - by1 + 1)
    return inter / float(areaA + areaB - inter + 1e-12)


def sample_windows(img_shape, N=1000, min_size=20):
    #extract height (H) and width (W) of the image.
    H, W = img_shape
    windows = []
    #Randomly pick width and height for the window.
    #Max window size is half the image size.
    for _ in range(N):
        w = random.randint(min_size, max(min_size, W // 2))
        h = random.randint(min_size, max(min_size, H // 2))
        #Random position where the window fits inside the image
        x1 = random.randint(0, W - w)
        y1 = random.randint(0, H - h)
        x2 = x1 + w
        y2 = y1 + h
        #Add the window to the list
        windows.append((x1, y1, x2, y2))
    return windows


#helper func to draw rectangles
def draw_rects_on_image(img, rects, color=(0, 255, 0), thickness=2, max_draw=100):
    out = img.copy()
    drawn = 0
    for (x1, y1, x2, y2) in rects:
        if drawn >= max_draw:
            break
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        drawn += 1
    return out

#normalize array to 0–1
def normalize_arr(arr):
    mi, ma = np.min(arr), np.max(arr)
    if ma - mi > 1e-8:
        return (arr - mi) / (ma - mi)
    else:
        return np.zeros_like(arr)



#Used to choose SS/CC parameters using Bayesian separation
def bayesian_score_from_samples(pos_scores, neg_scores, num_bins=30):
    #If no samples, score = negative infinity (worst)
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return -np.inf
    #Convert lists to arrays
    pos = np.array(pos_scores)
    neg = np.array(neg_scores)
    all_scores = np.concatenate([pos, neg])
    #Build histogram and bins
    bins = np.linspace(all_scores.min() - 1e-6, all_scores.max() + 1e-6, num_bins + 1)

    pos_hist, _ = np.histogram(pos, bins=bins)
    neg_hist, _ = np.histogram(neg, bins=bins)

    #Laplace smoothing (avoid 0 probability)
    pos_hist = pos_hist.astype(np.float64) + 1.0
    neg_hist = neg_hist.astype(np.float64) + 1.0

    #Convert counts -> probabilities
    pos_lik = pos_hist / pos_hist.sum()
    neg_lik = neg_hist / neg_hist.sum()

    #For each sample, find the bin it falls in
    idx_pos = np.clip(np.searchsorted(bins, pos, side='right') - 1, 0, len(pos_lik)-1)
    idx_neg = np.clip(np.searchsorted(bins, neg, side='right') - 1, 0, len(neg_lik)-1)

    #Sum log-likelihoods sc0re
    score = np.sum(np.log(pos_lik[idx_pos])) + np.sum(np.log(neg_lik[idx_neg]))
    return float(score)


#learn ss
def learn_ss_parameter(train_imgs, gt_map, candidates=(100, 200, 300, 400)):
    print("\n=== Learning SS n_segments ===")
    #set to very bad value
    best_val = -np.inf
    best_param = None

    #loop through each candidate superpixel count
    for nseg in candidates:
        print(f"Testing n_segments = {nseg}")
        #store SS scores of windows that overlap objects and windows that don’t
        pos_scores = []
        neg_scores = []
        for img_path in tqdm(train_imgs, desc=f"SS nseg={nseg}"):
            #Load image and ground truth boxes
            img = imageio.imread(img_path)
            H, W = img.shape[:2]
            xmlname = os.path.basename(img_path).replace(".jpg", ".xml")
            gt_boxes = gt_map.get(xmlname, [])
            #compute superpixels and integrals
            labels = compute_superpixels(img, n_segments=nseg)
            integrals, sizes = build_superpixel_integrals(labels)
            #random window generation and oop through sampled windows
            windows = sample_windows((H, W), N=600)
            for (x1, y1, x2, y2) in windows:
                #ss sc0re 
                score = ss_score_for_window(labels, integrals, sizes, x1, y1, x2, y2)
                max_i = 0.0
                #Compute IoU with each GT box
                for g in gt_boxes:
                    max_i = max(max_i, iou((x1, y1, x2, y2), g))
                #Classify window as positive or negative
                if max_i >= 0.5:
                    pos_scores.append(score)
                else:
                    neg_scores.append(score)
        #Bayesian evaluation
        val = bayesian_score_from_samples(pos_scores, neg_scores)
        print(f" → Bayesian score = {val:.3f}")
        #keep best
        if val > best_val:
            best_val = val
            best_param = nseg

    print("Best SS n_segments =", best_param)
    return best_param


#learn cc
def learn_cc_parameter(train_imgs, gt_map, candidates=(1.2, 1.4, 1.6, 1.8, 2.0)):
    print("\n=== Learning CC theta ===")
    #set to very bad value
    best_val = -np.inf
    best_theta = None
    #loop through thetas
    for theta in candidates:
        print(f"Testing theta = {theta}")
        pos_scores = []
        neg_scores = []
        for img_path in tqdm(train_imgs, desc=f"CC theta={theta}"):
            #Load image and ground truth boxes
            img = imageio.imread(img_path)
            H, W = img.shape[:2]
            xmlname = os.path.basename(img_path).replace(".jpg", ".xml")
            gt_boxes = gt_map.get(xmlname, [])
            #Quantize image into color bins
            bin_ids, num_bins = quantize_lab(img)
            #Build histograms for each window using integral images
            integrals = build_integral_histograms(bin_ids, num_bins)
            windows = sample_windows((H, W), N=600)
            for (x1, y1, x2, y2) in windows:
                #compute CC score
                score = cc_score_for_window(integrals, bin_ids, x1, y1, x2, y2, theta)
                max_i = 0.0
                for g in gt_boxes:
                    max_i = max(max_i, iou((x1, y1, x2, y2), g))
                #classify as neg | pos
                if max_i >= 0.5:
                    pos_scores.append(score)
                else:
                    neg_scores.append(score)
        val = bayesian_score_from_samples(pos_scores, neg_scores)
        print(f" → Bayesian score = {val:.3f}")
        #keep best
        if val > best_val:
            best_val = val
            best_theta = theta

    print("Best CC theta =", best_theta)
    return best_theta


#main
if __name__ == "__main__":
    #argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_folder", type=str, required=True,
                        help="VOC-style folder with JPEGImages/ and Annotations/")
    parser.add_argument("--output_folder", type=str, required=True)
    parser.add_argument("--save_top_k", type=int, default=50, help="How many top windows to draw per cue")
    args = parser.parse_args()

    #get image and annotations directory
    img_dir = os.path.join(args.input_folder, "JPEGImages")
    ann_dir = os.path.join(args.input_folder, "Annotations")

    #get images
    all_imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if len(all_imgs) < 10:
        raise ValueError("Dataset must contain at least 10 images.")

    #pick 10 random images for training
    train_imgs = random.sample(all_imgs, 10)

    #prepare output folders
    os.makedirs(args.output_folder, exist_ok=True)
    training_dir = os.path.join(args.output_folder, "training_images")
    ms_dir = os.path.join(args.output_folder, "MS")
    ss_dir = os.path.join(args.output_folder, "SS")
    cc_dir = os.path.join(args.output_folder, "CC")
    obj_dir = os.path.join(args.output_folder, "Objectness")
    for d in (training_dir, ms_dir, ss_dir, cc_dir, obj_dir):
        os.makedirs(d, exist_ok=True)

    #save selected training images
    for p in train_imgs:
        img = imageio.imread(p)
        imageio.imwrite(os.path.join(training_dir, os.path.basename(p)), img)

    #build gt_map for training images
    gt_map = {}
    for p in train_imgs:
        xmlname = os.path.basename(p).replace(".jpg", ".xml")
        gt_map[xmlname] = read_boxes(os.path.join(ann_dir, xmlname))

    #learn ms
    print("Learning MS threshold...")
    best_ms_t, ms_scores_dict = learn_ms_thresholds(train_imgs, gt_map,
                                                    scales=(16, 24, 32, 48, 64),
                                                    thresh=np.linspace(0.05, 0.95, 19))
    
    print("Selected MS threshold:", best_ms_t)

    #learn ss and cc
    best_ss_n = learn_ss_parameter(train_imgs, gt_map, candidates=(100, 200, 300, 400,600))
    best_cc_theta = learn_cc_parameter(train_imgs, gt_map, candidates=(0.5,1.2, 1.4, 1.6, 1.8, 2.0))

    #save the parameters
    params_path = os.path.join(args.output_folder, "params.txt")
    with open(params_path, "w") as f:
        f.write(f"MS_threshold = {best_ms_t}\n")
        f.write(f"SS_n_segments = {best_ss_n}\n")
        f.write(f"CC_theta = {best_cc_theta}\n")
    print("Saved learned parameters to:", params_path)

    #save dataset and images
    print("\n=== Generating per-image results (MS, SS, CC, Objectness) ===")
    all_imgs_for_results = train_imgs 

    for img_path in tqdm(all_imgs_for_results, desc="Images"):
        img = imageio.imread(img_path)
        H, W = img.shape[:2]
        basename = os.path.basename(img_path)
        stem = os.path.splitext(basename)[0]

        #MS maps
        sal_map = multi_scale_saliency(img, scales=(16, 24, 32, 48, 64))  # float 0..1
        sal_bin = binary_saliency(sal_map, best_ms_t)
        #save saliency heatmap
        sal_vis = (sal_map * 255).astype(np.uint8)
        sal_color = cv2.applyColorMap(sal_vis, cv2.COLORMAP_JET)
        cv2.imwrite(os.path.join(ms_dir, f"{stem}_saliency.png"), sal_color)
        #save binary map
        cv2.imwrite(os.path.join(ms_dir, f"{stem}_binary.png"), (sal_bin * 255).astype(np.uint8))

        #integral for MS scoring
        sal_integral = compute_integral_image_float(sal_map)

        #ss maps
        labels = compute_superpixels(img, n_segments=best_ss_n)
        #visualize superpixels (random color per label)
        unique = np.unique(labels)
        color_map = (np.random.RandomState(0).rand(len(unique), 3) * 255).astype(np.uint8)
        label_to_color = {lab: tuple(map(int, color_map[i])) for i, lab in enumerate(unique)}
        sp_vis = np.zeros((H, W, 3), dtype=np.uint8)
        for y in range(H):
            for x in range(W):
                sp_vis[y, x] = label_to_color[labels[y, x]]
        cv2.imwrite(os.path.join(ss_dir, f"{stem}_superpixels.png"), cv2.cvtColor(sp_vis, cv2.COLOR_RGB2BGR))

        integrals_sp, sizes_sp = build_superpixel_integrals(labels)

        #CC precompute
        bin_ids, num_bins = quantize_lab(img)
        integrals_cc = build_integral_histograms(bin_ids, num_bins)

        #Sample windows and compute scores per cue
        windows = sample_windows((H, W), N=2000)
        ms_scores = []
        ss_scores = []
        cc_scores = []

        for (x1, y1, x2, y2) in windows:
            ms_s = ms_score_for_window(sal_integral, x1, y1, x2, y2)
            ss_s = ss_score_for_window(labels, integrals_sp, sizes_sp, x1, y1, x2, y2)
            cc_s = cc_score_for_window(integrals_cc, bin_ids, x1, y1, x2, y2, best_cc_theta)

            ms_scores.append(ms_s)
            ss_scores.append(ss_s)
            cc_scores.append(cc_s)

        ms_scores = np.array(ms_scores)
        ss_scores = np.array(ss_scores)
        cc_scores = np.array(cc_scores)

        #normalize each cue's scores 0..1 for this image
        ms_scores_n = normalize_arr(ms_scores)
        ss_scores_n = normalize_arr(ss_scores)
        cc_scores_n = normalize_arr(cc_scores)

        #Save top windows visualizations for each cue
        def save_top_windows(scores_norm, folder, tag, color):
            top_idx = np.argsort(-scores_norm)[:args.save_top_k]
            top_rects = [windows[i] for i in top_idx]
            drawn = draw_rects_on_image(cv2.cvtColor(img.copy(), cv2.COLOR_RGB2BGR), top_rects, color=color, thickness=2, max_draw=args.save_top_k)
            cv2.imwrite(os.path.join(folder, f"{stem}_top_{tag}.png"), drawn)

        save_top_windows(ms_scores_n, ms_dir, "MS", (0, 255, 0))
        save_top_windows(ss_scores_n, ss_dir, "SS", (255, 0, 0))
        save_top_windows(cc_scores_n, cc_dir, "CC", (0, 0, 255))

        #Combine into final Objectness score (equal weights)
        combined = (ms_scores_n + ss_scores_n + cc_scores_n) / 3.0
        combined_n = normalize_arr(combined)
        top_idx = np.argsort(-combined_n)[:args.save_top_k]
        top_rects = [windows[i] for i in top_idx]
        combined_vis = draw_rects_on_image(cv2.cvtColor(img.copy(), cv2.COLOR_RGB2BGR), top_rects, color=(0, 255, 255), thickness=2, max_draw=args.save_top_k)
        cv2.imwrite(os.path.join(obj_dir, f"{stem}_top_objectness.png"), combined_vis)



    print("\nAll outputs saved to:", args.output_folder)
    print(" - training images in:", training_dir)
    print(" - MS outputs in:", ms_dir)
    print(" - SS outputs in:", ss_dir)
    print(" - CC outputs in:", cc_dir)
    print(" - Objectness visualizations in:", obj_dir)