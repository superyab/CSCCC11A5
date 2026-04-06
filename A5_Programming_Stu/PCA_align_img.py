#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A5 - Lab 9 - Task 1 Starter Code 
"""

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


def align_image(img_path: str, mask_img_path: str, output_path: str) -> None:
    """Create a PNG file with pathname of output_path that contains the Y-axis aligned
    image of the original image with path name of img_path based on the 
    binary mask image with path  name of mask_img_path

    Preconditions:
        img_path and mask_img_path exist and are valid image files
    Parameters
    ----------
    img_path : str
        the path to an image where an object may not be Y-axis aligned
    mask_img_path : str
        the path to a binary mask image for the object to be Y-axis aligned
    output_path : str
        the path to the Y-axis aligned object image file. 
        The aligned image has the same number of pixels as the original image
    Returns
    -------
        None
    """
    # Load the greyscale right half image

    image = Image.open(img_path)
    mask_image = Image.open(mask_img_path)

    # Convert the image to a NumPy array
    image_matrix = np.array(image)
    mask_image_matrix = np.array(mask_image)

    # for visualizatation/debugging purpose
    plt.imshow(image_matrix, cmap='gray')
    plt.show()
    plt.imshow(mask_image_matrix, cmap='gray')
    plt.show()

    # Complete the rest of the code to align the image to Y-axis 
    # 1) Collect foreground coordinates from binary mask
    ys, xs = np.nonzero(mask_image_matrix > 0)
    if ys.size == 0:
        raise ValueError('Mask image contains no foreground pixels.')

    # 2) Center points and compute covariance
    x = xs.astype(float)
    y = -ys.astype(float)  # flip y so Cartesian angle formulas apply
    x_center = x - np.mean(x)   
    y_center = y - np.mean(y)
    points = np.column_stack((x_center, y_center))
    cov = np.cov(points, rowvar=False)

    # 3) Principal direction = eigenvector with largest eigenvalue
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal_vec = eigvecs[:, np.argmax(eigvals)]
    vx, vy = principal_vec[0], principal_vec[1]

    # 4) Rotate by alpha = pi/2 - theta to align with Y-axis
    theta = np.arctan2(vy, vx)
    alpha = (np.pi / 2) - theta
    if alpha > np.pi / 2:
        alpha -= np.pi
    elif alpha < -np.pi / 2:
        alpha += np.pi
    angle_deg = np.degrees(alpha)

    rotated_img = image.rotate(angle_deg, resample=Image.BILINEAR, expand=False)

    # Save the rotated image
    rotated_img.save(output_path)

    

aligned_img_path = align_image('MRI_aligned.png', 'MRI_mask.png', 'MRI_aligned.png')