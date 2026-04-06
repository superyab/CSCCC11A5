#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A5 - Lab 9 - Task 3 Clustering
"""
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from sklearn.cluster import KMeans
import numpy as np


img =mpimg.imread('X1.jpg')
img = img.astype('float64')
img = img/255.0
img_r = img.reshape((img.shape[0]*img.shape[1],3))


kmeans = KMeans(XXX,  init='random', tol=10) # Specifiy number of clusters
kmeans.fit(XXX) # fit input data
labels = XXX # labels of the clustering algorithm
center = XXX # cluster centers


segmentation = labels.reshape((img.shape[0],img.shape[1]))
plt.imshow(img)
plt.imshow(segmentation)


###################################################################################

gmm = GaussianMixture(XXX) #Specify number of clusters and covariance shape
gmm.fit(XXX)#  fit input data 
labels = XXX #labels of the clustering algorithm
segmentation = labels.reshape((img.shape[0],img.shape[1]))
plt.imshow(segmentation)
Mean = XXX # Mean for GMM. 
Cov = XXX # Covariance for GMM.
