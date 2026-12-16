
import numpy as np
import cv2
import os
import pickle
import sys
import math

from VideoSkeleton import VideoSkeleton
from VideoReader import VideoReader
from Skeleton import Skeleton



class GenNeirest:
    """ class that Generate a new image from videoSke from a new skeleton posture
       Fonc generator(Skeleton)->Image
       Neirest neighbor method: it select the image in videoSke that has the skeleton closest to the skeleton
    """
    def __init__(self, videoSkeTgt):
        self.videoSkeletonTarget = videoSkeTgt

    def generate(self, ske):           
        """ generator of image from skeleton 
            Finds the image in the dataset whose skeleton is closest to the input skeleton
        """
        min_distance = float('inf')
        best_idx = 0
        
        # Search for the nearest skeleton in the dataset
        for i in range(self.videoSkeletonTarget.skeCount()):
            target_ske = self.videoSkeletonTarget.ske[i]
            distance = ske.distance(target_ske)
            if distance < min_distance:
                min_distance = distance
                best_idx = i
        
        # Return the image corresponding to the nearest skeleton
        image = self.videoSkeletonTarget.readImage(best_idx)
        # Resize to 64x64 for consistency
        image = cv2.resize(image, (64, 64))
        # Normalize to [0, 1] range for display
        image = image.astype(np.float32) / 255.0
        return image




