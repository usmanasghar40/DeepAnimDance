import numpy as np
import cv2
import os
import pickle
import sys

from VideoSkeleton import VideoSkeleton
from VideoSkeleton import combineTwoImages
from VideoReader import VideoReader
from Skeleton import Skeleton
from GenNearest import GenNeirest
from GenVanillaNN import *
from GenGAN import *


class DanceDemo:
    """ class that run a demo of the dance.
        The animation/posture from self.source is applied to character define self.target using self.gen
    """
    def __init__(self, filename_src, typeOfGen=2):
        self.target = VideoSkeleton( "data/taichi1.mp4" )
        self.source = VideoReader(filename_src)
        if typeOfGen==1:           # Nearest
            print("Generator: GenNearest")
            self.generator = GenNeirest(self.target)
        elif typeOfGen==2:         # VanillaNN with skeleton 26D input
            print("Generator: GenVanillaNN (skeleton 26D)")
            self.generator = GenVanillaNN(self.target, loadFromFile=True, optSkeOrImage=1)
        elif typeOfGen==3:         # GAN
            print("Generator: GenGAN")
            self.generator = GenGAN(self.target, loadFromFile=True)
        else:
            print("DanceDemo: typeOfGen error!!!")


    def draw(self):
        ske = Skeleton()
        image_err = np.zeros((256, 256, 3), dtype=np.uint8)
        image_err[:, :] = (0, 0, 255)  # (B, G, R)
        for i in range(self.source.getTotalFrames()):
            image_src = self.source.readFrame()
            # Skip if frame could not be read
            if image_src is None:
                continue
            if i%5 == 0:
                isSke, image_src, ske = self.target.cropAndSke(image_src, ske)
                if isSke:
                    ske.draw(image_src)
                    image_tgt = self.generator.generate(ske)            # GENERATOR !!!
                    image_tgt = image_tgt*255
                    image_tgt = cv2.resize(image_tgt, (128, 128))
                else:
                    image_tgt = image_err
                image_combined = combineTwoImages(image_src, image_tgt)
                image_combined = cv2.resize(image_combined, (512, 256))
                cv2.imshow('Image', image_combined)
                key = cv2.waitKey(1)
                if key & 0xFF == ord('q'):
                    break
                if key & 0xFF == ord('n'):
                    self.source.readNFrames( 100 )
        cv2.destroyAllWindows()

if __name__ == '__main__':

    GEN_TYPE = 1  # Nearest Neighbor - realistic but no generalization
    GEN_TYPE = 2  # VanillaNN (26D skeleton) - smooth but blurry
    # GEN_TYPE = 3  # GAN - sharper, more realistic images


    # ddemo = DanceDemo("data/taichi2_full.mp4", GEN_TYPE)
    # ddemo = DanceDemo("data/taichi2.mp4", GEN_TYPE)
    ddemo = DanceDemo("data/karate1.mp4", GEN_TYPE)
    ddemo.draw()

