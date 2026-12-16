
import numpy as np
import cv2
import os
import pickle
import sys
import math

import matplotlib.pyplot as plt

from torchvision.io import read_image
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.optim as optim
from torch.utils.data import Dataset
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

from VideoSkeleton import VideoSkeleton
from VideoReader import VideoReader
from Skeleton import Skeleton
from GenVanillaNN import * 



class Discriminator(nn.Module):
    """ Discriminator network for GAN
        Input: (batch, 3, 64, 64) image tensor
        Output: (batch, 1) probability that the image is real
    """
    def __init__(self, ngpu=0):
        super().__init__()
        self.ngpu = ngpu
        
        self.model = nn.Sequential(
            # Input: (batch, 3, 64, 64) -> (batch, 64, 32, 32)
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # (batch, 64, 32, 32) -> (batch, 128, 16, 16)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # (batch, 128, 16, 16) -> (batch, 256, 8, 8)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # (batch, 256, 8, 8) -> (batch, 512, 4, 4)
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            # (batch, 512, 4, 4) -> (batch, 1, 1, 1)
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.model(input).view(-1, 1).squeeze(1)
    



class GenGAN():
    """ class that Generate a new image from videoSke from a new skeleton posture
       Fonc generator(Skeleton)->Image
       Uses a GAN architecture with discriminator to improve image quality
    """
    def __init__(self, videoSke, loadFromFile=False, use_wgan_gp=False):
        self.netG = GenNNSke26ToImage()
        self.netD = Discriminator()
        self.real_label = 1.
        self.fake_label = 0.
        self.use_wgan_gp = use_wgan_gp
        self.lambda_gp = 10  # Gradient penalty coefficient for WGAN-GP
        self.filename = 'data/Dance/DanceGenGAN.pth'
        
        tgt_transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        self.dataset = VideoSkeletonDataset(videoSke, ske_reduced=True, target_transform=tgt_transform)
        self.dataloader = torch.utils.data.DataLoader(dataset=self.dataset, batch_size=32, shuffle=True)
        
        if loadFromFile and os.path.isfile(self.filename):
            print("GenGAN: Load=", self.filename, "   Current Working Directory=", os.getcwd())
            self.netG = torch.load(self.filename, weights_only=False)

    def compute_gradient_penalty(self, real_samples, fake_samples, device):
        """Compute gradient penalty for WGAN-GP"""
        batch_size = real_samples.size(0)
        alpha = torch.rand(batch_size, 1, 1, 1, device=device)
        alpha = alpha.expand_as(real_samples)

        # Interpolate between real and fake samples
        interpolated = alpha * real_samples + (1 - alpha) * fake_samples
        interpolated.requires_grad_(True)

        # Get discriminator output for interpolated images
        d_interpolated = self.netD(interpolated)

        # Calculate gradients of probabilities with respect to examples
        gradients = torch.autograd.grad(
            outputs=d_interpolated, 
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True, 
            retain_graph=True
        )[0]

        # Calculate gradient penalty
        gradients = gradients.view(batch_size, -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()

        return gradient_penalty

    def train(self, n_epochs=20):
        """ Train the GAN network """
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Training GAN on device: {device}")
        
        self.netG.to(device)
        self.netD.to(device)
        self.netG.apply(init_weights)
        self.netD.apply(init_weights)
        
        # Loss function
        criterion = nn.BCELoss()
        
        # Separate optimizers for generator and discriminator
        lr = 0.0002
        beta1 = 0.5
        optimizerD = optim.Adam(self.netD.parameters(), lr=lr, betas=(beta1, 0.999))
        optimizerG = optim.Adam(self.netG.parameters(), lr=lr, betas=(beta1, 0.999))
        
        # Additional loss for image reconstruction
        criterionL1 = nn.L1Loss()
        lambda_L1 = 100  # Weight for L1 loss
        
        print(f"Starting GAN Training for {n_epochs} epochs...")
        
        for epoch in range(n_epochs):
            running_loss_D = 0.0
            running_loss_G = 0.0
            
            for i, (ske_batch, real_images) in enumerate(self.dataloader):
                batch_size = real_images.size(0)
                
                # Move data to device
                ske_batch = ske_batch.to(device)
                real_images = real_images.to(device)
                
                # Labels
                real_labels = torch.full((batch_size,), self.real_label, dtype=torch.float, device=device)
                fake_labels = torch.full((batch_size,), self.fake_label, dtype=torch.float, device=device)
                
                # ========================================
                # Train Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
                # ========================================
                self.netD.zero_grad()
                
                # Train with real images
                output_real = self.netD(real_images)
                lossD_real = criterion(output_real, real_labels)
                
                # Generate fake images
                fake_images = self.netG(ske_batch)
                
                # Train with fake images
                output_fake = self.netD(fake_images.detach())
                lossD_fake = criterion(output_fake, fake_labels)
                
                # Total discriminator loss
                if self.use_wgan_gp:
                    gp = self.compute_gradient_penalty(real_images, fake_images.detach(), device)
                    lossD = lossD_real + lossD_fake + self.lambda_gp * gp
                else:
                    lossD = lossD_real + lossD_fake
                
                lossD.backward()
                optimizerD.step()
                
                # ========================================
                # Train Generator: maximize log(D(G(z))) + L1 reconstruction loss
                # ========================================
                self.netG.zero_grad()
                
                # Generate fake images again (for fresh computation graph)
                fake_images = self.netG(ske_batch)
                output = self.netD(fake_images)
                
                # GAN loss: fool the discriminator
                lossG_GAN = criterion(output, real_labels)
                
                # L1 reconstruction loss: make the generated image close to real
                lossG_L1 = criterionL1(fake_images, real_images) * lambda_L1
                
                # Total generator loss
                lossG = lossG_GAN + lossG_L1
                lossG.backward()
                optimizerG.step()
                
                running_loss_D += lossD.item()
                running_loss_G += lossG.item()
            
            # Print statistics every epoch
            avg_loss_D = running_loss_D / len(self.dataloader)
            avg_loss_G = running_loss_G / len(self.dataloader)
            print(f'Epoch [{epoch + 1}/{n_epochs}] Loss_D: {avg_loss_D:.4f} Loss_G: {avg_loss_G:.4f}')
        
        print('Finished GAN Training')
        
        # Save the generator model
        self.netG.to('cpu')
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)
        torch.save(self.netG, self.filename)
        print(f"Model saved to {self.filename}")

    def generate(self, ske):
        """ generator of image from skeleton """
        self.netG.eval()
        with torch.no_grad():
            # Preprocess the skeleton
            ske_t = torch.from_numpy(ske.__array__(reduced=True).flatten())
            ske_t = ske_t.to(torch.float32)
            ske_t = ske_t.reshape(1, Skeleton.reduced_dim, 1, 1)
            
            # Generate the image
            normalized_output = self.netG(ske_t)
            
            # Convert tensor to image
            res = self.dataset.tensor2image(normalized_output[0])
        return res




if __name__ == '__main__':
    force = False
    if len(sys.argv) > 1:
        filename = sys.argv[1]
        if len(sys.argv) > 2:
            force = sys.argv[2].lower() == "true"
    else:
        filename = "data/taichi1.mp4"
    print("GenGAN: Current Working Directory=", os.getcwd())
    print("GenGAN: Filename=", filename)

    targetVideoSke = VideoSkeleton(filename)

    #if False:
    if True:    # train or load
        # Train
        gen = GenGAN(targetVideoSke, False)
        gen.train(2000)  # GANs need many epochs (500-2000 recommended)
    else:
        gen = GenGAN(targetVideoSke, loadFromFile=True)    # load from file        


    for i in range(targetVideoSke.skeCount()):
        image = gen.generate(targetVideoSke.ske[i])
        #image = image*255
        nouvelle_taille = (256, 256) 
        image = cv2.resize(image, nouvelle_taille)
        cv2.imshow('Image', image)
        key = cv2.waitKey(-1)

