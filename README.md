# Pose-Guided Image Synthesis for Human Motion Transfer

## Team

- Muhammad Usman ASGHER
- Muhammad Safi Ullah ADAM

---

Coursework built on the instructor's starter code,
[ucacaxm/DeepAnimDance](https://github.com/ucacaxm/DeepAnimDance). Our work is mainly the
generators in `src/GenNearest.py`, `src/GenVanillaNN.py`, `src/GenGAN.py` and the demo script.

---

## Overview

This project implements human motion transfer using body pose (skeleton) information as an intermediate representation. Given a source motion and a target person, the system generates a new video where the target follows the source movements. The approach is inspired by Everybody Dance Now.

---

## Methods Implemented

- **Nearest Neighbor**: retrieves the closest pose from the dataset and outputs its image
- **Vanilla Neural Network (26D Pose)**: maps joint coordinates directly to RGB images
- **GAN**: improves visual realism using adversarial training

---

## Requirements

- Python **3.11** recommended
- Install dependencies:

```bash
pip install -r requirements.txt
```

- Running the Demo

- Prepare frames and skeletons:

```bash
python src/VideoSkeleton.py
```

- Skeleton on test image:

````bash
python src/Skeleton.py


- Run the motion transfer demo:

```bash
python src/DanceDemo.py
````

## Controls

- q — quit

- n — skip frames

## Change generator in DanceDemo.py:

- GEN_TYPE = 1 # Nearest Neighbor
- GEN_TYPE = 2 # Vanilla NN
- GEN_TYPE = 3 # GAN

## Training

- Vanilla Neural Network

```bash
python src/GenVanillaNN.py
```

- GAN

```bash
python src/GenGAN.py
```

Trained models are saved in data/Dance/.

## Observations

- Nearest Neighbor yields realistic but limited results

- Vanilla NN generalizes to new poses but produces blur

- GAN generates sharper and more visually convincing images

## Conclusion

Pose-based generation is an effective strategy for motion transfer. Adversarial training significantly enhances image quality compared to simple regression-based approaches.
