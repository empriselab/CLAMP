# CLAMP: Crowdsourcing a LArge-scale in-the-wild haptic dataset with an open-source device for Multimodal robot Perception

[![Python 3.12+](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-BSD-green.svg)](LICENSE)

This is the codebase for the paper [**CLAMP: Crowdsourcing a LArge-scale in-the-wild haptic dataset with an open-source device for Multimodal robot Perception**](https://emprise.cs.cornell.edu/clamp/).

[Project Website](https://emprise.cs.cornell.edu/clamp/) | [Paper](https://arxiv.org/pdf/2505.21495)

## Dataset

To download the CLAMP dataset, please go to [this link](https://doi.org/10.7910/DVN/HNS2Z4). We house raw data and a filtered dataset with pre-computed vision predictions for each object in our dataset. If you want to directly train models on our data, just use `CLAMP_dataset_filtered.npz`. 

## 🛠️ Installation

1. **Clone the repository:**
```bash
git clone https://github.com/empriselab/CLAMP.git
cd CLAMP
```

2. **Create a Conda Environment for our repository**
```bash
git submodule update --init --recursive
```

3. **Create a Conda Environment for our repository**
```bash
conda env create --file environment.yaml
```

4. Install the repository as a Python project
```bash
pip install -e .
```

## Model training

To train the haptic encoder, run:
```bash
python learning/haptic_learner.py
```

Next, to train the visuo-haptic model, first update the weights path of the haptic encoder you just trained. 
You can do this in the constructor of the InceptionTimeWithMLP class, located in `models/inception_time_with_mlp.py`.
Then, run: 

```bash
python learning/visuohaptic_learner.py
```

To finetune the visuo-haptic model on robot data, first update the weights path of the visuo-haptic model you just trained.
You can do this in the `set_model()` function in `learning/visuohaptic_learner.py`. 
Then, run:

```bash
python learning/robot_finetune.py
```

Be sure to specify the robot embodiment name of the data you want to train on. This codebase does not support cross-embodiment training, because the gripper embodiments are different and hence we featurize proprioception data from different robot embodiments, differently. 

## 📚 Citation
```bibtex
@inproceedings{thakkar2025clamp,
  title={CLAMP: Crowdsourcing a LArge-scale in-the-wild haptic dataset with an open-source device for Multimodal robot Perception},
  author={Thakkar Pranav N. and Sinha Shubhangi and Baijal Karan and Bian Yuhan (Anjelica) and Lackey Leah and Dodson Ben and Kong Heisen and Kwon Jueun and Li Amber and Hu Yifei and Rekoutis Alexios and Silver Tom and Bhattacharjee Tapomayukh},
  booktitle = {Conference on Robot Learning (CoRL)},
  year   = {2025}
}
```