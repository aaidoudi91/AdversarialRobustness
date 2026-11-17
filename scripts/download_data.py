#!/usr/bin/env python3
"""Prepare CIFAR-10 once before submitting a compute job."""
import argparse
import os
from torchvision.datasets import CIFAR10
p=argparse.ArgumentParser();p.add_argument('--data-dir',default=os.environ.get('DATALAB_DATA','./data'));a=p.parse_args()
CIFAR10(a.data_dir,train=True,download=True)
