#!/bin/bash

# PC-only!

set -e

DEFAULT_DIR="./data/ShapeNet"

mkdir -p "$DEFAULT_DIR"
cd "$DEFAULT_DIR"
echo "Downloading dataset to $DEFAULT_DIR..."
wget https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip
unzip dataset_small_v1.1.zip '*pointcloud.npz'
unzip dataset_small_v1.1.zip '*points.npz'
unzip dataset_small_v1.1.zip '*.lst'
rm dataset_small_v1.1.zip

echo "Done."