#!/usr/bin/env bash
# Python with the libraries this project needs. Every tool runs through it: ./py tools/onion.py female_casual out.png
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=1
exec uv run -q --no-project --with libigl --with scikit-image --with fast-simplification --with numpy --with scipy --with opencv-python-headless --with trimesh --with networkx --with pygltflib --with pillow --with rtree python "$@"
