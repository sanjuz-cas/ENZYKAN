#!/bin/bash
# ============================================================
# Downloads the public CLEAN benchmark dataset used throughout
# this project (Yu T, Cui H, Li JC, et al. Enzyme function
# prediction using contrastive learning. Science. 2023;
# 379(6639):1358-1363).
#
# We do NOT redistribute the dataset in this repo -- run this
# script to fetch it directly from the original source.
# ============================================================

set -e
mkdir -p data/CLEAN
cd data/CLEAN

echo "Cloning CLEAN repository (public, MIT-licensed)..."
git clone --depth 1 https://github.com/tttianhao/CLEAN.git .

echo ""
echo "Dataset files are now at: data/CLEAN/app/data/"
echo "  split30.csv   -- used for all experiments in this paper (30% identity clustering)"
echo "  split50.csv, split70.csv, split100.csv -- larger, more redundant splits (not used here)"
echo ""
echo "Done."
