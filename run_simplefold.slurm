#!/bin/bash
#SBATCH --job-name=simplefold
#SBATCH --output=/data/scratch-oc40/shaurya10/simplefold/logs/simplefold_%j.out
#SBATCH --error=/data/scratch-oc40/shaurya10/simplefold/logs/simplefold_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1

# Load required modules
module load conda
module load cuda/11.8

# Set up environment
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="/data/scratch-oc40/shaurya10/simplefold/ml-simplefold/src:$PYTHONPATH"

# Change to the working directory
cd /data/scratch-oc40/shaurya10/simplefold/ml-simplefold

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate simplefold

# Create logs directory if it doesn't exist
mkdir -p /data/scratch-oc40/shaurya10/simplefold/logs

# Run the SimpleFold prediction script
echo "Starting SimpleFold prediction..."
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $CUDA_VISIBLE_DEVICES"

# Run the Python script
python run_simplefold_prediction.py

echo "SimpleFold prediction completed!"
