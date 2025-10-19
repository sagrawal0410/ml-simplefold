# SimpleFold Setup and Execution on Slurm-Login Cluster

This guide will help you set up and run SimpleFold protein structure prediction on the slurm-login cluster.

## Quick Start

1. **Set up the environment:**
   ```bash
   # On slurm-login cluster
   cd /afs/csail.mit.edu/u/s/shaurya10/ml-simplefold
   chmod +x setup_environment.sh
   ./setup_environment.sh
   ```

2. **Submit the job:**
   ```bash
   cd /data/scratch-oc40/shaurya10/simplefold/ml-simplefold
   sbatch run_simplefold.slurm
   ```

3. **Monitor the job:**
   ```bash
   squeue -u $USER
   tail -f /data/scratch-oc40/shaurya10/simplefold/logs/simplefold_*.out
   ```

## Detailed Setup Instructions

### 1. Environment Setup

The `setup_environment.sh` script will:
- Create the target directory in `/data/scratch-oc40/shaurya10/simplefold/`
- Copy the repository to scratch space
- Create a conda environment with Python 3.10
- Install all required dependencies
- Set up the SimpleFold package in editable mode

### 2. Job Configuration

The SLURM job is configured with:
- **Partition:** gpu
- **GPU:** 1 GPU
- **Memory:** 32GB
- **Time limit:** 2 hours
- **CPUs:** 4 cores

### 3. Available Models

You can choose from different model sizes:
- `simplefold_100M` - 100M parameters (fastest)
- `simplefold_360M` - 360M parameters
- `simplefold_700M` - 700M parameters
- `simplefold_1.1B` - 1.1B parameters
- `simplefold_1.6B` - 1.6B parameters
- `simplefold_3B` - 3B parameters (most accurate, slowest)

### 4. Backend Options

- **PyTorch:** Better compatibility, works on most systems
- **MLX:** Optimized for Apple Silicon (if available)

### 5. Example Sequences

The script includes several example protein sequences:
- `7ftv_A` - 351 amino acids
- `8cny_A` - 150 amino acids
- `8g8r_A` - 400 amino acids
- `8i85_A` - 200 amino acids

## Customizing the Prediction

To modify the prediction parameters, edit `run_simplefold_prediction.py`:

```python
# Model configuration
simplefold_model = "simplefold_3B"  # Change model size
backend = "torch"  # Change backend
num_steps = 500  # Number of inference steps
tau = 0.05  # Stochasticity scale
nsample_per_protein = 1  # Number of samples per protein
```

## Output Files

The prediction will generate:
- PDB files with predicted structures
- Confidence scores (pLDDT) if enabled
- Log files in `/data/scratch-oc40/shaurya10/simplefold/logs/`

## Troubleshooting

### Common Issues

1. **CUDA out of memory:**
   - Reduce model size (e.g., use `simplefold_1.6B` instead of `simplefold_3B`)
   - Reduce `num_steps` parameter

2. **Environment issues:**
   - Make sure conda environment is activated
   - Check that all dependencies are installed

3. **Permission issues:**
   - Ensure you have write access to `/data/scratch-oc40/shaurya10/`

### Checking Job Status

```bash
# Check job queue
squeue -u $USER

# Check job details
scontrol show job <job_id>

# View output logs
tail -f /data/scratch-oc40/shaurya10/simplefold/logs/simplefold_*.out
```

### Manual Execution

If you prefer to run interactively:

```bash
# Request an interactive session
srun --partition=gpu --gres=gpu:1 --mem=32G --cpus-per-task=4 --time=02:00:00 --pty bash

# Load modules and activate environment
module load conda
module load cuda/11.8
cd /data/scratch-oc40/shaurya10/simplefold/ml-simplefold
source $(conda info --base)/etc/profile.d/conda.sh
conda activate simplefold

# Run the prediction
python run_simplefold_prediction.py
```

## File Structure

```
/data/scratch-oc40/shaurya10/simplefold/
├── ml-simplefold/           # Main repository
│   ├── src/simplefold/      # Source code
│   ├── configs/             # Configuration files
│   ├── artifacts/           # Model checkpoints
│   ├── assets/              # Example structures
│   ├── run_simplefold_prediction.py  # Main script
│   └── run_simplefold.slurm # SLURM batch script
└── logs/                    # Job output logs
```

## Performance Notes

- **3B model:** ~2-5 minutes for 350 amino acids on GPU
- **1.6B model:** ~1-3 minutes for 350 amino acids on GPU
- **100M model:** ~30 seconds for 350 amino acids on GPU

Memory usage scales with protein length and model size.
