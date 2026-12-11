"""Train RIPPLE on Omniglot; execution begins only when run directly."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from modules.training import TrainingConfig, main as run_training

CONFIG = TrainingConfig(
    DATASET_NAME='Omniglot',
    RESUME_TRAINING=True,  # Continue from the latest checkpoint in this run folder.
    IMAGE_SIZE=105,  # Spatial training resolution in pixels.
    D_CHANNELS=512,  # Feature-vector width used throughout the model.
    TOKEN_COUNT=10,  # Active conditioning workspace size, including padding.
    BLOCK_COUNT=6,  # Independently learned four-stage blocks.
    PROCESSOR_REPEATS=1,  # Whole-stack executions per model call.
    BATCH_SIZE=16,  # Images per optimizer update.
    LR=1e-4,  # AdamW learning rate.
    LOCAL_FEATURES=True,  # Feed 12 RGB and neighborhood features to the encoder and velocity MLP.
    GRADIENT_LOSS_WEIGHT=1.0,  # Match horizontal and vertical velocity differences.
    SAMPLE_SCHEDULE='linear',  # linear: fixed progress; phi: geometric reduction of remaining mass.
    SAMPLE_STEPS=20,  # Integration iterations in epoch previews.
    SAMPLE_STEP_SIZE=.05,  # Coefficient progress per linear integration step.
    CFG_SCALE=4.,  # Conditional-minus-null velocity multiplier for previews.
    PLOT_EVERY=1000,  # Optimizer-step interval for loss plots.
    TRIANGLE_LOSS_EVERY=1000,  # Optimizer-step interval for loss maps; zero disables them.
)


def main(argv=None):
    run_training(argv, cfg=CONFIG)


if __name__ == '__main__':
    main()
