"""Inspect Omniglot model behavior, loss maps and intermediate outputs."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from modules.inspection import InspectionConfig, main as run_inspection

CONFIG = InspectionConfig(
    DATASET_NAME='Omniglot',
    CLASS_IDS=tuple(range(10)),  # Class IDs shown in generation and cyclic editing.
    SQUARE_SIZES=(14,28,64,128),  # Pixel resolutions used to inspect generalization.
    ASPECT_BASE_SIZE=28,  # Square-root pixel budget for aspect-ratio comparisons.
    SAMPLE_SCHEDULE='linear',  # linear: fixed progress; phi: geometric reduction of remaining mass.
    SAMPLE_NUM_STEPS=20,  # Maximum integration iterations per example.
    SAMPLE_STEP_SIZE=.05,  # Coefficient progress per linear step.
    SAMPLE_CFG_SCALE=4.,  # Multiplier of conditional-minus-null velocity.
    SHOW_VELOCITY_TRACES=True,  # Display intermediate pixels and conditional/null/guided velocities.
    SHOW_LOSS_CURVES=True,  # Display saved training and validation error histories.
    RUN_TRIANGLE_LOSS_EXPERIMENTS=True,  # Evaluate fixed-triplet velocity error across ABC.
    SHOW_SAMPLING_DENSITY=True,  # Visualize the current training sampler.
    SAMPLING_DENSITY_SAMPLES=10_000,  # Number of simulated draws in the density plot.
    TRIANGLE_LOSS_DIVISIONS=20,  # Number of subdivisions per side in the loss map.
    TRIANGLE_LOSS_BATCH_SIZE=8,  # Evaluation examples processed together during loss-map sweeps.
    TRIANGLE_LOSS_SPLIT_RGB=False,  # Display separate channel maps when enabled.
    SAVE_FIGURES=False,  # Export inspected figures and measurements when enabled.
)


def main():
    run_inspection(cfg=CONFIG)


if __name__ == '__main__':
    main()
