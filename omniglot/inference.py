"""Render final Omniglot character galleries, resolution comparisons and CFG grids."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from modules.gallery import GalleryConfig, run_gallery

CONFIG = GalleryConfig(
    DATASET_NAME='Omniglot',
    CLASS_IDS=tuple(range(10)),  # Conditioning IDs displayed as gallery columns.
    SIZES=(14,28,64,128,1024),  # Output pixel resolutions for the shared-noise comparison.
    CFG_SCALE=4.,  # Guidance multiplier used in resolution galleries.
    CFG_VALUES=(0.,1.,2.,4.,8.),  # Guidance multipliers displayed as CFG-grid rows.
    CFG_GRID_SIZE=28,  # Pixel resolution of the separate CFG comparison grid.
    SAMPLE_STEPS=20,  # Maximum integration iterations for each generated image.
    STEP_SIZE=.05,  # Coefficient progress per linear step.
    SCHEDULE='linear',  # linear: fixed progress; phi: geometric reduction of remaining mass.
    SEED=0,  # Local seed for the single source-noise field shared by all comparisons.
    PRECISION='auto',  # Select supported CUDA mixed precision or CPU FP32 automatically.
    SAVE_IMAGES=False,  # Export galleries and native-resolution individual images when enabled.
    SAVE_PROFILES=True,  # Save per-image stage/block timing and peak-VRAM measurements.
    SHOW_PROGRESS=True,  # Display one progress line with current resolution, class, CFG and integration step.
)


def main():
    run_gallery(CONFIG)


if __name__ == '__main__':
    main()
