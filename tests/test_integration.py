"""Integration tests over depth frames in the isaac-simulator FrameExporter layout.

FrameExporter writes one float32-meters array per frame to ``depth/frame_NNNNNN.npy``.
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import torch

from comfyui_sim2real.service import LoadDepthNPY, SimDepthToControlNet

# The export directory, the written depth frame, and the depth it holds in meters.
type ExportedDepthFrame = tuple[Path, Path, npt.NDArray[np.float32]]


class TestExportedDepthPipeline:
    """Load exported .npy depth frames and normalize them for ControlNet."""

    @pytest.fixture
    def exported_depth_frame(self, tmp_path: Path) -> ExportedDepthFrame:
        """Write one depth frame where FrameExporter puts it: depth/frame_000001.npy."""
        # FrameExporter writes depth frames under <output_dir>/depth/
        depth_dir = tmp_path / "depth"
        depth_dir.mkdir()

        # Create realistic depth data (climbing scene simulation)
        # Depth ranges from 2m (close wall) to 8m (far objects)
        height = 1024
        width = 1024
        depth_data = np.random.uniform(2.0, 8.0, (height, width)).astype(np.float32)

        # Add some structure to simulate a realistic scene
        # Closer region (climbing wall)
        depth_data[300:700, 400:600] = np.random.uniform(2.0, 3.5, (400, 200))

        # float32 meters, one .npy per frame
        depth_path = depth_dir / "frame_000001.npy"
        np.save(depth_path, depth_data)

        return tmp_path, depth_path, depth_data

    def test_full_pipeline_with_exported_frame(
        self, exported_depth_frame: ExportedDepthFrame
    ) -> None:
        """Test complete pipeline: load an exported .npy frame → normalize for ControlNet."""
        _, depth_path, original_depth = exported_depth_frame

        # Step 1: Load depth using LoadDepthNPY (FrameExporter .npy output)
        loader = LoadDepthNPY()
        depth_tensor = loader.load(str(depth_path))[0]

        # Verify loaded data matches original
        assert depth_tensor.shape == (1, 1024, 1024, 1)
        assert depth_tensor.dtype == torch.float32
        np.testing.assert_array_almost_equal(
            depth_tensor[0, :, :, 0].numpy(), original_depth, decimal=5
        )

        # Step 2: Convert to ControlNet format
        # Use the node's default near/far clipping planes
        normalizer = SimDepthToControlNet()
        controlnet_depth = normalizer.convert(
            depth_tensor,
            near=0.1,  # SimDepthToControlNet default
            far=10.0,  # SimDepthToControlNet default
        )[0]

        # Verify output format
        assert controlnet_depth.shape == (1, 1024, 1024, 3)
        assert controlnet_depth.dtype == torch.float32

        # Verify value range [0, 1]
        assert controlnet_depth.min() >= 0.0
        assert controlnet_depth.max() <= 1.0

        # Verify RGB channels are identical (grayscale)
        assert torch.allclose(controlnet_depth[..., 0], controlnet_depth[..., 1])
        assert torch.allclose(controlnet_depth[..., 1], controlnet_depth[..., 2])

        # Verify inversion (closer objects should be brighter)
        # Climbing wall region (2-3.5m) should be brighter than far regions (5-8m)
        wall_region = controlnet_depth[0, 300:700, 400:600, 0]
        far_region = controlnet_depth[0, 0:200, 0:200, 0]

        assert wall_region.mean() > far_region.mean(), (
            "Closer objects (wall) should be brighter than far objects"
        )
