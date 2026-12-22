"""Custom nodes for sim-to-real conditioning.

Nodes:
    LoadDepthNPY: Load metric depth from NumPy files
    LoadSegmentationPNG: Load 16-bit PNG instance segmentation maps
    InstanceSegToADE20K: Convert instance segmentation to ADE20K format
    SimDepthToControlNet: Normalize depth for ControlNet conditioning
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from pydantic import ValidationError

from comfyui_sim2real.constants import (
    ADE20K_PALETTE,
    BACKGROUND_CLASS_ID,
    BACKGROUND_INSTANCE_ID,
    NUM_CLASSES,
    RGB_CHANNEL_COUNT,
    SEGMENTATION_DIMENSION_COUNT,
)
from comfyui_sim2real.exceptions import (
    InstanceMappingError,
    InvalidDepthRangeError,
    SegmentationFormatError,
)
from comfyui_sim2real.models import InputTypes
from comfyui_sim2real.schemas import InstanceClassMapping


def hash_file_content(file_path: str) -> str:
    """Return the file's SHA-256 hex digest.

    A loader's IS_CHANGED returns it, so ComfyUI reloads a file rewritten at the same path.
    """
    with Path(file_path).open("rb") as opened_file:
        content_hash = hashlib.file_digest(opened_file, "sha256")

    return content_hash.hexdigest()


class LoadDepthNPY:
    """Load metric depth map from NumPy binary file.

    Input: Path to .npy file containing float32 depth in meters
    Output: ComfyUI IMAGE tensor [1, H, W, 1]
    """

    @classmethod
    def INPUT_TYPES(cls) -> InputTypes:
        return {
            "required": {
                "file_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Path to .npy depth file (float32 meters)",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("depth",)
    FUNCTION = "load"
    CATEGORY = "sim2real"
    DESCRIPTION = "Load metric depth map from NumPy .npy file"

    @classmethod
    def IS_CHANGED(cls, file_path: str) -> str:
        return hash_file_content(file_path)

    def load(self, file_path: str) -> tuple[torch.Tensor]:
        """Load depth from NPY file.

        Args:
            file_path: Path to .npy file containing float32 depth array.

        Returns:
            Tuple containing depth tensor [1, H, W, 1] in meters.
        """
        depth = np.load(file_path)

        if depth.dtype != np.float32:
            depth = depth.astype(np.float32)

        depth_tensor = torch.from_numpy(depth).unsqueeze(0).unsqueeze(-1)

        return (depth_tensor,)


class SimDepthToControlNet:
    """Convert simulator metric depth to ControlNet-compatible format.

    Input: Metric depth map in meters (from LoadDepthNPY)
    Output: Normalized depth map for ControlNet (white=near, black=far)

    Algorithm:
        1. Clip depth values to [near, far] range
        2. Normalize to [0, 1]: (depth - near) / (far - near)
        3. Invert for MiDaS convention: 1.0 - normalized
        4. Expand single channel to RGB (ControlNet expects 3 channels)
    """

    @classmethod
    def INPUT_TYPES(cls) -> InputTypes:
        return {
            "required": {
                "depth": ("IMAGE",),
                "near": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.1,
                        "tooltip": (
                            "Near clipping distance in meters. "
                            "Depths closer than this become white."
                        ),
                    },
                ),
                "far": (
                    "FLOAT",
                    {
                        "default": 10.0,
                        "min": 0.1,
                        "max": 1000.0,
                        "step": 0.1,
                        "tooltip": (
                            "Far clipping distance in meters. Depths beyond this become black."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("depth_controlnet",)
    FUNCTION = "convert"
    CATEGORY = "sim2real"
    DESCRIPTION = (
        "Converts metric depth (meters) to ControlNet depth format (white=near, black=far)"
    )

    def convert(
        self,
        depth: torch.Tensor,
        near: float,
        far: float,
    ) -> tuple[torch.Tensor]:
        """Convert metric depth to ControlNet format.

        Args:
            depth: Input depth tensor [B, H, W, C] in meters.
                   C can be 1 (single channel) or 3 (RGB where R=G=B).
            near: Near clipping distance in meters.
            far: Far clipping distance in meters.

        Returns:
            Tuple containing normalized depth tensor [B, H, W, 3] in range [0, 1].
        """
        if near >= far:
            raise InvalidDepthRangeError(f"near ({near}) must be less than far ({far})")

        # Handle both single-channel and RGB depth inputs
        if depth.shape[-1] == RGB_CHANNEL_COUNT:
            # Take first channel if RGB (assume R=G=B for depth)
            depth = depth[..., 0:1]

        depth_clipped = torch.clamp(depth, min=near, max=far)
        depth_normalized = (depth_clipped - near) / (far - near)

        # Invert for MiDaS convention (white = near, black = far)
        depth_inverted = 1.0 - depth_normalized

        # Expand to RGB (ControlNet expects 3 channels)
        depth_rgb = depth_inverted.expand(-1, -1, -1, RGB_CHANNEL_COUNT)

        return (depth_rgb,)


class LoadSegmentationPNG:
    """Load 16-bit PNG instance segmentation map.

    Input: Path to 16-bit grayscale PNG file containing instance IDs
    Output: SEGMENTATION tensor [1, H, W] with int32 instance IDs

    Instance ID Conventions:
        - ID 0: Background/unlabeled pixels
        - ID 1+: Unique object instances

    Note: This node validates that the input is a 16-bit PNG. Standard
    8-bit images will be rejected to prevent silent data loss.
    """

    @classmethod
    def INPUT_TYPES(cls) -> InputTypes:
        return {
            "required": {
                "file_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Path to 16-bit PNG segmentation file (instance IDs)",
                    },
                ),
            }
        }

    RETURN_TYPES = ("SEGMENTATION",)
    RETURN_NAMES = ("segmentation",)
    FUNCTION = "load"
    CATEGORY = "sim2real"
    DESCRIPTION = "Load 16-bit PNG instance segmentation preserving instance IDs"

    @classmethod
    def IS_CHANGED(cls, file_path: str) -> str:
        return hash_file_content(file_path)

    def load(self, file_path: str) -> tuple[torch.Tensor]:
        """Load segmentation from 16-bit PNG file.

        Args:
            file_path: Path to 16-bit grayscale PNG file.

        Returns:
            Tuple containing segmentation tensor [1, H, W] as int32.

        Raises:
            FileNotFoundError: If file does not exist.
            ValueError: If file is not a valid 16-bit PNG.
        """
        from PIL import Image

        path = Path(file_path)

        if path.suffix.lower() != ".png":
            raise SegmentationFormatError(f"Expected PNG file, got: {path.suffix}")

        segmentation_image = Image.open(path)

        if segmentation_image.mode != "I;16":
            raise SegmentationFormatError(
                "Expected 16-bit grayscale PNG (mode I;16), "
                f"got mode: {segmentation_image.mode}. "
                f"8-bit images cannot preserve instance IDs."
            )

        # Convert to numpy array (PIL returns uint16 for I;16 mode)
        seg_array = np.array(segmentation_image)

        # Convert to int32 to preserve full range and match downstream expectations
        seg_int32 = seg_array.astype(np.int32)

        # Create torch tensor with batch dimension [1, H, W]
        segmentation_tensor = torch.from_numpy(seg_int32).unsqueeze(0)

        return (segmentation_tensor,)


class InstanceSegToADE20K:
    """Convert instance segmentation to ADE20K semantic segmentation format.

    Input: Instance segmentation tensor from LoadSegmentationPNG
    Output: RGB image with ADE20K palette colors for ControlNet conditioning

    The id_to_class parameter maps instance IDs to ADE20K class IDs:
        - Keys: Instance IDs as strings (e.g., "1", "2", "3")
        - Values: ADE20K class IDs (1-150, see ADE20K_CLASS_NAMES in constants.py)

    Special handling:
        - Instance ID 0 always maps to ADE20K class 0 (background, black)
        - Unmapped instance IDs raise ValueError (strict validation)

    Example id_to_class JSON for climbing scene:
        {"1": 1, "2": 35, "3": 35, "4": 13}
        Maps: wall=1, holds=35 (rock/stone), person=13
    """

    @classmethod
    def INPUT_TYPES(cls) -> InputTypes:
        return {
            "required": {
                "segmentation": ("SEGMENTATION",),
                "id_to_class": (
                    "STRING",
                    {
                        "default": "{}",
                        "multiline": True,
                        "tooltip": (
                            "JSON mapping of instance IDs to ADE20K class IDs. "
                            'Example: {"1": 1, "2": 35, "3": 13}'
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("segmentation_ade20k",)
    FUNCTION = "convert"
    CATEGORY = "sim2real"
    DESCRIPTION = "Convert instance segmentation to ADE20K color format for ControlNet"

    def convert(
        self,
        segmentation: torch.Tensor,
        id_to_class: str,
    ) -> tuple[torch.Tensor]:
        """Convert instance segmentation to ADE20K RGB format.

        Args:
            segmentation: Instance segmentation tensor [1, H, W] as int32.
            id_to_class: JSON string mapping instance IDs to ADE20K class IDs.

        Returns:
            Tuple containing RGB tensor [1, H, W, 3] as float32 in [0, 1].

        Raises:
            ValueError: If tensor invalid, JSON invalid, class IDs out of range, or unmapped IDs.
        """
        # Validate input tensor shape and dtype
        if segmentation.dim() != SEGMENTATION_DIMENSION_COUNT:
            raise SegmentationFormatError(
                f"Expected segmentation tensor with 3 dimensions [1, H, W], "
                f"got {segmentation.dim()}D tensor with shape {list(segmentation.shape)}"
            )
        if segmentation.shape[0] != 1:
            raise SegmentationFormatError(f"Expected batch size 1, got {segmentation.shape[0]}")
        if segmentation.dtype != torch.int32:
            raise SegmentationFormatError(
                f"Expected int32 segmentation tensor, got {segmentation.dtype}"
            )

        try:
            class_mapping = InstanceClassMapping.model_validate(id_to_class)
        except ValidationError as error:
            raise InstanceMappingError(
                "id_to_class must be a JSON object of integer instance IDs to ADE20K class IDs "
                f"in range [1, {NUM_CLASSES}]: {error}"
            ) from error

        mapping = dict(class_mapping.root)
        mapping[BACKGROUND_INSTANCE_ID] = BACKGROUND_CLASS_ID

        # Get unique instance IDs in the segmentation
        seg_np = segmentation.numpy()
        unique_ids = set(np.unique(seg_np).tolist())

        # Check for unmapped instance IDs (strict validation)
        unmapped_ids = unique_ids - set(mapping.keys())
        if unmapped_ids:
            unmapped_list = sorted(unmapped_ids)
            raise InstanceMappingError(
                f"Unmapped instance IDs found in segmentation: {unmapped_list}. "
                f"Add these to id_to_class or verify your segmentation data."
            )

        # Build lookup table for vectorized conversion
        # Find max instance ID to size the lookup table
        max_instance_id = max(unique_ids)
        lookup_table_shape = (max_instance_id + 1, RGB_CHANNEL_COUNT)
        lookup_table = np.zeros(lookup_table_shape, dtype=np.uint8)

        for instance_id, class_id in mapping.items():
            if instance_id <= max_instance_id:
                lookup_table[instance_id] = ADE20K_PALETTE[class_id]

        # Apply lookup table to segmentation
        # seg_np shape: [1, H, W] -> need to index with [H, W] values
        seg_2d = seg_np[0]  # [H, W]
        rgb_uint8 = lookup_table[seg_2d]  # [H, W, 3]

        # Convert to float32 [0, 1] and add batch dimension
        rgb_float = rgb_uint8.astype(np.float32) / 255.0
        rgb_tensor = torch.from_numpy(rgb_float).unsqueeze(0)  # [1, H, W, 3]

        return (rgb_tensor,)
