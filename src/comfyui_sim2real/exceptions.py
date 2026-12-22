"""Errors the sim-to-real nodes raise on bad simulator data; each is a ValueError, as the node
contract states."""


class InvalidDepthRangeError(ValueError):
    """The near plane is not closer than the far plane."""


class SegmentationFormatError(ValueError):
    """A segmentation file or tensor is not a 16-bit PNG, a [1, H, W] tensor, or int32."""


class InstanceMappingError(ValueError):
    """id_to_class is not a valid instance-to-ADE20K map, or leaves instance ids unmapped."""
