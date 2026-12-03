"""InstanceSegToADE20K's id_to_class widget as validated: a JSON object a workflow author writes,
instance id to ADE20K class id. The format is this package's own, so a wrong value is an error."""

from typing import Annotated

from pydantic import Field, RootModel, field_validator

from comfyui_sim2real.constants import BACKGROUND_INSTANCE_ID, NUM_CLASSES

# Class 0 is the background, assigned to instance 0 automatically; true/false are not ids
Ade20kClassId = Annotated[int, Field(strict=True, ge=1, le=NUM_CLASSES)]


class InstanceClassMapping(RootModel[dict[int, Ade20kClassId]]):
    """Instance id (a JSON object key, parsed as an integer) to ADE20K class id."""

    @field_validator("root")
    @classmethod
    def _background_is_not_mapped(cls, mapping: dict[int, int]) -> dict[int, int]:
        if BACKGROUND_INSTANCE_ID in mapping:
            raise ValueError(
                "Instance ID 0 cannot be mapped - it is always background. "
                "Remove '0' from id_to_class."
            )

        return mapping
