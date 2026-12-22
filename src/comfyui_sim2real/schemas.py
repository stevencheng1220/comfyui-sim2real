"""InstanceSegToADE20K's id_to_class widget as validated: a JSON object a workflow author writes,
instance id to ADE20K class id. The format is this package's own, so a wrong value is an error."""

import json
from collections import Counter
from typing import Annotated

from pydantic import Field, RootModel, field_validator

from comfyui_sim2real.constants import BACKGROUND_INSTANCE_ID, NUM_CLASSES

# Class 0 is the background, assigned to instance 0 automatically; true/false are not ids
Ade20kClassId = Annotated[int, Field(strict=True, ge=1, le=NUM_CLASSES)]

InstanceId = Annotated[int, Field(ge=BACKGROUND_INSTANCE_ID)]

type InstanceClassPair = tuple[InstanceId, Ade20kClassId]

# Strict, so a JSON array (a list) is not taken for a JSON object (a tuple of pairs)
InstanceClassPairs = Annotated[tuple[InstanceClassPair, ...], Field(strict=True)]


class InstanceClassMapping(RootModel[InstanceClassPairs]):
    """The widget's JSON object as (instance id, ADE20K class id) pairs, each instance once."""

    @field_validator("root", mode="before")
    @classmethod
    def _parse_json_text(cls, json_text: str) -> object:
        """Parse each JSON object to a tuple of pairs; a dict would drop repeated ids."""
        return json.loads(json_text, object_pairs_hook=tuple)

    @field_validator("root")
    @classmethod
    def _each_instance_is_mapped_once(
        cls, pairs: tuple[InstanceClassPair, ...]
    ) -> tuple[InstanceClassPair, ...]:
        id_counts = Counter(instance_id for instance_id, _ in pairs)

        if BACKGROUND_INSTANCE_ID in id_counts:
            raise ValueError(
                "Instance ID 0 cannot be mapped - it is always background. "
                "Remove '0' from id_to_class."
            )

        repeated_ids = [instance_id for instance_id, count in id_counts.items() if count > 1]
        if repeated_ids:
            raise ValueError(f"Instance IDs mapped more than once: {repeated_ids}.")

        return pairs
