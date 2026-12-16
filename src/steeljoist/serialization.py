import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from steeljoist import (
    Round,
    HotRolledDoubleAngle,
    HotRolledCrimpedAngle,
    ColdFormedAngle,
    ColdFormedDoubleAngle,
    ColdFormedChannel,
)


# Registry of supported classes
CLASS_REGISTRY = {
    cls.__name__: cls
    for cls in (
        Round,
        HotRolledDoubleAngle,
        HotRolledCrimpedAngle,
        ColdFormedAngle,
        ColdFormedDoubleAngle,
        ColdFormedChannel,
    )
}

TYPE_KEY = "__steeljoist_type__"


def serialize(obj):
    """Convert objects into JSON-compatible data."""

    # Custom steeljoist classes
    if type(obj).__name__ in CLASS_REGISTRY:
        cls = CLASS_REGISTRY[type(obj).__name__]

        if type(obj) is cls:
            return {
                TYPE_KEY: cls.__name__,
                "fields": {
                    f.name: serialize(getattr(obj, f.name))
                    for f in fields(obj)
                },
            }

    # Dictionaries
    if isinstance(obj, dict):
        return {
            key: serialize(value)
            for key, value in obj.items()
        }

    # Lists
    if isinstance(obj, list):
        return [serialize(item) for item in obj]

    # Tuples
    if isinstance(obj, tuple):
        return {
            TYPE_KEY: "tuple",
            "items": [serialize(item) for item in obj],
        }

    # NumPy arrays
    if isinstance(obj, np.ndarray):
        return {
            TYPE_KEY: "ndarray",
            "dtype": str(obj.dtype),
            "data": serialize(obj.tolist()),
        }

    # NumPy scalar values
    if isinstance(obj, np.generic):
        return serialize(obj.item())

    # Standard JSON types
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    raise TypeError(
        f"Unsupported type: {type(obj).__name__}"
    )


def deserialize(data):
    """Reconstruct objects from JSON-compatible data."""

    if isinstance(data, list):
        return [deserialize(item) for item in data]

    if isinstance(data, dict):
        if TYPE_KEY in data:
            type_name = data[TYPE_KEY]

            if type_name == "tuple":
                return tuple(
                    deserialize(item)
                    for item in data["items"]
                )

            if type_name == "ndarray":
                return np.array(
                    deserialize(data["data"]),
                    dtype=data["dtype"],
                )

            if type_name in CLASS_REGISTRY:
                cls = CLASS_REGISTRY[type_name]

                values = {
                    key: deserialize(value)
                    for key, value in data["fields"].items()
                }

                # Restore without rerunning __post_init__
                obj = object.__new__(cls)

                for key, value in values.items():
                    object.__setattr__(obj, key, value)

                return obj

            raise ValueError(
                f"Unknown serialized type: {type_name}"
            )

        return {
            key: deserialize(value)
            for key, value in data.items()
        }

    return data


def save_json(data, filename):
    """Save data to a JSON file."""
    with Path(filename).open("w", encoding="utf-8") as f:
        json.dump(
            serialize(data),
            f,
            indent=4,
            allow_nan=False,
        )


def load_json(filename):
    """Load data from a JSON file."""
    with Path(filename).open("r", encoding="utf-8") as f:
        return deserialize(json.load(f))
