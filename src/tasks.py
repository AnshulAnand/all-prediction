"""Explicit ordered label contracts; never replace the historical binary constants."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    class_names: tuple[str, ...]

    @property
    def mapping(self):
        return {name: index for index, name in enumerate(self.class_names)}

    def target(self, value):
        if value is None:
            return None
        if isinstance(value, str):
            matches = {name.lower(): i for i, name in enumerate(self.class_names)}
            if value.lower() in matches:
                return matches[value.lower()]
        elif isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(self.class_names):
            return value
        raise ValueError(f"Target for {self.task_id} must be one of {self.class_names}")


BINARY = TaskSpec("binary_all", ("Benign", "ALL"))
SUBTYPE = TaskSpec("all_subtype", ("Early", "Pre", "Pro"))
FINAL = TaskSpec("hard_hierarchy", ("Benign", "Early", "Pre", "Pro"))
PREPROCESSING = {"image_size": 224, "rgb": True, "resize": "bilinear_antialias",
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
