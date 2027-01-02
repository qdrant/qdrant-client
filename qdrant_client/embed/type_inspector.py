from typing import Any, Iterable, get_args

import numpy as np
from pydantic import BaseModel

from qdrant_client._pydantic_compat import model_fields_set
from qdrant_client.embed.common import INFERENCE_OBJECT_TYPES

from qdrant_client.embed.schema_parser import ModelSchemaParser
from qdrant_client.embed.utils import FieldPath

_INFERENCE_OBJECT_TYPES = get_args(INFERENCE_OBJECT_TYPES)

_NUMBER_TYPES = {int, float}
# the inspection finds nothing in numbers, and doesn't look into lists inside lists
_NUMBER_OR_LIST_TYPES = {int, float, list}


def _numbers_or_lists(values: list[Any]) -> bool:
    """Whether the values are all numbers or lists, like those of a vector or a multivector

    Comparing the set of their types is much cheaper than inspecting each of thousands of floats.
    """
    return set(map(type, values)) <= _NUMBER_OR_LIST_TYPES


class Inspector:
    """Inspector which tries to find at least one occurrence of an object requiring inference

    Inspector is stateful and accumulates parsed model schemes in its parser.

    Attributes:
        parser: ModelSchemaParser instance to inspect model json schemas
    """

    def __init__(self, parser: ModelSchemaParser | None = None) -> None:
        self.parser = ModelSchemaParser() if parser is None else parser

    def inspect(self, points: Iterable[Any] | BaseModel) -> bool:
        """Looks for at least one occurrence of an object requiring inference in the received models

        Args:
            points: models to inspect

        Returns:
            True if at least one object requiring inference is found, False otherwise
        """
        if isinstance(points, BaseModel):
            self.parser.parse_model(points.__class__)
            return self._inspect_model(points)

        if isinstance(points, (str, bytes, bytearray, memoryview)):
            return False

        if isinstance(points, dict):
            return any(self.inspect(value) for value in points.values())

        if isinstance(points, np.ndarray):
            if points.dtype != object:
                return False
            if points.ndim == 0:
                return self.inspect(points.item())

        if isinstance(points, (list, tuple)) and set(map(type, points)) <= _NUMBER_TYPES:
            return False

        if isinstance(points, Iterable):
            return any(self.inspect(point) for point in points)

        return False

    def _inspect_model(self, model: BaseModel, paths: list[FieldPath] | None = None) -> bool:
        if isinstance(model, _INFERENCE_OBJECT_TYPES):
            return True

        paths = (
            self.parser.path_cache.get(model.__class__.__name__, []) if paths is None else paths
        )

        for path in paths:
            type_found = self._inspect_inner_models(
                model, path.current, path.tail if path.tail else []
            )
            if type_found:
                return True
        return False

    def _inspect_inner_models(
        self, original_model: BaseModel, current_path: str, tail: list[FieldPath]
    ) -> bool:
        def inspect_recursive(member: BaseModel) -> bool:
            recursive_paths = []
            for field_name in model_fields_set(member):
                if field_name in self.parser.name_recursive_ref_mapping:
                    mapped_model_name = self.parser.name_recursive_ref_mapping[field_name]
                    recursive_paths.extend(self.parser.path_cache[mapped_model_name])

            if recursive_paths:
                found = self._inspect_model(member, recursive_paths)
                if found:
                    return True

            return False

        model = getattr(original_model, current_path, None)
        if model is None:
            return False

        if isinstance(model, _INFERENCE_OBJECT_TYPES):
            return True

        if isinstance(model, BaseModel):
            type_found = inspect_recursive(model)
            if type_found:
                return True

            for next_path in tail:
                type_found = self._inspect_inner_models(
                    model, next_path.current, next_path.tail if next_path.tail else []
                )
                if type_found:
                    return True
            return False

        elif isinstance(model, list):
            if _numbers_or_lists(model):
                return False

            for current_model in model:
                if isinstance(current_model, _INFERENCE_OBJECT_TYPES):
                    return True

                if not isinstance(current_model, BaseModel):
                    continue

                type_found = inspect_recursive(current_model)
                if type_found:
                    return True

            for next_path in tail:
                for current_model in model:
                    type_found = self._inspect_inner_models(
                        current_model, next_path.current, next_path.tail if next_path.tail else []
                    )
                    if type_found:
                        return True
            return False

        elif isinstance(model, dict):
            for key, values in model.items():
                values = [values] if not isinstance(values, list) else values
                if _numbers_or_lists(values):
                    continue

                for current_model in values:
                    if isinstance(current_model, _INFERENCE_OBJECT_TYPES):
                        return True

                    if not isinstance(current_model, BaseModel):
                        continue

                    found_type = inspect_recursive(current_model)
                    if found_type:
                        return True

                for next_path in tail:
                    for current_model in values:
                        found_type = self._inspect_inner_models(
                            current_model,
                            next_path.current,
                            next_path.tail if next_path.tail else [],
                        )
                        if found_type:
                            return True
        return False
