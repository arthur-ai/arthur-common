"""
Span normalization service using OpenInference semantic conventions.

This service handles the transformation and normalization of span data
from various formats (OTEL, flat dict) into a standardized nested structure
based on OpenInference semantic conventions.
"""

import copy
import json
import logging
from typing import Any, cast

from arthur_common.tools.span_semantic_conventions import SpanSemanticConventions
from arthur_common.tools.trace_utils import value_dict_to_value

logger = logging.getLogger(__name__)


class _AttributeTree(dict[str, Any]):
    """A dict built from dotted attribute keys, as opposed to an attribute value."""


class SpanNormalizationService:
    """
    Service for normalizing span data using OpenInference semantic conventions.

    This service:
    - Converts OTEL format to nested dict structure
    - Deserializes JSON fields deterministically based on semantic conventions
    - Handles nested message structures
    - Validates span versions
    """

    def __init__(self) -> None:
        self.conventions = SpanSemanticConventions()

    def normalize_span_to_nested_dict(self, span: dict[str, Any]) -> dict[str, Any]:
        """
        Normalize span data to nested dictionary structure with selective JSON deserialization.

        This function performs the following transformations:
        1. Converts OTEL format (list of key-value pairs) to flat dict
        2. Deserializes JSON fields based on semantic conventions
        3. Handles nested message.contents with special message_content nesting
        4. Unflattens dotted attribute keys to a nested structure
        5. Converts numeric keys of that structure to lists

        Args:
            span: Raw span dictionary (may have OTEL format attributes)

        Returns:
            Normalized span with nested dictionary structure
        """
        result = copy.deepcopy(span)
        raw_attrs = result.get("attributes", {})

        # Convert OTEL format to flat dict first
        decoded_keys: set[str] = set()
        if isinstance(raw_attrs, list):
            attrs = self._convert_otel_to_flat_dict(raw_attrs)
            # Values of JSON attributes were decoded in that conversion
            decoded_keys = {
                key
                for key in attrs
                if self.conventions.get_expected_type(key) == "json"
            }
        else:
            attrs = raw_attrs

        # Deserialize JSON fields based on semantic conventions
        attrs = self._deserialize_json_attributes(attrs, decoded_keys)

        # Handle message.contents with special nesting for message_content
        attrs = self._handle_message_contents(attrs)

        # Unflatten the dotted attribute keys to nested dicts. Only the keys are
        # split: values, such as deserialized JSON payloads, are kept as they are.
        result["attributes"] = self._unflatten_attributes(attrs)
        nested = result

        # Deserialize any remaining JSON strings in nested structures (e.g., tool_call arguments)
        try:
            nested = self._deserialize_nested_json_fields(nested)
        except Exception as e:
            logger.error(f"Error deserializing nested JSON fields: {e}", exc_info=True)

        nested["attributes"] = self._convert_numeric_keys_to_lists(
            nested["attributes"],
        )
        return nested

    def _convert_otel_to_flat_dict(
        self,
        raw_attrs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Convert OpenTelemetry format attributes to flat dict with type-aware conversion.

        Single-pass extraction that:
        - Extracts values from OTEL format (stringValue, intValue, etc.)
        - Applies semantic type coercion based on OpenInference conventions
        - Deserializes JSON for known JSON attributes
        - Ensures type correctness per the spec

        Args:
            raw_attrs: List of attribute objects with 'key' and 'value' fields

        Returns:
            Flat dictionary of attributes with spec-compliant types
        """
        attrs = {}

        for attr in raw_attrs:
            key = attr.get("key")
            value_dict = attr.get("value", {})
            if not key:
                continue

            # Get expected type from semantic conventions
            expected_type = self.conventions.get_expected_type(key)

            # Single-pass: extract from OTEL and apply semantic coercion
            attrs[key] = self._extract_and_convert_from_otel(
                value_dict,
                expected_type,
                key,
            )

        return attrs

    def _extract_and_convert_from_otel(
        self,
        value_dict: dict[str, Any],
        expected_type: str,
        key: str,
    ) -> bool | str | int | float | dict[str, Any] | list[Any]:
        """
        Extract value from OTEL format and convert to expected type in single pass.

        Args:
            value_dict: OTEL value dictionary (e.g., {"stringValue": "123"})
            expected_type: Expected type from semantic conventions
            key: Attribute key (for logging)

        Returns:
            Properly typed value
        """
        # Extract based on OTEL format
        if "stringValue" in value_dict:
            raw = value_dict["stringValue"]
            return self._convert_string_to_type(raw, expected_type, key)

        elif "intValue" in value_dict:
            raw = int(value_dict["intValue"])
            return self._convert_int_to_type(raw, expected_type, key)

        elif "doubleValue" in value_dict:
            raw = float(value_dict["doubleValue"])
            return self._convert_float_to_type(raw, expected_type, key)

        elif "boolValue" in value_dict:
            raw = bool(value_dict["boolValue"])
            return self._convert_bool_to_type(raw, expected_type, key)

        elif "arrayValue" in value_dict or "kvlistValue" in value_dict:
            # Arrays and key-value lists - decode their elements
            return cast(
                list[Any] | dict[str, Any],
                self._decode_otel_value(value_dict),
            )

        else:
            # Fallback to generic extraction
            return value_dict_to_value(value_dict)

    def _decode_otel_value(self, value: Any) -> Any:
        """
        Decode an OTEL AnyValue, including arrays and key-value lists, recursively.

        In OTEL JSON an array is {"arrayValue": {"values": [AnyValue, ...]}} and a
        key-value list is {"kvlistValue": {"values": [{"key", "value"}, ...]}}, each
        value itself an AnyValue.
        An array given as a plain list is kept as a list.

        Args:
            value: OTEL value dictionary, or an already plain value

        Returns:
            Plain Python value
        """
        if not isinstance(value, dict):
            return value
        if "arrayValue" in value:
            array = value["arrayValue"]
            if isinstance(array, dict):
                array = array.get("values", [])
            if isinstance(array, list):
                return [self._decode_otel_value(item) for item in array]
            return array
        if "kvlistValue" in value:
            kvlist = value["kvlistValue"]
            if isinstance(kvlist, dict) and isinstance(kvlist.get("values"), list):
                return {
                    item.get("key"): self._decode_otel_value(item.get("value"))
                    for item in kvlist["values"]
                    if isinstance(item, dict)
                }
            return kvlist
        return value_dict_to_value(value)

    def _convert_string_to_type(
        self,
        value: str,
        expected_type: str,
        key: str,
    ) -> bool | str | int | float | dict[str, Any]:
        """Convert string value to expected type based on semantic conventions."""
        if expected_type == "json":
            try:
                return cast(dict[str, Any], json.loads(value))
            except (json.JSONDecodeError, TypeError):
                logger.debug(f"Failed to parse JSON for '{key}': {value[:100]}")
                return value

        elif expected_type == "int":
            try:
                return int(value)
            except (ValueError, TypeError):
                logger.debug(f"Failed to convert to int for '{key}': {value}")
                return value

        elif expected_type == "float":
            try:
                return float(value)
            except (ValueError, TypeError):
                logger.debug(f"Failed to convert to float for '{key}': {value}")
                return value

        elif expected_type == "bool":
            return value.lower() in ("true", "1", "yes")

        # String or unknown - return as-is
        return value

    def _convert_int_to_type(
        self,
        value: int,
        expected_type: str,
        key: str,
    ) -> bool | str | int | float:
        """Convert int value to expected type."""
        if expected_type == "float":
            return float(value)
        elif expected_type == "bool":
            return bool(value)
        elif expected_type == "string":
            return str(value)
        # Int or unknown - return as-is
        return value

    def _convert_float_to_type(
        self,
        value: float,
        expected_type: str,
        key: str,
    ) -> bool | str | int | float:
        """Convert float value to expected type."""
        if expected_type == "int":
            return int(value)
        elif expected_type == "string":
            return str(value)
        # Float or unknown - return as-is
        return value

    def _convert_bool_to_type(
        self,
        value: bool,
        expected_type: str,
        key: str,
    ) -> bool | str | int:
        """Convert bool value to expected type."""
        if expected_type == "string":
            return str(value)
        elif expected_type == "int":
            return int(value)
        # Bool or unknown - return as-is
        return value

    def _deserialize_json_attributes(
        self,
        attrs: dict[str, Any],
        decoded_keys: set[str] | None = None,
    ) -> dict[str, Any]:
        """
        Deserialize JSON attributes based on semantic conventions.

        This handles:
        - Non-OTEL format attributes (already flat dict, not from OTEL conversion)
        - Mime type-based JSON detection (input.value with application/json mime_type)

        Note: OTEL format attributes are already type-converted in _convert_otel_to_flat_dict

        Args:
            attrs: Flat dictionary of attributes
            decoded_keys: Keys whose values were already decoded, kept as they are

        Returns:
            Dictionary with JSON fields deserialized
        """
        result = {}

        for key, value in attrs.items():
            if decoded_keys and key in decoded_keys:
                result[key] = value
                continue

            # Check if this should be JSON based on semantic conventions
            mime_type_key = key.replace(".value", ".mime_type")
            mime_type = attrs.get(mime_type_key)

            should_deserialize = self.conventions.should_deserialize_as_json(
                key,
                mime_type,
            )

            if should_deserialize and isinstance(value, str):
                try:
                    result[key] = json.loads(value)
                except (json.JSONDecodeError, TypeError):
                    result[key] = value
            else:
                result[key] = value

        return result

    def _handle_message_contents(self, attrs: dict[str, Any]) -> dict[str, Any]:
        """
        Handle message.contents with special nesting for message_content.

        This handles the special case where message.contents needs to be
        transformed into a nested structure with message_content objects.

        Args:
            attrs: Dictionary of attributes

        Returns:
            Dictionary with message.contents properly nested
        """
        result = attrs.copy()

        for k in list(result.keys()):
            if k.endswith("message.contents") and isinstance(result[k], str):
                try:
                    contents_list = json.loads(result[k])
                    nested_list = []
                    for item in contents_list:
                        new_item = {}
                        msg_content = {}
                        for ik, iv in item.items():
                            if ik.startswith("message_content."):
                                subkey = ik.split(".", 1)[1]
                                msg_content[subkey] = iv
                            else:
                                new_item[ik] = iv
                        if msg_content:
                            new_item["message_content"] = msg_content
                        nested_list.append(new_item)
                    result[k] = nested_list
                except (json.JSONDecodeError, TypeError):
                    pass

        return result

    def _unflatten_attributes(self, attrs: dict[str, Any]) -> _AttributeTree:
        """
        Nest dotted attribute keys: "llm.model_name" becomes {"llm": {"model_name": ...}}.

        A later key replaces an earlier value at the same path, as before.

        Args:
            attrs: Flat dictionary of attributes

        Returns:
            Nested attribute tree; attribute values are not changed
        """
        tree = _AttributeTree()
        for key, value in attrs.items():
            *path, leaf = key.split(".")
            node = tree
            for part in path:
                child = node.get(part)
                if not isinstance(child, _AttributeTree):
                    child = node[part] = _AttributeTree()
                node = child
            node[leaf] = value
        return tree

    def _convert_numeric_keys_to_lists(self, d: Any) -> Any:
        """
        Recursively convert indexed attribute containers (numeric keys) to lists.

        Only dicts built from dotted attribute keys are converted; attribute values
        such as deserialized JSON payloads are kept as they are.

        Args:
            d: Attribute tree or attribute value to process

        Returns:
            Converted data structure with numeric-keyed containers converted to lists
        """
        if not isinstance(d, _AttributeTree):
            return d
        if d and all(k.isdigit() for k in d.keys()):
            # Sort by numeric value and convert to list
            return [
                self._convert_numeric_keys_to_lists(d[k])
                for k in sorted(d.keys(), key=int)
            ]
        return {k: self._convert_numeric_keys_to_lists(v) for k, v in d.items()}

    def _deserialize_nested_json_fields(self, obj: Any) -> Any:
        """
        Recursively deserialize JSON strings in nested structures.

        Specifically handles fields that should be JSON based on semantic conventions:
        - tool_call.function.arguments
        - Any field named 'arguments' within function contexts
        - Any field in the conventions JSON list found at any nesting level

        Args:
            obj: Nested dictionary or list structure

        Returns:
            Structure with JSON strings deserialized
        """
        if isinstance(obj, dict):
            result: dict[str, Any] = (
                _AttributeTree() if isinstance(obj, _AttributeTree) else {}
            )
            for key, value in obj.items():
                if isinstance(obj, _AttributeTree) and not isinstance(
                    value,
                    _AttributeTree,
                ):
                    # An attribute value is kept as it is: its key was already
                    # checked against the conventions, and a payload decoded
                    # then, a string included, is not decoded again
                    result[key] = value
                # Check if this key should be deserialized based on conventions
                elif self.conventions.should_deserialize_as_json(key) and isinstance(
                    value,
                    str,
                ):
                    try:
                        # A decoded payload is kept as it is
                        result[key] = json.loads(value)
                    except (json.JSONDecodeError, TypeError):
                        result[key] = value
                else:
                    result[key] = self._deserialize_nested_json_fields(value)
            return result
        elif isinstance(obj, list):
            return [self._deserialize_nested_json_fields(item) for item in obj]
        else:
            return obj
