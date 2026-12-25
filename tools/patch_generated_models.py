"""Patch the generated REST models after code generation.

``Batch.ids`` and ``Batch.payloads`` are widened from ``List`` to
``Sequence`` (see https://github.com/qdrant/qdrant-client/issues/784).
``List[...]`` is invariant, so a ``list[int]`` cannot be passed where
``List[ExtendedPointId]`` is expected, even though every ``int`` is a
valid point id. ``Sequence[...]`` is covariant and accepts
``list[int]``, ``list[str]``, ``list[dict[str, Any]]``, etc.
"""

import os
import sys
import tempfile
from pathlib import Path

REPLACEMENTS = [
    (
        "from typing import Annotated, Any, Dict, List, Literal, Optional, Union",
        "from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence, Union",
    ),
    (
        "from qdrant_client._numpy_vectors import NumpyVectorsToLists",
        (
            "from qdrant_client._iterables import BatchIterableMixin, IterableToList\n"
            "from qdrant_client._numpy_vectors import NumpyVectorsToLists"
        ),
    ),
    (
        'ids: List["ExtendedPointId"] = Field(..., description="")',
        'ids: Annotated[Sequence["ExtendedPointId"], IterableToList] = Field(..., description="")',
    ),
    (
        'class Batch(BaseModel, extra="forbid"):',
        'class Batch(BatchIterableMixin, BaseModel, extra="forbid"):',
    ),
    (
        'payloads: Optional[List[Optional["Payload"]]] = Field(default=None, description="")',
        'payloads: Optional[Annotated[Sequence[Optional["Payload"]], IterableToList]] = Field(default=None, description="")',
    ),
]


def main() -> None:
    models_path = Path(sys.argv[1])
    content = models_path.read_text(encoding="utf-8")
    for old, new in REPLACEMENTS:
        if content.count(old) != 1:
            raise SystemExit(
                f"Expected exactly one occurrence of {old!r} in {models_path}"
            )
        content = content.replace(old, new)
    # Write via a temp file + rename so an interrupted run cannot leave the
    # installed models file truncated
    fd, tmp_name = tempfile.mkstemp(dir=models_path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(content)
        os.replace(tmp_name, models_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
