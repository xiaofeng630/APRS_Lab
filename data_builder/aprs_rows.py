"""Preserve original APRS task IDs when reading filtered Parquet splits."""

ORIGINAL_ROW_INDEX = "original_row_index"


def indexed_rows(rows):
    """Yield original row indices and annotation payloads in source order."""
    previous = -1
    for position, row in enumerate(rows):
        if ORIGINAL_ROW_INDEX in row:
            row = row.copy()
            index = row.pop(ORIGINAL_ROW_INDEX)
        else:
            index = position
        if type(index) is not int or index <= previous:
            raise ValueError("APRS original row indices must be unique and in source order")
        previous = index
        yield index, row
