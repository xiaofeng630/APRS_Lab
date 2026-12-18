"""Original task identity survives a size-filtered APRS split."""

import unittest

from data_builder.aprs_rows import indexed_rows


class APRSRowIndexTests(unittest.TestCase):
    def test_original_and_filtered_rows(self):
        raw = [{"Filename": name} for name in ("a.jpg", "b.jpg", "c.jpg")]
        filtered = [{"original_row_index": i, **raw[i]} for i in (0, 2)]
        self.assertEqual(list(indexed_rows(raw)), list(enumerate(raw)))
        self.assertEqual(list(indexed_rows(filtered)), [(0, raw[0]), (2, raw[2])])
        self.assertEqual(filtered[1]["original_row_index"], 2)

    def test_rejects_duplicate_or_reordered_indices(self):
        for indices in ((2, 2), (3, 1), (-1,), (None,), (True,)):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "original row indices"):
                list(indexed_rows([{"original_row_index": index} for index in indices]))
