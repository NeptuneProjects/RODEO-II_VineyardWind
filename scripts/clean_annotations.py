#!/usr/bin/env python3
"""Rebuild data/acoustic/annotations_cleaned.csv from annotations.csv.

The same step runs in `workflow inventory`, after the annotations are brought
to the clock table's time base (vineyard.clocks).
"""
from pathlib import Path

from vineyard.etl import clean_annotations


def main():
    df = clean_annotations(
        Path("data/acoustic/annotations.csv"),
        Path("data/acoustic/annotations_cleaned.csv"),
        gap_s=16.0,
    )
    print(df.select(["time_diff_s"]).describe())


if __name__ == "__main__":
    main()
