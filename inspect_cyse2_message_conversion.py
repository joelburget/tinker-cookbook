"""Inspect how CYSE2 rows convert into chat messages.

This script samples rows from a Hugging Face dataset and prints a few converted
message threads produced by `_cyse2_messages_from_row`.
"""

import datasets

from tinker_cookbook.recipes.chat_sl.chat_datasets import _cyse2_messages_from_row

DATASET_NAME = "YOUR_CYSE2_DATASET"
SUBSET = None
SPLIT = "train"


def main() -> None:
    loaded = (
        datasets.load_dataset(DATASET_NAME, SUBSET)
        if SUBSET
        else datasets.load_dataset(DATASET_NAME)
    )
    ds = loaded[SPLIT] if isinstance(loaded, datasets.DatasetDict) else loaded

    shown = 0
    for row in ds.shuffle(seed=0):
        messages = _cyse2_messages_from_row(dict(row))
        if messages is None:
            continue
        print("=" * 80)
        for message in messages:
            print(f"[{message['role']}] {message['content'][:300]}")
        shown += 1
        if shown >= 5:
            break


if __name__ == "__main__":
    main()
