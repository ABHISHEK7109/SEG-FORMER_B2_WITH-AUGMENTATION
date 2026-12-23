import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def create_fold_split(metadata, fold_data, fold, validation_ratio=0.20,
                      random_state=42):

    df = metadata.merge(
        fold_data[["ID", "kFold"]],
        on="ID",
        how="inner",
        validate="one_to_one"
    )

    test_df = df[df["kFold"] == fold].copy()
    remaining_df = df[df["kFold"] != fold].copy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_ratio,
        random_state=random_state
    )

    train_idx, val_idx = next(
        splitter.split(
            remaining_df,
            groups=remaining_df["Case"]
        )
    )

    train_df = remaining_df.iloc[train_idx].copy()
    val_df = remaining_df.iloc[val_idx].copy()

    train_cases = set(train_df["Case"])
    val_cases = set(val_df["Case"])
    test_cases = set(test_df["Case"])

    assert not (train_cases & val_cases)
    assert not (train_cases & test_cases)
    assert not (val_cases & test_cases)

    return train_df, val_df, test_df
