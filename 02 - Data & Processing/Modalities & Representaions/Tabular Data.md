---
tags: [Method]
---

# 01. Overview

Use pandas to load tabular data and inspect its structure and summary statistics.

# 02. Theory

## Foundation

Tabular data organizes records into rows and their attributes into columns.

**Column types.** The meaning of a column determines how to read its values. Common types include:

- **Numeric:** Counts such as the number of tickets and measurements such as temperature.
- **Categorical:** Unordered labels such as country or ordered labels such as low, medium, and high.
- **Boolean:** Two states, such as true and false.
- **Dates and times:** Calendar dates or timestamps, such as an order date.
- **Text:** Free-form values, such as a product description.
- **Identifiers:** Labels that identify records, such as customer ID `001`.

A pandas data type (`dtype`) describes how pandas represents the values, not what the values mean. For example, an integer column can contain counts, codes for ordered categories, or identifiers. Leading zeros can be part of an identifier even when all its characters are digits.

**Storage formats.** Some files store rows directly. Others store arrays, columns, or sheets that you read as a table.

| **Format**                    | **How the file stores the table**                                                                                      |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| CSV (`.csv`) and TSV (`.tsv`) | Text records with fields separated by commas or tabs, respectively. The first record can contain column names.         |
| JSON Lines (`.jsonl`)         | One JSON value per line. For tabular data, each line usually contains one object, and its keys name the columns.       |
| JSON (`.json`)                | One JSON document. A list of objects can represent rows. Other layouts can group values by column or nest the records. |
| NumPy archive (`.npz`)        | A ZIP archive of named NumPy arrays. The dataset description specifies which arrays represent rows or columns.         |
| Parquet (`.parquet`)          | A binary format that stores data by column and records column types in a schema.                                       |
| Excel (`.xlsx`, `.xls`)       | A workbook with one or more sheets. A table can occupy part of a sheet.                                                |

# 03. Practical

## Contracts

Locate the file and its dataset description. Identify what one row represents, which columns to expect, and which values must retain their exact text. If no dataset description is available, inspect the file layout before choosing a loader.

## Workflow

### Choose a Loader

1. Import pandas with `import pandas as pd`.
2. Choose the call that matches the file layout. Assign the returned DataFrame to `df`.

| **File layout** | **pandas call** |
| --- | --- |
| CSV | `pd.read_csv(path)` |
| TSV | `pd.read_csv(path, sep="\t")` |
| JSON Lines with one object per line | `pd.read_json(path, lines=True)` |
| JSON with a top-level list of row objects | `pd.read_json(path, orient="records")` |
| Parquet | `pd.read_parquet(path)` |
| Excel | `pd.read_excel(path, sheet_name="Data")` |

For CSV and TSV, set `header=None` if the file does not have a header. Set `encoding` if the file uses an encoding other than UTF-8. Use `dtype={"customer_id": "string"}` to keep a value such as `001` as text. Use `parse_dates=["order_date"]` if pandas must read that column as dates.

For nested JSON, find the records in the document before you select a loader. For Parquet and Excel, make sure pandas has an engine that supports the file, such as `pyarrow` for Parquet or `openpyxl` for `.xlsx`. Replace `"Data"` with the name of the sheet that contains the table.

Use NumPy for `.npz` files. Inspect the array names and shapes. The code below assumes the dataset description identifies `table` as a two-dimensional array with records along the first dimension and columns along the second.

```python
import numpy as np

with np.load(path, allow_pickle=False) as archive:
    for name in archive.files:
        print(name, archive[name].shape)
    df = pd.DataFrame(archive["table"])
```

### Inspect Rows and Column Types

1. Check `df.shape` for the number of rows and columns.
2. Read `df.head()` to check the first five rows and the column names. If a delimited file loads as one column, check `sep`. If `001` appears as `1`, check the identifier's `dtype` at load time.
3. Run `df.info()` to print the index summary, column names, non-null counts, data types, and memory usage. If pandas omits the counts, run `df.info(show_counts=True)`.

Compare each non-null count with the total number of rows. The difference is the number of missing entries in that column. Check each reported `dtype` against the expected representation.

### Interpret Summary Statistics

1. Run `df.describe()` to get a table of summary statistics. When both numeric and text columns are present, pandas omits the text columns by default.
2. Read the numeric statistics where they make sense. For example, the mean of an identifier is not useful.
3. Run `df.describe(include="all")` to include text and categorical columns.

| **Output row**      | **Meaning for a numeric column**                                         |
| ------------------- | ------------------------------------------------------------------------ |
| `count`             | Number of non-missing values.                                            |
| `mean`, `std`       | Arithmetic mean and sample standard deviation of the non-missing values. |
| `min`, `max`        | Smallest and largest non-missing values.                                 |
| `25%`, `50%`, `75%` | First quartile, median, and third quartile.                              |

A large gap between the mean and median is a reason to ask how the values are distributed. It does not prove that any value is wrong.

For text and categorical columns, `unique` counts distinct non-missing values. `top` is a most frequent value, and `freq` is its count.

When the output combines column types, pandas shows `NaN` for statistics it does not report for a column. This does not indicate missing entries in the source column. Use `count` to check how many entries are present.

## Example

Download [`titanic.csv`](https://raw.githubusercontent.com/pandas-dev/pandas/v3.0.3/doc/data/titanic.csv) from the pandas tutorial. Run the following code from the directory that contains the file:

```python
import pandas as pd

df = pd.read_csv("titanic.csv")
print(df.shape)
print(df.head())
df.info()
print(df.describe()["Fare"].round(2))
print(df[["Fare", "Embarked"]].describe(include="all"))
```

The shape is `(891, 12)`: one row per passenger and 12 columns. In the first row, `PassengerId` is `1`, `Pclass` is `3`, and `Fare` is `7.25`. Although pandas reads `PassengerId` and `Pclass` as integers, one identifies a passenger and the other gives an ordered ticket class.

Look for these two rows in `df.info()`:

```text
 5   Age    714 non-null    float64
 9   Fare   891 non-null    float64
```

`Age` has 177 missing entries because 714 of the 891 rows have an age. Every row has a `Fare` value. The numeric summary reports a mean fare of `32.20`, a median of `14.45`, and a maximum of `512.33`, rounded to two decimal places.

In the combined summary, `Embarked` has `count = 889`, `unique = 3`, `top = S` (Southampton), and `freq = 644`. The `mean` row shows `NaN` for `Embarked`. The `top` row shows `NaN` for `Fare`. Each `NaN` marks a statistic that pandas does not report for that column.

# 04. References

- [pandas: Input and output reference](https://pandas.pydata.org/docs/reference/io.html)
- [pandas: `DataFrame.info`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.info.html)
- [pandas: `DataFrame.describe`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.describe.html)
- [pandas: How to read and write tabular data](https://pandas.pydata.org/docs/getting_started/intro_tutorials/02_read_write.html)
- [NumPy: `numpy.load`](https://numpy.org/doc/stable/reference/generated/numpy.load.html)
