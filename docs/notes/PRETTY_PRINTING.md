# Pretty printing: how to use it

During training, every epoch is printed as one row of a table:

```
      │                 Losses                 │         Constraints          │        Metrics
Epoch │    Rec L      Cl L   Entropy      SSil │   Attr L     Rep L  Forces L │  ACC   PUR   NMI   ARI
──────┼────────────────────────────────────────┼──────────────────────────────┼───────────────────────
    0 │   4.2640    0.4301    1.4284   -0.0001 │   1.5269    0.2799    1.8068 │ 0.56  0.56  0.59  0.42
    1 │   2.7504    0.4301    1.4284   -0.0001 │   0.4860    0.2756    0.7616 │ 0.61  0.61  0.76  0.55
```

It works on its own. You only need to touch it to change the columns.

## The two places

| What | Where |
|---|---|
| Which columns each method shows | `semi_dcss/printing.py`, at the bottom |
| The value of each column | `semi_dcss/autoencoder.py`, the `printer.print_row(...)` line in each training loop |

Which list belongs to which method:

| Method | Column list | Training function |
|---|---|---|
| DCSS | `DCSS_COLUMNS` | `train_autoencoder` |
| Semi-Distance-DCSS | `SEMI_DISTANCE_COLUMNS` | `train_semi_distance_autoencoder` |
| Semi-Force-DCSS | `SEMI_FORCE_COLUMNS` | `train_semi_force_autoencoder` |

`METRICS` (ACC, PUR, NMI, ARI) is shared by all three.

## How a column is written

```python
("Rec L", ".4f")
```

- `"Rec L"`: the column header. The same name is used in `print_row` to give its value.
- `".4f"`: how the number looks.
  - `".4f"` = 4 decimals
  - `".2f"` = 2 decimals
  - `",.4f"` = 4 decimals with thousands separators (`-22,780,765.3500`)
- An optional third value sets the column width in characters. Use it for big numbers: `("Semi L", ",.4f", 16)`.

Columns sit in groups. A group is a title and its columns:

```python
("Losses", [("Rec L", ".4f"), ("Cl L", ".4f")])
```

## Remove a column

Delete it from the method's list in `printing.py`. That's all.

Example: to remove Avg Entropy from DCSS, delete `("Avg Entropy", ".4f"),` from `DCSS_COLUMNS`.

## Add a column

Two steps. Use the same name in both.

1. In `printing.py`, add the column to the group you want, at the position you want:
   ```python
   ("Losses", [("Rec L", ".4f"), ("Cl L", ".4f"), ("My Col", ".4f")]),
   ```
2. In `autoencoder.py`, add the value to that method's `printer.print_row(...)` line:
   ```python
   printer.print_row(epoch, {..., 'My Col': my_variable})
   ```

If you forget step 2, training stops at the end of the first epoch with `KeyError: 'My Col'`.

## Other changes

- **Change the order:** move the column within the list.
- **Change the decimals:** change the format, for example `".4f"` to `".2f"`.
- **Rename a column:** change the name in both places.
- **Add a group:** add `("Title", [columns])` to the method's list.

## Good to know

- The table only changes what is printed. What is saved to `df_eval` is separate.
- The header is printed once, above the first epoch.
