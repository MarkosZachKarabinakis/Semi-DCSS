class EpochPrinter:
    """Prints a header once, then one aligned row per epoch.

    groups: [(group title, [(column, format) or (column, format, width), ...]), ...]
    """

    def __init__(self, groups, n_epochs):
        self.groups = groups
        self.epoch_width = max(len("Epoch"), len(str(n_epochs - 1)))
        self.widths = {c[0]: (c[2] if len(c) > 2 else max(len(c[0]), 8)) for _, cols in groups for c in cols}
        self.header_printed = False

    def _join(self, epoch_cell, group_cells):
        return " │ ".join([epoch_cell] + ["  ".join(cells) for cells in group_cells])

    def print_header(self):
        group_widths = [sum(self.widths[c[0]] for c in cols) + 2 * (len(cols) - 1) for _, cols in self.groups]
        print(self._join(" " * self.epoch_width, [[title.center(w)] for (title, _), w in zip(self.groups, group_widths)]))
        print(self._join("Epoch".rjust(self.epoch_width), [[c[0].rjust(self.widths[c[0]]) for c in cols] for _, cols in self.groups]))
        print("─┼─".join(["─" * self.epoch_width] + ["─" * w for w in group_widths]))
        self.header_printed = True

    def print_row(self, epoch, values):
        if not self.header_printed:
            self.print_header()
        cells = [[format(values[c[0]], c[1]).rjust(self.widths[c[0]]) for c in cols] for _, cols in self.groups]
        print(self._join(str(epoch).rjust(self.epoch_width), cells))


METRICS = ("Metrics", [("ACC", ".2f", 4), ("PUR", ".2f", 4), ("NMI", ".2f", 4), ("ARI", ".2f", 4)])

DCSS_COLUMNS = [
    ("Losses", [("Rec L", ".4f"), ("Cl L", ".4f"), ("Entropy", ".4f"), ("Avg Entropy", ".4f"), ("SSil", ".4f"), ("Avg SSil", ".4f")]),
    METRICS,
]

SEMI_DISTANCE_COLUMNS = [
    ("Losses", [("Rec L", ".4f"), ("Cl L", ".4f"), ("Entropy", ".4f"), ("SSil", ".4f")]),
    ("Constraint", [("Semi L", ",.4f", 16)]),
    METRICS,
]

SEMI_FORCE_COLUMNS = [
    ("Losses", [("Rec L", ".4f"), ("Cl L", ".4f"), ("Entropy", ".4f"), ("SSil", ".4f")]),
    ("Constraints", [("Attr L", ".4f"), ("Rep L", ".4f"), ("Forces L", ".4f")]),
    METRICS,
]
