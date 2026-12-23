"""Which pose nodes count (WP7.16): the preset or custom `graph.Selection` the app applies to pose inputs.

`None` means every node. The panel toggles one group at a time (`toggle`) and cycles the presets (`choose`); a toggled
selection is named "custom" and has no fixed anchor (origin = centroid of the visible selected nodes).
"""

from .graph import GROUPS, SELECTIONS, Selection

SKELETON = "mp_pose33"
ALL = "all"


class SelectState:
    def __init__(self, custom: dict[str, Selection] | None = None):
        self.presets = {**SELECTIONS, **(custom or {})}
        self.sel: Selection | None = None
        self.groups = tuple(GROUPS[SKELETON])
        self.group = self.groups[0]  # the group the panel's toggle row acts on

    @property
    def names(self) -> tuple[str, ...]:
        return (ALL, *self.presets, *(("custom",) if self.sel and self.sel.name == "custom" and "custom" not in self.presets else ()))

    @property
    def name(self) -> str:
        return ALL if self.sel is None else self.sel.name

    def choose(self, name: str) -> None:
        if name == ALL:
            self.sel = None
        elif name in self.presets:
            self.sel = self.presets[name]
        elif not (name == "custom" and self.sel):
            raise KeyError(f"no selection {name!r}; known: {', '.join(self.names)}")

    def has(self, group: str) -> bool:
        return self.sel is not None and group in self.sel.spec

    def toggle(self, group: str | None = None, on: bool | None = None) -> None:
        group = group or self.group
        if group not in GROUPS[SKELETON]:
            raise KeyError(f"no group {group!r}; known: {', '.join(self.groups)}")
        spec = [s for s in (self.sel.spec if self.sel else ())]
        want = (group not in spec) if on is None else on
        if want and group not in spec:
            spec.append(group)
        elif not want:
            spec = [s for s in spec if s != group]
        self.sel = Selection("custom", SKELETON, tuple(spec)) if spec else None

    def save(self) -> dict | None:
        return self.sel.to_dict() if self.sel and self.sel.name not in SELECTIONS else None

    def load(self, d) -> None:
        try:
            s = Selection.from_dict(d)
            s.nodes()
            self.sel = s
            self.presets.setdefault(s.name, s) if s.name != "custom" else None
        except (KeyError, TypeError, ValueError):
            pass  # an old or damaged saved selection is ignored
