"""Undo history for a texture document."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import BlockTraits, CropTraits, Document, Fluorescence, Layer


@dataclass
class Snapshot:
    generation: int
    width: int
    height: int
    active: int
    name: str
    palette: list[str]
    kind: str
    definition: str
    asset: str
    fields: dict
    ctm: bool
    ctm_pixels: np.ndarray
    ctm_faces: tuple[str, ...]
    ctm_sheets: dict[str, np.ndarray]
    tool_durability: int
    tool_mining_level: int
    fluor: Fluorescence
    traits: BlockTraits
    crop: CropTraits
    layers: list[Layer]


class History:
    """Snapshot stack. Arm a snapshot before an edit, then commit it."""

    def __init__(self, limit: int = 80) -> None:
        self.undo_stack: list[Snapshot] = []
        self.redo_stack: list[Snapshot] = []
        self.limit = limit
        self.generation = 0
        self.clean_generation = 0
        self._armed: Snapshot | None = None

    def capture(self, doc: Document) -> Snapshot:
        return Snapshot(
            generation=self.generation,
            width=doc.width,
            height=doc.height,
            active=doc.active_index,
            name=doc.name,
            palette=list(doc.palette),
            kind=doc.kind,
            definition=doc.definition,
            asset=doc.asset,
            fields=dict(doc.fields),
            ctm=bool(doc.ctm),
            ctm_pixels=np.array(doc.ctm_pixels, copy=True),
            ctm_faces=tuple(doc.ctm_faces),
            ctm_sheets={key: np.array(sheet, copy=True) for key, sheet in doc.ctm_sheets.items()},
            tool_durability=int(doc.tool_durability),
            tool_mining_level=int(doc.tool_mining_level),
            fluor=doc.fluor.copy(),
            traits=doc.traits.copy(),
            crop=doc.crop.copy(),
            layers=[layer.clone_state() for layer in doc.layers],
        )

    def begin(self, doc: Document) -> None:
        if self._armed is None:
            self._armed = self.capture(doc)

    def abandon(self) -> None:
        self._armed = None

    def commit(self, doc: Document) -> bool:
        before = self._armed
        self._armed = None
        if before is None or _same(before, doc):
            return False
        self.undo_stack.append(before)
        if len(self.undo_stack) > self.limit:
            del self.undo_stack[: len(self.undo_stack) - self.limit]
        self.redo_stack.clear()
        self.generation += 1
        return True

    def mark_clean(self) -> None:
        self.clean_generation = self.generation

    def is_clean(self) -> bool:
        return self.generation == self.clean_generation and self._armed is None

    def can_undo(self) -> bool:
        return bool(self.undo_stack)

    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    def undo(self, doc: Document) -> bool:
        if not self.undo_stack:
            return False
        self._armed = None
        self.redo_stack.append(self.capture(doc))
        snap = self.undo_stack.pop()
        _restore(doc, snap)
        self.generation = snap.generation
        return True

    def redo(self, doc: Document) -> bool:
        if not self.redo_stack:
            return False
        self._armed = None
        self.undo_stack.append(self.capture(doc))
        snap = self.redo_stack.pop()
        _restore(doc, snap)
        self.generation = snap.generation
        return True

    def reset(self) -> None:
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.generation = 0
        self.clean_generation = 0
        self._armed = None


def _restore(doc: Document, snap: Snapshot) -> None:
    doc.width = snap.width
    doc.height = snap.height
    doc.active_index = snap.active
    doc.name = snap.name
    doc.kind = snap.kind
    doc.definition = snap.definition
    doc.asset = snap.asset
    doc.fields = dict(snap.fields)
    doc.ctm = bool(snap.ctm)
    doc.ctm_pixels = np.array(snap.ctm_pixels, copy=True)
    doc.ctm_faces = tuple(snap.ctm_faces)
    doc.ctm_sheets = {key: np.array(sheet, copy=True) for key, sheet in snap.ctm_sheets.items()}
    doc.tool_durability = int(snap.tool_durability)
    doc.tool_mining_level = int(snap.tool_mining_level)
    doc.fluor = snap.fluor.copy()
    doc.traits = snap.traits.copy()
    doc.crop = snap.crop.copy()
    doc.palette = list(snap.palette)
    doc.layers = [layer.clone_state() for layer in snap.layers]
    if doc.layers:
        doc.active_index = max(0, min(doc.active_index, len(doc.layers) - 1))


def _same(snap: Snapshot, doc: Document) -> bool:
    if (
        snap.width != doc.width
        or snap.height != doc.height
        or snap.active != doc.active_index
        or snap.name != doc.name
        or snap.kind != doc.kind
        or snap.definition != doc.definition
        or snap.asset != doc.asset
        or snap.fields != doc.fields
        or snap.ctm != bool(doc.ctm)
        or snap.ctm_faces != tuple(doc.ctm_faces)
        or snap.tool_durability != int(doc.tool_durability)
        or snap.tool_mining_level != int(doc.tool_mining_level)
        or not _same_sheets(snap.ctm_sheets, doc.ctm_sheets)
        or snap.fluor.enabled != doc.fluor.enabled
        or snap.fluor.mode != doc.fluor.mode
        or snap.fluor.color != doc.fluor.color
        or snap.fluor.start != doc.fluor.start
        or snap.fluor.full != doc.fluor.full
        or snap.fluor.strength != doc.fluor.strength
        or not np.array_equal(snap.ctm_pixels, doc.ctm_pixels)
        or not np.array_equal(snap.fluor.pixels, doc.fluor.pixels)
        or not _same_traits(snap.traits, doc.traits)
        or not _same_crop(snap.crop, doc.crop)
        or snap.palette != doc.palette
        or len(snap.layers) != len(doc.layers)
    ):
        return False
    for left, right in zip(snap.layers, doc.layers):
        if (
            left.id != right.id
            or left.name != right.name
            or left.visible != right.visible
            or left.opacity != right.opacity
            or left.blend != right.blend
            or tuple(left.offset) != tuple(right.offset)
            or not _same_scripts(left.scripts, right.scripts)
            or not np.array_equal(left.pixels, right.pixels)
        ):
            return False
    return True


def _same_traits(left: BlockTraits, right: BlockTraits) -> bool:
    return (
        left.shape == right.shape
        and left.tab == right.tab
        and left.hardness == right.hardness
        and left.tool == right.tool
        and left.mining_level == right.mining_level
        and left.sound == right.sound
        and left.render == right.render
        and left.solid == right.solid
        and left.gravity == right.gravity
        and left.light == right.light
        and left.full_block == right.full_block
        and left.rotation == right.rotation
        and left.station == right.station
        and left.recipe_types == right.recipe_types
        and left.cook_speed == right.cook_speed
        and left.faces == right.faces
        and left.catalysts == right.catalysts
    )


def _same_sheets(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> bool:
    if set(left) != set(right):
        return False
    return all(np.array_equal(left[key], right[key]) for key in left)


def _same_crop(left: CropTraits, right: CropTraits) -> bool:
    return (
        left.stages == right.stages
        and left.min_time == right.min_time
        and left.max_time == right.max_time
        and left.needs_water == right.needs_water
        and left.water_radius == right.water_radius
        and left.water_vertical == right.water_vertical
        and left.seeds == right.seeds
        and left.produce == right.produce
        and left.loot == right.loot
        and left.ground == right.ground
        and left.seed_tab == right.seed_tab
        and left.produce_tab == right.produce_tab
    )


def _same_scripts(left, right) -> bool:
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if (
            a.script_id != b.script_id
            or a.script_path != b.script_path
            or a.params != b.params
            or tuple(a.parts) != tuple(b.parts)
        ):
            return False
    return True
