"""The name a Health record is filed under."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from PySide6.QtWidgets import QLineEdit

# ── module local constants ──
# what joins the tube type and the lamp ID in the name of a record
_NAME_JOIN = "_"


def default_record_name(tube_type: str, lamp_id: str) -> str:
    """The name a Health record gets unless somebody names it: the tube
    type and the lamp ID, those of them that are known — never a bare
    "_L1" for a type not chosen yet."""
    return _NAME_JOIN.join(part.strip() for part in (tube_type, lamp_id)
                           if part and part.strip())


def own_record_name(name: Optional[str], lamp_id: str) -> str:
    """The name a stored record or reference carries, if it is a name:
    "_L1" — the lamp ID behind an empty tube type — is the default the
    program once made before a type was chosen, not a name somebody gave,
    and a record named after it would carry it on. "" where there is no
    name of its own."""
    text = str(name or "").strip()
    if text == _NAME_JOIN + str(lamp_id or "").strip():
        return ""
    return text


class RecordName:
    """The field with the name of the next record. The name the program puts
    there follows the tube type and the lamp ID while the field holds it; a
    name somebody typed stays."""

    def __init__(self, field: QLineEdit) -> None:
        self._field = field
        self._put_here: Optional[str] = None

    def offer(self, name: str) -> None:
        typed = self._field.text().strip()
        if typed and typed != self._put_here:
            return
        self._field.setText(name)
        self._put_here = name

    def take(self, name: Optional[str], tube_type: str, lamp_id: str) -> None:
        """The name of a stored record, whatever stands in the field. One
        without a name of its own gets the one the program gives its tube and
        lamp, which then follows them like any name it put."""
        own = own_record_name(name, lamp_id)
        if not own:
            own = self._put_here = default_record_name(tube_type, lamp_id)
        self._field.setText(own)
