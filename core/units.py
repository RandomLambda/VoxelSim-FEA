# SPDX-License-Identifier: GPL-3.0-or-later
"""Force input and display with SI prefixes, free of any Blender dependency.

``parse_force("100 kN")`` -> 100000.0 (newtons); ``format_force(100000.0)`` ->
"100 kN". The parser takes plain numbers (newtons), spaces or apostrophes between groups of three digits ("10 000"), a prefix (da, k, M, G, and
m only together with N), an optional N, and the arithmetic of a calculator, so
"9.81*50", "50 kN + 20 kN" or "-(2.5 MN)" work like in Blender's own fields.
"""

import math
import re
import struct
from decimal import Decimal

_PREFIX = {"": 1.0, "da": 10.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9, "m": 1e-3}
_F32_MAX = 3.4e38        # the properties store single precision

_NUMBER = re.compile(r"(?:\d{1,3}(?:[   ]\d{3}(?!\d))+|\d|[.,]\d)[\d'.,]*(?:[eE][+-]?\d+)?")
_SUFFIX = re.compile(r"\s*(da|[kKMGm]|)([Nn]?)(?![A-Za-z])")


class _Parser:
    def __init__(self, text):
        self.s = text
        self.i = 0

    def _fail(self, why):
        raise ValueError(f"cannot read '{self.s.strip()}' as a force: {why}")

    def _peek(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1
        return self.s[self.i] if self.i < len(self.s) else ""

    def parse(self):
        value, _ = self._expr()
        if self._peek():
            self._fail(f"unexpected '{self.s[self.i:].strip()}'")
        return value

    def _expr(self):
        value, unit = self._term()
        while self._peek() in ("+", "-"):
            op = self.s[self.i]
            self.i += 1
            rhs, rhs_unit = self._term()
            value = value + rhs if op == "+" else value - rhs
            unit = unit or rhs_unit
        return value, unit

    def _term(self):
        value, unit = self._factor()
        while self._peek() in ("*", "/"):
            op = self.s[self.i]
            self.i += 1
            rhs, rhs_unit = self._factor()
            if op == "*":
                if unit and rhs_unit:
                    self._fail("two forces cannot be multiplied")
                value, unit = value * rhs, unit or rhs_unit
            else:
                if rhs == 0:
                    self._fail("division by zero")
                value, unit = value / rhs, unit and not rhs_unit
        return value, unit

    def _factor(self):
        sign = 1.0
        while self._peek() in ("+", "-"):
            if self.s[self.i] == "-":
                sign = -sign
            self.i += 1
        value, unit = self._atom()
        return sign * value, unit

    def _atom(self):
        if self._peek() == "(":
            self.i += 1
            value, unit = self._expr()
            if self._peek() != ")":
                self._fail("missing ')'")
            self.i += 1
        else:
            self._peek()
            m = _NUMBER.match(self.s, self.i)
            if not m:
                if self.s.strip():
                    self._fail("a number is expected" if self._peek()
                               else "a number is missing at the end")
                self._fail("it is empty")
            self.i = m.end()
            value, unit = self._number(m.group()), False
        m = _SUFFIX.match(self.s, self.i)
        prefix, newton = m.group(1), m.group(2)
        if not (prefix or newton):
            return value, unit
        if prefix in ("m", "da") and not newton:
            self._fail(f"write {prefix}N for the unit")
        self.i = m.end()
        return value * _PREFIX[prefix], True

    def _number(self, token):
        token = re.sub(r"['\s]", "", token)
        if "," in token:
            if "." in token or token.count(",") > 1:
                self._fail("use a dot as the decimal point")
            whole, frac = token.split(",")
            frac = re.split(r"[eE]", frac)[0]
            if len(frac) == 3 and 1 <= len(whole) <= 3:
                self._fail("'1,000' is ambiguous, write 1000 or 1.000")
            token = token.replace(",", ".")
        try:
            return float(token)
        except ValueError:
            self._fail(f"'{token}' is not a number")


def parse_force(text):
    """Newtons from text like '100 kN', '2.5MN', '1e5', '9.81*50'. Raises
    ValueError (message fit for the user) if it cannot be read."""
    text = str(text).replace("−", "-").replace("×", "*")
    value = _Parser(text).parse()
    if not math.isfinite(value) or abs(value) > _F32_MAX:
        raise ValueError(f"cannot read '{text.strip()}' as a force: "
                         f"the value is out of range")
    return value


def _f32(x):
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def format_force(value):
    """Text for a force in newtons: '-100 kN', '2.5 MN', '0.5 N'. Reads back
    to the same (single precision) value through ``parse_force``, so showing
    a value in a field and confirming it unchanged does not alter it."""
    v = float(value)
    if v == 0.0 or not math.isfinite(v):
        return "0 N" if v == 0.0 else f"{v} N"
    a = abs(v)
    scale, unit = next(((sc, un) for sc, un in ((1e9, "GN"), (1e6, "MN"), (1e3, "kN"))
                        if a >= sc), (1.0, "N"))
    for digits in range(1, 18):
        sci = f"{v / scale:.{digits - 1}e}"
        if _f32(float(sci) * scale) == _f32(v):
            plain = format(Decimal(sci), "f")
            return f"{plain if len(plain) <= 14 else sci} {unit}"
    return f"{v!r} N"
