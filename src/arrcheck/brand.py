"""Embed the CheckARR owl so saved reports work offline."""

from base64 import b64encode
from importlib.resources import files


def icon_uri() -> str:
    data = files("arrcheck").joinpath("owl.png").read_bytes()
    return "data:image/png;base64," + b64encode(data).decode("ascii")
