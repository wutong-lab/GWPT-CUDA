ET = ("E1", "E2", "E3")
HLVK = ("H1", "L1", "V1", "K1")
SETS = {
    "HL": HLVK[:2],
    "HLV": HLVK[:3],
    "HLVK": HLVK,
    "LVK": HLVK,
    "HVK": ("H1", "V1", "K1"),
    "ET": ET,
    "ET+HLVK": ET + HLVK,
}


def parse(name):
    """Expand named networks or individual detectors in the supplied order."""
    import re

    aliases = {
        **SETS,
        "LIGO": ("H1", "L1"),
        "VIRGO": ("V1",),
        "KAGRA": ("K1",),
        "ET1": ("E1",),
        "ET2": ("E2",),
        "ET3": ("E3",),
    }
    tokens = [s.strip() for s in re.split("[+,]", name.upper())]
    channels = tuple(v for s in tokens for v in aliases.get(s, (s,)))
    if not channels or not set(channels) <= set(ET + HLVK) or len(set(channels)) != len(channels):
        raise ValueError("unknown or duplicate interferometer: " + name)
    return channels
