"""Descriptive bins from Supplementary Methods S1.9. No turnover or binding model."""

GROUPS = {
    "STABILIZING": "AVSTGM",
    "PRIMARY_DESTABILIZING": "RKHFYWLI",
    "SECONDARY_TERTIARY": "DENQC",
    "PRO_NDEGRON": "P",
}
A = {aa: name for name, letters in GROUPS.items() for aa in letters}
B = {aa: "CLPS_TARGET" if aa in "FYWL" else "CLPS_MINOR" if aa == "M" else "NON_TARGET" for aa in A}


def annotate(sequence, pos):
    """Return residue bins and directions of changes out of the AVSTGM group."""
    aa = sequence[pos - 1]
    before = A.get(aa, "UNKNOWN")
    flips = []
    unknown = before == "UNKNOWN"
    if before == "STABILIZING":
        for direction in (-1, 1):
            index = pos - 1 + direction
            if 0 <= index < len(sequence):
                group = A.get(sequence[index])
                if group is None:
                    unknown = True
                elif group != before:
                    flips.append(f"{direction:+d}")
    risk = "YES" if flips else "UNKNOWN" if unknown else "NO"
    return aa, before, B.get(aa, "UNKNOWN"), risk, ",".join(flips)
