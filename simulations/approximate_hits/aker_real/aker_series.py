"""Series names of the Aker tuning runs: prox | init_at<alpha_T>, with optional _al<alpha_L> and _fs<efSearch>_fc<efConstruction>
suffixes for the stage-2 variants (defaults omitted: alpha_L 1.1, filter 8 / 16 as the library)."""
import re

DEFAULT_AL = 1.1
DEFAULT_FS, DEFAULT_FC = 8, 16
SERIES_RE = re.compile(r"(prox|init_at[0-9.]+)((?:_al[0-9.]+)?(?:_fs[0-9]+_fc[0-9]+)?)_([0-9.e-]+)$")


def make(base, al=None, fs=None, fc=None):
    out = base
    if al is not None and abs(al - DEFAULT_AL) > 1e-9:
        out += f"_al{al:g}"
    if fs is not None and (fs, fc) != (DEFAULT_FS, DEFAULT_FC):
        out += f"_fs{fs}_fc{fc}"
    return out


def parse(series):
    """{'mode', 'at', 'al', 'fs', 'fc'} of a series name (mode prox: no alpha_T)."""
    m = re.fullmatch(r"(prox|init_at([0-9.]+))(?:_al([0-9.]+))?(?:_fs([0-9]+)_fc([0-9]+))?", series)
    if m is None:
        raise ValueError(f"not an Aker series name: {series}")
    return dict(mode="prox" if m.group(1) == "prox" else "aker", at=float(m.group(2)) if m.group(2) else None,
                al=float(m.group(3)) if m.group(3) else DEFAULT_AL,
                fs=int(m.group(4)) if m.group(4) else DEFAULT_FS, fc=int(m.group(5)) if m.group(5) else DEFAULT_FC)


def split(stem):
    """(series, x) of a result file stem, or None."""
    m = SERIES_RE.match(stem)
    return (m.group(1) + m.group(2), float(m.group(3))) if m else None


def env(series):
    """Environment settings that select the filter's ef values (only when they differ from the library's)."""
    p = parse(series)
    if (p["fs"], p["fc"]) == (DEFAULT_FS, DEFAULT_FC):
        return {}
    return {"AKER_FILTER_EF_SEARCH": str(p["fs"]), "AKER_FILTER_EF_CONSTRUCTION": str(p["fc"])}
