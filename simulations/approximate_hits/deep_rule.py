"""Deep list rule of the final-v6 preset.

On a DiskANN backend a miss asks for R results from a search list of L >= R, so a deep query costs the same as a normal one.
R = min(250, L) and the largest ball is the largest menu size strictly below R, so the largest ball always leaves a shell.
The exact backend and LanceDB do not search a candidate list the rule refers to and keep R = 100 with ball size 50.
"""
MENU = (10, 20, 50, 100, 200, 500)
DEEP_CAP = 250
EXACT_DEEP = (100, 50)


def deep_rule(search_list: int) -> tuple[int, int]:
    """(R, max_ball_k) for a DiskANN cell whose tuned search list is search_list."""
    r = min(DEEP_CAP, int(search_list))
    smaller = [m for m in MENU if m < r]
    if not smaller:
        raise ValueError(f"search list {search_list} leaves no ball size below R = {r}")
    return r, max(smaller)
