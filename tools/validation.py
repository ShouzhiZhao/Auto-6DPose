def require(ok, why):
    if not ok:
        raise ValueError(why)
