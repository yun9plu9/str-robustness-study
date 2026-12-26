MODES = {
    "nar": (False, 0),
    "ar": (True, 0),
    "ar_refine": (True, 1),
}


def get_decoder(adapter):
    decoder = adapter.model.model

    for attr in ("decode_ar", "refine_iters"):
        if not hasattr(decoder, attr):
            raise AttributeError(
                f"PARSeq decoder has no attribute: {attr}"
            )

    return decoder


def get_mode(adapter):
    decoder = get_decoder(adapter)

    return {
        "decode_ar": decoder.decode_ar,
        "refine_iters": decoder.refine_iters,
    }


def set_mode(adapter, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")

    decoder = get_decoder(adapter)

    decoder.decode_ar, decoder.refine_iters = MODES[mode]

    return get_mode(adapter)
