class PermanentOutboxError(RuntimeError):
    """A delivery failure that will not succeed on retry.

    The outbox worker dead-letters the event instead of scheduling another
    retry. Subclassing RuntimeError preserves the historical behaviour of
    handlers (such as GitHub OAuth completion) that signalled terminal
    failures with RuntimeError.
    """
