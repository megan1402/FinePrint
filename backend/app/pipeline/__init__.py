"""Filing-to-event pipeline: the production path behind the public site.

One filing at a time: documents → sections → passages → the frozen detector →
type rules → per-filing deduplication → ``events.db``. Every stage is a pure
function except :mod:`app.pipeline.store`, which owns persistence, and
:mod:`app.pipeline.run`, which wires them together and records progress so an
interrupted run resumes where it stopped.
"""
