"""The web addresses a conversation got from someone other than the model.

``fetch_url`` asks before it requests any other one. The model has read the user's files, and an
address it makes up can carry what it read to whoever runs the server. An address the user, a
search or a page wrote cannot: it was written before the model read anything.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from .compaction import SUMMARY_TAG
from .session import Session

_WEB_TOOLS = {"web_search", "fetch_url"}


class SeenAddresses:
    """``inherited`` is the parent conversation's, for a subagent: its only user message is the
    task its parent model wrote, so what the user said is looked up in the parent."""

    def __init__(self, session: Session, inherited: "SeenAddresses | None" = None):
        self._session = session
        self._inherited = inherited
        self._links = session.page_links if inherited is None else inherited._links

    def add(self, urls: Iterable[str]) -> None:
        """Remember the links of one page or the results of one search."""
        self._links.append({url.partition("#")[0] for url in urls})

    def __contains__(self, url: str) -> bool:
        url = url.partition("#")[0]  # never leaves the machine
        return (
            any(url in links for links in self._links)
            or any(url in text for text in self._texts())
            or (self._inherited is not None and url in self._inherited)
        )

    def _texts(self) -> Iterator[str]:
        archived = (c.get("dropped") or [] for c in self._session.compactions)
        for messages in (*archived, self._session.messages):
            called: Iterator[str] = iter(())  # the tools whose results come next, in order
            for m in messages:
                role, content = m.get("role"), m.get("content") or ""
                if role == "assistant":
                    called = iter([tc["function"]["name"] for tc in m.get("tool_calls") or []])
                elif role == "tool":
                    if next(called, None) in _WEB_TOOLS:
                        yield content
                elif role == "user" and self._inherited is None:
                    if not content.startswith(SUMMARY_TAG):  # written by the model
                        yield content
