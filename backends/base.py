from abc import ABC, abstractmethod
from typing import AsyncIterator


class Backend(ABC):
    """Base class for LLM backends. Subclass this to add new backends."""

    @abstractmethod
    async def chat(self, messages: list[dict], system: str | None = None) -> AsyncIterator[str]:
        """Stream a response from the backend. Yields text chunks."""
        ...
