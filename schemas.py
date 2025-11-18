from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class Citation(BaseModel):
    """Metadata for a research source."""
    title: str
    url: Optional[str] = None
    author: Optional[str] = None
    publication_date: Optional[str] = None
    accessed_date: str = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    snippet: Optional[str] = None
    relevance_score: Optional[float] = None

class DeepResearchRequest(BaseModel):
    topic: str
    depth: int = Field(default=3, description="Depth of research (1-5)")
    max_sources: int = Field(default=10, description="Maximum number of sources to include")

class DeepResearchResponse(BaseModel):
    topic: str
    summary: str = Field(description="Comprehensive summary of research findings")
    key_findings: List[str] = Field(description="List of key findings from the research")
    citations: List[Citation] = Field(description="List of sources with metadata")
    research_depth: int = Field(description="Depth level of research conducted")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())