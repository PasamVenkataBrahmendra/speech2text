from datetime import datetime
from sqlalchemy import String, Text, Float, DateTime, JSON, Boolean
from sqlalchemy.orm import Mapped, mapped_column
from .db import Base


class Transcription(Base):
    __tablename__ = "transcriptions"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200), default="Untitled")
    text: Mapped[str] = mapped_column(Text, default="")
    languages: Mapped[str] = mapped_column(String(100), default="")   # e.g. "hi,en"
    script: Mapped[str] = mapped_column(String(10), default="roman")  # roman | native
    segments: Mapped[list] = mapped_column(JSON, default=list)        # per-segment text + lang
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    engine: Mapped[str] = mapped_column(String(60), default="faster-whisper")
    starred: Mapped[bool] = mapped_column(Boolean, default=False)
    translated_text: Mapped[str] = mapped_column(Text, default="")      # script in the user's chosen language
    target_lang: Mapped[str] = mapped_column(String(10), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
