import os
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase

DATABASE_URL = (os.getenv("DATABASE_URL") or "sqlite:///./transcripts.db").strip()
# Normalise to the psycopg2 driver we install (newer SQLAlchemy would otherwise default to psycopg3)
for _prefix in ("postgres://", "postgresql://"):
    if DATABASE_URL.startswith(_prefix):
        DATABASE_URL = "postgresql+psycopg2://" + DATABASE_URL[len(_prefix):]


def _make_engine(url: str):
    args = {"check_same_thread": False} if url.startswith("sqlite") else {"connect_timeout": 10}
    return create_engine(url, pool_pre_ping=True, pool_recycle=300, connect_args=args)


DB_KIND = "sqlite" if DATABASE_URL.startswith("sqlite") else "postgres"
try:
    engine = _make_engine(DATABASE_URL)
    if DB_KIND == "postgres":
        with engine.connect() as c:
            c.execute(text("select 1"))
except Exception as e:  # keep the app alive; data won't persist across restarts
    print("WARNING: Postgres unavailable, falling back to SQLite:", str(e)[:200])
    engine = _make_engine("sqlite:///./transcripts.db")
    DB_KIND = "sqlite-fallback"

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
