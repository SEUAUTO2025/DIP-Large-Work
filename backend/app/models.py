from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.database import Base


class ImageAsset(Base):
    __tablename__ = "image_assets"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    source_dataset = Column(String, nullable=True)
    source_id = Column(String, nullable=True)
    original_path = Column(String, nullable=False)
    thumbnail_path = Column(String, nullable=True)

    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    file_size = Column(Integer, nullable=True)

    caption = Column(Text, nullable=True)
    tags = Column(Text, nullable=True)

    dominant_colors = Column(Text, nullable=True)
    hsv_hist_path = Column(String, nullable=True)
    lbp_hist_path = Column(String, nullable=True)
    edge_path = Column(String, nullable=True)
    orb_stats = Column(Text, nullable=True)
    clip_vector_path = Column(String, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    indexed_at = Column(DateTime, nullable=True)


class SearchLog(Base):
    __tablename__ = "search_logs"

    id = Column(Integer, primary_key=True, index=True)
    query_type = Column(String, nullable=False)
    query_text = Column(Text, nullable=True)
    query_image_id = Column(Integer, nullable=True)
    top_k = Column(Integer, default=12)
    latency_ms = Column(Float, nullable=True)
    result_ids = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
