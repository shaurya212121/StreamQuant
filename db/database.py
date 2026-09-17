from sqlalchemy import create_engine 
from sqlalchemy.orm import sessionmaker
DATABASE_URL = "postgresql://REDACTED.invalid"

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

