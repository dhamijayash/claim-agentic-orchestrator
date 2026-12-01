import psycopg

DB_URL = "postgresql://agent_user:agent_password@localhost:5432/claims_ai"

with psycopg.connect(DB_URL, autocommit=True) as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    print("connected:", conn.execute("SELECT 1").fetchone()[0] == 1)
    print("pgvector:", conn.execute("SELECT extname FROM pg_extension WHERE extname='vector'").fetchone())