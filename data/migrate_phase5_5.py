"""Idempotent Phase 5.5 PostgreSQL migration: `agent_action_logs` table and `sirkulyr_agent_writer` role.

Safe to run repeatedly against an existing running `sirkulyr-postgres` container without dropping data:

    python data/migrate_phase5_5.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from psycopg2 import sql

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import config as rag_cfg  # noqa: E402

MIGRATION_DDL = """
CREATE TABLE IF NOT EXISTS agent_action_logs (
    ticket_id               VARCHAR(36) PRIMARY KEY,
    rack_id                 VARCHAR(24) NOT NULL REFERENCES gpu_racks (rack_id),
    recommended_action      VARCHAR(64) NOT NULL,
    severity                VARCHAR(16) NOT NULL
        CHECK (severity IN ('OK', 'WARNING', 'CRITICAL')),
    status                  VARCHAR(32) NOT NULL
        CHECK (status IN ('EXECUTED', 'PENDING_APPROVAL', 'APPROVED', 'REJECTED')),
    requires_human_approval BOOLEAN     NOT NULL DEFAULT FALSE,
    rationale               TEXT        NOT NULL,
    citations_json          JSONB       NOT NULL DEFAULT '[]'::jsonb,
    tool_trace_json         JSONB       NOT NULL DEFAULT '[]'::jsonb,
    approved_by             VARCHAR(64),
    decision_note           TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_action_logs_created_at
    ON agent_action_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_action_logs_status
    ON agent_action_logs (status);
"""


def run_migration() -> dict[str, object]:
    agent_user, agent_pw, host, port, db_name = rag_cfg.resolve_agent_db_credentials()
    ro_user = rag_cfg._require_env("SIRKULYR_RO_USER", "sirkulyr_readonly")

    conn = rag_cfg.admin_conn()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(MIGRATION_DDL)

                cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (agent_user,))
                if cur.fetchone() is None:
                    cur.execute(
                        sql.SQL(
                            "CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD %s"
                        ).format(sql.Identifier(agent_user)),
                        (agent_pw,),
                    )
                else:
                    cur.execute(
                        sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD %s").format(
                            sql.Identifier(agent_user)
                        ),
                        (agent_pw,),
                    )

                cur.execute(
                    sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {}").format(
                        sql.Identifier(agent_user)
                    )
                )
                cur.execute(
                    sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                        sql.Identifier(db_name),
                        sql.Identifier(agent_user),
                    )
                )
                cur.execute(
                    sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(
                        sql.Identifier(agent_user)
                    )
                )
                cur.execute(
                    sql.SQL("GRANT SELECT ON TABLE gpu_racks TO {}").format(
                        sql.Identifier(agent_user)
                    )
                )
                cur.execute(
                    sql.SQL(
                        "GRANT SELECT, INSERT, UPDATE ON TABLE agent_action_logs TO {}"
                    ).format(sql.Identifier(agent_user))
                )
                cur.execute(
                    sql.SQL("GRANT SELECT ON TABLE agent_action_logs TO {}").format(
                        sql.Identifier(ro_user)
                    )
                )

                cur.execute(
                    """
                    SELECT table_name, privilege_type
                    FROM information_schema.role_table_grants
                    WHERE grantee = %s AND table_schema = 'public'
                    ORDER BY table_name, privilege_type
                    """,
                    (agent_user,),
                )
                grants = [(row[0], row[1]) for row in cur.fetchall()]
    finally:
        conn.close()

    rag_cfg.agent_writer_engine.cache_clear()
    return {
        "database": f"{host}:{port}/{db_name}",
        "agent_role": agent_user,
        "grants": grants,
    }


def main() -> None:
    summary = run_migration()
    print(
        f"[migrate_phase5_5] Applied agent_action_logs & least-privilege role "
        f"{summary['agent_role']} on {summary['database']}"
    )
    print(f"[migrate_phase5_5] Verified role grants: {summary['grants']}")


if __name__ == "__main__":
    main()
