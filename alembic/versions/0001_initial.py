"""Initial market, model and forecast ledgers."""

from alembic import op
from ems.schema import metadata

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    connection = op.get_bind()
    metadata.create_all(connection, checkfirst=False)
    if connection.dialect.name == "postgresql":
        op.execute("""
            CREATE FUNCTION prevent_forecast_mutation() RETURNS trigger AS $$
            BEGIN
                RAISE EXCEPTION 'Forecast archive is append-only';
            END;
            $$ LANGUAGE plpgsql
        """)
        for table in ("forecast_run", "forecast_point", "forecast_score"):
            op.execute(f"""
                CREATE TRIGGER append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON {table}
                FOR EACH STATEMENT EXECUTE FUNCTION prevent_forecast_mutation()
            """)


def downgrade():
    raise RuntimeError("The initial migration contains permanent forecast history")
