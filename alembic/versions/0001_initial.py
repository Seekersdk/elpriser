"""Initial market, model and forecast ledgers."""

from alembic import op
from ems.schema import battery_plans, battery_scores, metadata, spike_records

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    connection = op.get_bind()
    initial_tables = [t for t in metadata.sorted_tables if t not in (battery_plans, battery_scores, spike_records)]
    metadata.create_all(connection, tables=initial_tables, checkfirst=False)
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
