"""Persist prospective DK1 spike decisions and outcomes."""
from alembic import op
from ems.schema import spike_records

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    connection = op.get_bind()
    spike_records.create(connection)
    if connection.dialect.name == "postgresql":
        op.execute("""
            CREATE TRIGGER append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON spike_record
            FOR EACH STATEMENT EXECUTE FUNCTION prevent_forecast_mutation()
        """)


def downgrade():
    raise RuntimeError("The live spike archive is permanent")
