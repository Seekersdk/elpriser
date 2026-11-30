"""Archive simulated battery decisions and their realized outcomes."""

from alembic import op

from ems.schema import battery_plans, battery_scores

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    connection = op.get_bind()
    for table in (battery_plans, battery_scores):
        table.create(connection)
        if connection.dialect.name == "postgresql":
            op.execute(f"""
                CREATE TRIGGER append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON {table.name}
                FOR EACH STATEMENT EXECUTE FUNCTION prevent_forecast_mutation()
            """)


def downgrade():
    raise RuntimeError("The battery archive is permanent")
