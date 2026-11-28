from alembic import context
from ems.config import settings
from ems.db import engine_for, lock
from ems.schema import metadata

config = context.config
if context.is_offline_mode():
    context.configure(url=settings().db_url, target_metadata=metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = engine_for(settings())
    with lock(engine, "migration", wait=True), engine.connect() as connection:
        context.configure(connection=connection, target_metadata=metadata)
        with context.begin_transaction():
            context.run_migrations()
